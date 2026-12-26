"""Keep UCM's PD cache ownership and Prompt writeback rules."""

import logging
from contextvars import ContextVar
from functools import wraps

logger = logging.getLogger(__name__)
_stored_insert = ContextVar("ucm_pd_stored_insert", default=None)


def _insert_stored(cache, params, anchor):
    token = _stored_insert.set((cache, anchor))
    try:
        return cache.insert(params)
    finally:
        _stored_insert.reset(token)


def _is_ucm_reset_managed(cache):
    # Every external linker wrapper gets the backport, but only PD ranks
    # should participate in the additional flush collective.
    return getattr(cache, "_ucm_pd_manager", None) is not None


def _ucm_reset_blocked(cache):
    manager = getattr(cache, "_ucm_pd_manager", None)
    return manager is not None and bool(
        manager.request_status
        or manager.decode_rooms
        or getattr(cache.linker, "_ucm_prefetches", None)
    )


def apply():
    import time

    import torch
    from sglang.srt.disaggregation import decode, decode_schedule_batch_mixin
    from sglang.srt.disaggregation.utils import DisaggregationMode
    from sglang.srt.managers import scheduler as scheduler_module
    from sglang.srt.managers.io_struct import FlushCacheReqOutput
    from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
        UnifiedCacheLinkerWrapper,
    )
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    from .pd_conn import UcmKVReceiver

    original_offload = UnifiedCacheLinkerWrapper.offload_nodes
    if getattr(original_offload, "_ucm_pd", False):
        return
    original_match = UnifiedCacheLinkerWrapper.match

    @wraps(original_match)
    def linker_match(wrapper, key, req, result):
        # Decode gets storage coverage from the accepted prefetch, not from
        # the layer-wise match path's host-hit marker.
        manager = getattr(wrapper.cache, "_ucm_pd_manager", None)
        if (
            manager is not None
            and manager.disaggregation_mode == DisaggregationMode.DECODE
        ):
            return result
        return original_match(wrapper, key, req, result)

    @wraps(original_offload)
    def offload_nodes(wrapper, node_ids):
        stored = _stored_insert.get()
        if stored is None or stored[0] is not wrapper.cache:
            original_offload(wrapper, node_ids)

    original_insert = UnifiedRadixCache.insert

    @wraps(original_insert)
    def insert(cache, params):
        stored = _stored_insert.get()
        result = original_insert(cache, params)
        if (
            stored is not None
            and stored[0] is cache
            and result.last_device_node is not None
            and len(params.key) > params.prev_prefix_len
        ):
            cache.tree_core.mark_external_cache_stored_path(
                result.last_device_node, stored[1]
            )
        return result

    original_prebuilt = decode_schedule_batch_mixin.maybe_cache_unfinished_req

    @wraps(original_prebuilt)
    def cache_prebuilt(req, cache, **kwargs):
        if not getattr(req, "_ucm_pd_stores_prompt", False):
            return original_prebuilt(req, cache, **kwargs)
        req._ucm_pd_stores_prompt = False
        anchor = req.last_node
        if anchor is None:
            anchor = cache.root_node_handle(req.extra_key)
        token = _stored_insert.set((cache, anchor))
        try:
            return original_prebuilt(req, cache, **kwargs)
        finally:
            _stored_insert.reset(token)

    original_metadata = decode.DecodePreallocQueue._send_kv_metadata

    @wraps(original_metadata)
    def send_kv_metadata(queue, decode_req, *args, **kwargs):
        if (
            isinstance(decode_req.kv_receiver, UcmKVReceiver)
            and not decode_req.is_rebootstrap
        ):
            decode_req.req._ucm_pd_stores_prompt = True
        return original_metadata(queue, decode_req, *args, **kwargs)

    original_reset = UnifiedCacheLinkerWrapper.reset

    @wraps(original_reset)
    def reset(wrapper):
        manager = getattr(wrapper.cache, "_ucm_pd_manager", None)
        if manager is not None:
            manager.prepare_reset()
        return original_reset(wrapper)

    original_release = UnifiedRadixCache.release_host_resources

    @wraps(original_release)
    def release_host_resources(cache):
        manager = getattr(cache, "_ucm_pd_manager", None)
        if manager is not None:
            manager.teardown()
        return original_release(cache)

    scheduler_cls = scheduler_module.Scheduler
    original_is_fully_idle = scheduler_cls.is_fully_idle

    @wraps(original_is_fully_idle)
    def is_fully_idle(scheduler, for_health_check=False, ignore_waiting=False):
        idle = original_is_fully_idle(
            scheduler,
            for_health_check=for_health_check,
            ignore_waiting=ignore_waiting,
        )
        if not idle or for_health_check:
            return idle
        return not _ucm_reset_blocked(getattr(scheduler, "tree_cache", None))

    def consensus(cache, *flags):
        verdict = torch.tensor(flags, dtype=torch.int, device="cpu")
        cache._all_reduce_attn_groups(verdict, torch.distributed.ReduceOp.MIN)
        return verdict.tolist()

    original_flush_cache = scheduler_cls.flush_cache

    @wraps(original_flush_cache)
    def flush_cache(scheduler, *args, **kwargs):
        cache = getattr(scheduler, "tree_cache", None)
        if _is_ucm_reset_managed(cache):
            idle = scheduler.is_fully_idle(ignore_waiting=scheduler._engine_paused)
            (ready,) = consensus(cache, idle)
            if not ready:
                logger.warning("Cache not flushed because a UCM PD rank is busy")
                return False
        return original_flush_cache(scheduler, *args, **kwargs)

    class PDFlushWrapper(scheduler_module.SchedulerFlushWrapper):
        # Native deferred flush gates the collective on rank-local idle and
        # deadline checks. Agree on both before any rank leaves the poll.
        def handle(self, recv_req):
            cache = self._is_fully_idle.__self__.tree_cache
            timeout = float(recv_req.timeout_s or 0)
            if self._pending or timeout <= 0 or not _is_ucm_reset_managed(cache):
                return super().handle(recv_req)
            self._pending = (recv_req, time.monotonic() + timeout)
            return self._poll(cache)

        def _poll(self, cache):
            _, deadline = self._pending
            ready, waiting = consensus(
                cache, self._is_fully_idle(), time.monotonic() < deadline
            )
            if not ready and waiting:
                return None
            self._pending = None
            if ready:
                return FlushCacheReqOutput(success=self._flush_cache())
            return FlushCacheReqOutput(
                success=False, message="Timed out waiting for idle state."
            )

        def check_pending(self):
            if self._pending is None:
                return
            cache = self._is_fully_idle.__self__.tree_cache
            if not _is_ucm_reset_managed(cache):
                return super().check_pending()
            req, _ = self._pending
            result = self._poll(cache)
            if result is not None:
                self._ipc_channels.send_to_tokenizer.send_output(result, req)

    scheduler_module.SchedulerFlushWrapper = PDFlushWrapper
    offload_nodes._ucm_pd = True
    UnifiedCacheLinkerWrapper.match = linker_match
    UnifiedCacheLinkerWrapper.offload_nodes = offload_nodes
    UnifiedCacheLinkerWrapper.reset = reset
    UnifiedRadixCache.insert = insert
    UnifiedRadixCache.release_host_resources = release_host_resources
    decode_schedule_batch_mixin.maybe_cache_unfinished_req = cache_prebuilt
    decode.DecodePreallocQueue._send_kv_metadata = send_kv_metadata
    scheduler_cls.is_fully_idle = is_fully_idle
    scheduler_cls.flush_cache = flush_cache
