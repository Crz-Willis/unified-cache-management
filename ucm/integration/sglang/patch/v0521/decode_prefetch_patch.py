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
    if cache is None:
        return False
    if getattr(cache, "_ucm_pd_manager", None) is not None:
        return True
    wrapper = getattr(cache, "linker", None)
    return wrapper is not None and hasattr(wrapper, "_ucm_prefetches")


def _ucm_reset_blockers(cache):
    if cache is None:
        return {}
    blockers = {}
    manager = getattr(cache, "_ucm_pd_manager", None)
    if manager is not None:
        if manager.request_status:
            blockers["request_status"] = len(manager.request_status)
        if manager.decode_rooms:
            blockers["decode_rooms"] = len(manager.decode_rooms)
    wrapper = getattr(cache, "linker", None)
    if wrapper is not None:
        prefetches = getattr(wrapper, "_ucm_prefetches", None)
        if prefetches:
            blockers["prefetches"] = len(prefetches)
    return blockers


def apply():
    import torch
    from sglang.srt.disaggregation import decode, decode_schedule_batch_mixin
    from sglang.srt.disaggregation.utils import DisaggregationMode
    from sglang.srt.managers import scheduler as scheduler_module
    from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
        UnifiedCacheLinkerWrapper,
    )
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
    from sglang.srt.runtime_context import get_disagg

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
        ) or get_disagg().disaggregation_mode in (
            DisaggregationMode.DECODE,
            DisaggregationMode.DECODE.value,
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
        wrapper = getattr(getattr(queue, "tree_cache", None), "linker", None)
        if (
            isinstance(decode_req.kv_receiver, UcmKVReceiver)
            or (wrapper is not None and hasattr(wrapper, "_ucm_prefetches"))
        ) and not decode_req.is_rebootstrap:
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
        if idle and not for_health_check:
            if _ucm_reset_blockers(getattr(scheduler, "tree_cache", None)):
                return False
        return idle

    original_flush_cache = scheduler_cls.flush_cache

    @wraps(original_flush_cache)
    def flush_cache(scheduler, *args, **kwargs):
        cache = getattr(scheduler, "tree_cache", None)
        if _is_ucm_reset_managed(cache):
            blockers = _ucm_reset_blockers(cache)
            ready = int(not blockers)
            all_reduce = getattr(cache, "_all_reduce_attn_groups", None)
            if callable(all_reduce):
                verdict = torch.tensor([ready], dtype=torch.int, device="cpu")
                all_reduce(verdict, torch.distributed.ReduceOp.MIN)
                ready = int(verdict[0].item())
            if not ready:
                logger.warning(
                    "Cache not flushed because UCM PD still has active or unconfirmed state: %s",
                    blockers or "blocked on peer rank",
                )
                return False
        return original_flush_cache(scheduler, *args, **kwargs)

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
