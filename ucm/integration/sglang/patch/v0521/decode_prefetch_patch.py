"""UCM PD decode writeback rules, PC event draining, and flush/reset guards."""

import logging
import time
from contextvars import ContextVar
from functools import wraps

logger = logging.getLogger(__name__)
_skip_offload_cache = ContextVar("ucm_pd_skip_offload_cache", default=None)
_flush_consensus_active = ContextVar("ucm_pd_flush_consensus", default=False)


def _ucm_reset_blockers(cache):
    blockers = {}
    manager = cache._ucm_pd_manager
    if manager.request_status:
        blockers["request_status"] = len(manager.request_status)
    if manager.decode_rooms:
        blockers["decode_rooms"] = len(manager.decode_rooms)
    prefetches = getattr(cache.linker, "_ucm_prefetches", None)
    if prefetches:
        blockers["prefetches"] = len(prefetches)
    return blockers


def apply():
    import torch
    from sglang.srt.disaggregation import decode, decode_schedule_batch_mixin
    from sglang.srt.disaggregation.utils import DisaggregationMode
    from sglang.srt.managers import scheduler as scheduler_module
    from sglang.srt.managers.io_struct import FlushCacheReqOutput
    from sglang.srt.managers.scheduler_components.flush_wrapper import (
        SchedulerFlushWrapper,
    )
    from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
        UnifiedCacheLinkerWrapper,
    )
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    from .pd_conn import UcmKVManager, UcmKVReceiver

    original_offload = UnifiedCacheLinkerWrapper.offload_nodes
    if getattr(original_offload, "_ucm_pd", False):
        return
    original_match = UnifiedCacheLinkerWrapper.match

    def all_reduce_min(cache, values):
        # Reduce only within the same PP stage's attention groups; PP0 handles
        # FlushCacheReqInput before forwarding recv_reqs to PP1+, so blocking on
        # pp_group here would deadlock.
        verdict = torch.tensor(values, dtype=torch.int, device="cpu")
        cache._all_reduce_attn_groups(verdict, torch.distributed.ReduceOp.MIN)
        return verdict.tolist()

    def flush_verdict(scheduler, cache, *, expired=False):
        blockers = _ucm_reset_blockers(cache)
        local_ready = int(
            scheduler.is_fully_idle(ignore_waiting=scheduler._engine_paused)
            and not blockers
        )
        all_ready, not_expired = all_reduce_min(cache, [local_ready, int(not expired)])
        return bool(all_ready), not bool(not_expired), blockers

    def flush_scheduler(wrapper):
        scheduler = getattr(wrapper._flush_cache, "__self__", None)
        if scheduler is None:
            return None, None
        cache = scheduler.tree_cache
        if getattr(cache, "_ucm_pd_manager", None) is None:
            return None, None
        return scheduler, cache

    def run_consensual_flush(wrapper):
        token = _flush_consensus_active.set(True)
        try:
            return wrapper._flush_cache()
        finally:
            _flush_consensus_active.reset(token)

    @wraps(original_match)
    def linker_match(wrapper, key, req, result):
        # Decode gets storage coverage from prefetch, not layer-wise match.
        manager = getattr(wrapper.cache, "_ucm_pd_manager", None)
        if (
            manager is not None
            and manager.disaggregation_mode == DisaggregationMode.DECODE
        ):
            return result
        return original_match(wrapper, key, req, result)

    @wraps(original_offload)
    def offload_nodes(wrapper, node_ids):
        if _skip_offload_cache.get() is not wrapper.cache:
            original_offload(wrapper, node_ids)

    original_prebuilt = decode_schedule_batch_mixin.maybe_cache_unfinished_req

    @wraps(original_prebuilt)
    def cache_prebuilt(req, cache, **kwargs):
        if not getattr(req, "_ucm_pd_stores_prompt", False):
            return original_prebuilt(req, cache, **kwargs)
        req._ucm_pd_stores_prompt = False
        anchor = req.last_node
        prev_protected = req.kv.cache_protected_len
        token = _skip_offload_cache.set(cache)
        try:
            result = original_prebuilt(req, cache, **kwargs)
        finally:
            _skip_offload_cache.reset(token)
        if req.kv.cache_protected_len > prev_protected:
            cache.tree_core.mark_external_cache_stored_path(req.last_node, anchor)
        return result

    original_metadata = decode.DecodePreallocQueue._send_kv_metadata

    @wraps(original_metadata)
    def send_kv_metadata(queue, decode_req, *args, **kwargs):
        if (
            isinstance(decode_req.kv_receiver, UcmKVReceiver)
            and not decode_req.is_rebootstrap
        ):
            decode_req.req._ucm_pd_stores_prompt = True
        return original_metadata(queue, decode_req, *args, **kwargs)

    decode_scheduler_mixin = decode.SchedulerDisaggregationDecodeMixin
    original_process = decode_scheduler_mixin.process_decode_queue

    @wraps(original_process)
    def process_decode_queue(scheduler):
        queue = scheduler.disagg_decode_prealloc_queue
        if (
            isinstance(queue.kv_manager, UcmKVManager)
            and not scheduler.enable_decode_hicache
        ):
            queue.tree_cache.check_hicache_events()
        return original_process(scheduler)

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

    original_handle = SchedulerFlushWrapper.handle

    @wraps(original_handle)
    def handle_flush(wrapper, recv_req):
        scheduler, cache = flush_scheduler(wrapper)
        timeout_s = float(recv_req.timeout_s or 0.0)
        if scheduler is None or wrapper._pending is not None or timeout_s <= 0.0:
            return original_handle(wrapper, recv_req)
        all_ready, _, _ = flush_verdict(scheduler, cache)
        if all_ready:
            return FlushCacheReqOutput(success=run_consensual_flush(wrapper))
        wrapper._pending = (recv_req, time.monotonic() + timeout_s)
        return None

    original_check_pending = SchedulerFlushWrapper.check_pending

    @wraps(original_check_pending)
    def check_pending_flush(wrapper):
        if wrapper._pending is None:
            return
        scheduler, cache = flush_scheduler(wrapper)
        if scheduler is None:
            return original_check_pending(wrapper)
        pending_req, deadline = wrapper._pending
        all_ready, any_expired, _ = flush_verdict(
            scheduler, cache, expired=time.monotonic() >= deadline
        )
        if all_ready:
            output = FlushCacheReqOutput(success=run_consensual_flush(wrapper))
        elif any_expired:
            logger.warning(
                "Deferred flush_cache timed out while waiting for idle state."
            )
            output = FlushCacheReqOutput(
                success=False, message="Timed out waiting for idle state."
            )
        else:
            return
        wrapper._pending = None
        wrapper._ipc_channels.send_to_tokenizer.send_output(output, pending_req)

    scheduler_cls = scheduler_module.Scheduler
    original_flush_cache = scheduler_cls.flush_cache

    @wraps(original_flush_cache)
    def flush_cache(scheduler, *args, **kwargs):
        cache = scheduler.tree_cache
        if (
            not _flush_consensus_active.get()
            and getattr(cache, "_ucm_pd_manager", None) is not None
        ):
            all_ready, _, blockers = flush_verdict(scheduler, cache)
            if not all_ready:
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
    UnifiedRadixCache.release_host_resources = release_host_resources
    decode_schedule_batch_mixin.maybe_cache_unfinished_req = cache_prebuilt
    decode.DecodePreallocQueue._send_kv_metadata = send_kv_metadata
    decode_scheduler_mixin.process_decode_queue = process_decode_queue
    SchedulerFlushWrapper.handle = handle_flush
    SchedulerFlushWrapper.check_pending = check_pending_flush
    scheduler_cls.flush_cache = flush_cache
