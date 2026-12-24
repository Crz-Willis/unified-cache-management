"""Connect SGLang #47919's decode restore flow to the 0.5.21 linker."""

from contextvars import ContextVar
from functools import wraps


def apply():
    from sglang.srt.disaggregation import decode, decode_hicache_mixin

    prealloc_mixin = decode_hicache_mixin.DecodeHiCachePreallocMixin
    transfer_mixin = decode_hicache_mixin.DecodeHiCacheTransferMixin
    prefix_match_type = decode_hicache_mixin.DecodePrefixMatch
    restore_result = decode_hicache_mixin.HiCacheRestoreResult
    prealloc_queue = decode.DecodePreallocQueue
    decode_scheduler_mixin = decode.SchedulerDisaggregationDecodeMixin
    original_build = prealloc_mixin._build_decode_prefix_match
    if getattr(original_build, "_ucm_prefetch_backport", False):
        return

    class _LinkerPrefixMatch(prefix_match_type):
        # Linker-prefetched slots are already deducted by the device allocator;
        # avoid double-counting them in HiCache host restore reservations.
        @property
        def restore_token_count(self) -> int:
            return 0

    original_restore = transfer_mixin._process_hicache_local_restores
    original_admission = prealloc_queue._required_admission_tokens
    original_pre_alloc = prealloc_queue._pre_alloc
    original_required = prealloc_queue._required_alloc_tokens
    original_process = decode_scheduler_mixin.process_decode_queue
    allocation_prefix = ContextVar("ucm_decode_allocation_prefix", default=None)

    def enabled(queue):
        return getattr(queue.scheduler, "enable_decode_linker_prefetch", False)

    @wraps(original_build)
    def build_decode_prefix_match(queue, req, result):
        if not enabled(queue):
            return original_build(queue, req, result)
        tokens = 0
        if not decode._is_fake_transfer(req):
            tokens = queue.tree_cache.linker.prefetch(req, match=result)
        return _LinkerPrefixMatch(
            prefix_indices=result.device_indices,
            l2_host_hit_length=0,
            l3_storage_hit_length=tokens,
            last_device_node=result.last_device_node,
            prefetch_registered=tokens > 0,
        )

    @wraps(original_admission)
    def required_admission_tokens(
        queue, req, allocated_tokens, prefix_len, retractable_tokens
    ):
        if enabled(queue):
            state = queue.tree_cache.linker._ucm_prefetches.get(
                req.cache_request_handle
            )
            if (
                state is not None
                and not state.discard
                and not state.done
                and len(state.prefix) == prefix_len
            ):
                prefix_len = len(state.key)
                allocated_tokens = original_required(
                    queue,
                    fill_len=queue._pre_alloc_fill_len(req),
                    prefix_len=prefix_len,
                )
        return original_admission(
            queue, req, allocated_tokens, prefix_len, retractable_tokens
        )

    @wraps(original_required)
    def required_alloc_tokens(queue, *, fill_len, prefix_len):
        override = allocation_prefix.get()
        if override is not None:
            prefix_len = override
        return original_required(queue, fill_len=fill_len, prefix_len=prefix_len)

    @wraps(original_pre_alloc)
    def pre_alloc(
        queue, req, prefix_indices=None, prefix_len=None, total_prefix_len=None
    ):
        # The native method still needs the L1 indices for its page table.
        # Apply the exemption only to its capacity and eviction estimate.
        args = (queue, req, prefix_indices, prefix_len, total_prefix_len)
        if (
            not enabled(queue)
            or total_prefix_len is None
            or total_prefix_len <= (prefix_len or 0)
        ):
            return original_pre_alloc(*args)
        token = allocation_prefix.set(total_prefix_len)
        try:
            return original_pre_alloc(*args)
        finally:
            allocation_prefix.reset(token)

    @wraps(original_restore)
    def process_hicache_local_restores(queue, decode_reqs):
        if not enabled(queue):
            return original_restore(queue, decode_reqs)
        wrapper = queue.tree_cache.linker
        for decode_req in decode_reqs:
            if decode_req.hicache_restore_status != restore_result.PENDING:
                continue
            match = decode_req.prefix_match
            if match is None or not match.prefetch_registered:
                decode_req.hicache_restore_status = restore_result.READY
                continue
            request = decode_req.req.cache_request_handle
            if not wrapper.check_prefetch_progress(request):
                continue
            restored = wrapper.take_prefetched_prefix(request)
            if restored is None:
                # This length was already advertised to Prefill. Never decode
                # with a gap in the committed page table.
                decode_req.hicache_restore_status = restore_result.FAILED
                continue
            decode_req.hicache_restored_node = restored.node
            decode_req.hicache_restore_lock_receipt = restored.lock
            decode_req.hicache_restored_kv_indices = restored.indices
            decode_req.hicache_restore_status = restore_result.READY

    @wraps(original_process)
    def process_decode_queue(scheduler):
        result = original_process(scheduler)
        queue = scheduler.disagg_decode_prealloc_queue
        if not enabled(queue):
            return result
        wrapper = queue.tree_cache.linker
        if wrapper._ucm_prefetches:
            # A failed bootstrap can be removed before creating a transfer
            # entry, so it never reaches the native transfer cleanup hook.
            live = {
                entry.req.cache_request_handle
                for entries in (queue.queue, queue.transfer_queue.queue)
                for entry in entries
            }
            for request in wrapper._ucm_prefetches.keys() - live:
                wrapper.cancel_prefetch(request)
        return result

    build_decode_prefix_match._ucm_prefetch_backport = True
    prealloc_mixin._build_decode_prefix_match = build_decode_prefix_match
    transfer_mixin._process_hicache_local_restores = process_hicache_local_restores
    prealloc_queue._required_admission_tokens = required_admission_tokens
    prealloc_queue._required_alloc_tokens = required_alloc_tokens
    prealloc_queue._pre_alloc = pre_alloc
    decode_scheduler_mixin.process_decode_queue = process_decode_queue
