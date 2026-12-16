"""Connect SGLang #47919's decode restore flow to the 0.5.21 linker."""

from contextvars import ContextVar
from functools import wraps


def apply():
    from sglang.srt.disaggregation import decode, decode_hicache_mixin
    from sglang.srt.disaggregation.utils import DisaggregationMode
    from sglang.srt.runtime_context import get_disagg, get_memory

    prealloc_mixin = decode_hicache_mixin.DecodeHiCachePreallocMixin
    transfer_mixin = decode_hicache_mixin.DecodeHiCacheTransferMixin
    prefix_match_type = decode_hicache_mixin.DecodePrefixMatch
    restore_result = decode_hicache_mixin.HiCacheRestoreResult
    prealloc_queue = decode.DecodePreallocQueue
    decode_scheduler_mixin = decode.SchedulerDisaggregationDecodeMixin
    original_build = prealloc_mixin._build_decode_prefix_match
    if getattr(original_build, "_ucm_prefetch_backport", False):
        return

    original_start = prealloc_mixin._start_hicache_prefetch
    original_pending = prealloc_mixin._hicache_pending_restore_tokens
    original_restore = transfer_mixin._process_hicache_local_restores
    original_budgets = prealloc_queue._allocatable_token_budgets
    original_admission = prealloc_queue._required_admission_tokens
    original_pre_alloc = prealloc_queue._pre_alloc
    original_required = prealloc_queue._required_alloc_tokens
    original_init = getattr(prealloc_queue, "_init_kv_manager", None)
    original_process = decode_scheduler_mixin.process_decode_queue
    allocation_prefix = ContextVar("ucm_decode_allocation_prefix", default=None)

    def enabled(queue):
        return getattr(queue.scheduler, "enable_decode_linker_prefetch", False)

    def wrap_init(original):
        @wraps(original)
        def init_kv_manager(queue):
            manager = original(queue)
            memory, disagg = get_memory(), get_disagg()
            if (
                disagg.disaggregation_mode
                not in (DisaggregationMode.DECODE, DisaggregationMode.DECODE.value)
                or not memory.enable_unified_cache_external_linker
            ):
                return manager
            wrapper = getattr(getattr(queue, "tree_cache", None), "linker", None)
            cache_linker = getattr(wrapper, "cache_linker", None)
            if cache_linker is None or not hasattr(cache_linker, "decode_prefetch"):
                return manager
            prefetch_enabled = bool(cache_linker.decode_prefetch)
            if prefetch_enabled and (
                memory.disable_radix_cache
                or not disagg.disaggregation_decode_enable_radix_cache
                or memory.enable_hierarchical_cache
                or disagg.disaggregation_decode_retraction_backup == "host_pool"
                or getattr(queue.scheduler, "enable_hisparse", False)
            ):
                raise ValueError("UCM decode prefetch requires the device radix cache")
            queue.scheduler.enable_decode_linker_prefetch = prefetch_enabled
            queue.scheduler.enable_decode_hicache = prefetch_enabled
            return manager

        return init_kv_manager

    @wraps(original_build)
    def build_decode_prefix_match(queue, req, result):
        if not enabled(queue):
            return original_build(queue, req, result)
        tokens = 0
        if not decode._is_fake_transfer(req):
            tokens = queue.tree_cache.linker.prefetch(req, match=result)
        return prefix_match_type(
            prefix_indices=result.device_indices,
            l2_host_hit_length=0,
            l3_storage_hit_length=tokens,
            last_device_node=result.last_device_node,
            prefetch_registered=tokens > 0,
        )

    @wraps(original_start)
    def start_hicache_prefetch(queue, req, prefix_match):
        # 0.5.21 already chose the prefix and allocated the suffix by this
        # point. Linker slots must have been accepted before that decision.
        if not enabled(queue):
            return original_start(queue, req, prefix_match)

    @wraps(original_pending)
    def hicache_pending_restore_tokens(queue):
        if enabled(queue):
            return 0
        return original_pending(queue)

    @wraps(original_budgets)
    def allocatable_token_budgets(
        queue,
        retractable_tokens=None,
        count_retracted=True,
        extra_reserved_reqs=0,
        reserved_tokens=None,
        hicache_reserved_tokens=0,
    ):
        # pop_preallocated accumulates restore_token_count for the host path.
        # Linker-prefetched slots are already deducted by the device allocator.
        return original_budgets(
            queue,
            retractable_tokens=retractable_tokens,
            count_retracted=count_retracted,
            extra_reserved_reqs=extra_reserved_reqs,
            reserved_tokens=reserved_tokens,
            hicache_reserved_tokens=0 if enabled(queue) else hicache_reserved_tokens,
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
        scope = allocation_prefix.get()
        if scope is not None and scope[0] is queue:
            prefix_len = scope[1]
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
        token = allocation_prefix.set((queue, total_prefix_len))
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
            if not queue.tree_cache.check_prefetch_progress(request):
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
        queue = scheduler.disagg_decode_prealloc_queue
        wrapper = getattr(getattr(queue, "tree_cache", None), "linker", None)
        if wrapper is None or not hasattr(wrapper, "_ucm_prefetches"):
            return original_process(scheduler)
        if not enabled(queue):
            # Keep draining regular PC offloads with historical prefetch off.
            queue.tree_cache.check_hicache_events()
            return original_process(scheduler)
        result = original_process(scheduler)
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
    prealloc_mixin._start_hicache_prefetch = start_hicache_prefetch
    prealloc_mixin._hicache_pending_restore_tokens = hicache_pending_restore_tokens
    transfer_mixin._process_hicache_local_restores = process_hicache_local_restores
    prealloc_queue._allocatable_token_budgets = allocatable_token_budgets
    prealloc_queue._required_admission_tokens = required_admission_tokens
    prealloc_queue._required_alloc_tokens = required_alloc_tokens
    prealloc_queue._pre_alloc = pre_alloc
    if original_init is not None:
        prealloc_queue._init_kv_manager = wrap_init(original_init)
    decode_scheduler_mixin.process_decode_queue = process_decode_queue
