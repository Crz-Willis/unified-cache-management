"""Connect SGLang #47919's decode restore flow to the 0.5.21 linker."""

from contextvars import ContextVar
from functools import wraps
from types import FunctionType


def apply():
    from sglang.srt.disaggregation import decode, decode_hicache_mixin

    from .decode_prealloc import pop_preallocated
    from .pd_conn import UcmKVManager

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
    original_pop = prealloc_queue.pop_preallocated
    # The v0.5.21 queue computes a local total_prefix_len before _pre_alloc.
    # Run the backport against the same globals as the installed decode module.
    patched_pop = FunctionType(
        pop_preallocated.__code__,
        vars(decode),
        name=pop_preallocated.__name__,
        argdefs=pop_preallocated.__defaults__,
        closure=pop_preallocated.__closure__,
    )
    patched_pop.__annotations__ = pop_preallocated.__annotations__
    patched_pop.__kwdefaults__ = pop_preallocated.__kwdefaults__
    original_pre_alloc = prealloc_queue._pre_alloc
    original_required = prealloc_queue._required_alloc_tokens
    original_process = decode_scheduler_mixin.process_decode_queue
    allocation_prefix = ContextVar("ucm_decode_allocation_prefix", default=None)

    def enabled(queue):
        return getattr(queue.scheduler, "enable_decode_linker_prefetch", False)

    @wraps(original_pop)
    def dispatch_pop(queue, *args, **kwargs):
        if not enabled(queue):
            return original_pop(queue, *args, **kwargs)
        return patched_pop(queue, *args, **kwargs)

    @wraps(original_build)
    def build_decode_prefix_match(queue, req, result):
        if not enabled(queue):
            return original_build(queue, req, result)
        # The direct linker has no host tier. Probe storage after admission.
        return prefix_match_type(
            prefix_indices=result.device_indices,
            l2_host_hit_length=0,
            l3_storage_hit_length=0,
            last_device_node=result.last_device_node,
        )

    @wraps(original_start)
    def start_hicache_prefetch(queue, req, prefix_match):
        if not enabled(queue):
            return original_start(queue, req, prefix_match)
        if prefix_match is None or decode._is_fake_transfer(req):
            return
        tokens = queue.tree_cache.linker.prefetch(req, match=prefix_match)
        if tokens is None:
            return False
        prefix_match.l3_storage_hit_length = tokens
        prefix_match.prefetch_registered = tokens > 0

    @wraps(original_pending)
    def hicache_pending_restore_tokens(queue):
        if enabled(queue):
            return 0
        return original_pending(queue)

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
        if isinstance(queue.kv_manager, UcmKVManager) and not enabled(queue):
            # Keep draining regular PC offloads with historical prefetch off.
            queue.tree_cache.check_hicache_events()
        return original_process(scheduler)

    build_decode_prefix_match._ucm_prefetch_backport = True
    prealloc_mixin._build_decode_prefix_match = build_decode_prefix_match
    prealloc_mixin._start_hicache_prefetch = start_hicache_prefetch
    prealloc_mixin._hicache_pending_restore_tokens = hicache_pending_restore_tokens
    transfer_mixin._process_hicache_local_restores = process_hicache_local_restores
    prealloc_queue.pop_preallocated = dispatch_pop
    prealloc_queue._required_alloc_tokens = required_alloc_tokens
    prealloc_queue._pre_alloc = pre_alloc
    decode_scheduler_mixin.process_decode_queue = process_decode_queue
