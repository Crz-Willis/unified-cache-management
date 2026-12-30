"""Connect SGLang #47919's decode restore flow to the 0.5.21 linker."""

import logging
from contextvars import ContextVar
from functools import wraps
from types import FunctionType

logger = logging.getLogger(__name__)


def _complete_decode_restore(decode_req, restored, status):
    """Only hand off a complete prefix after its length was advertised."""
    if restored is None:
        decode_req.hicache_restore_status = status.FAILED
        return
    decode_req.hicache_restored_node = restored.node
    decode_req.hicache_restore_lock_receipt = restored.lock
    decode_req.hicache_restored_kv_indices = restored.indices
    decode_req.hicache_restore_status = status.READY


def apply():
    from sglang.srt.disaggregation import decode, decode_hicache_mixin
    from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
    from sglang.srt.runtime_context import get_disagg, get_memory

    from ucm.integration.sglang.ucm_direct_linker import UcmDirectLinker

    from .decode_prealloc import pop_preallocated

    prealloc_mixin = decode_hicache_mixin.DecodeHiCachePreallocMixin
    transfer_mixin = decode_hicache_mixin.DecodeHiCacheTransferMixin
    prefix_match_type = decode_hicache_mixin.DecodePrefixMatch
    restore_result = decode_hicache_mixin.HiCacheRestoreResult
    prealloc_queue = decode.DecodePreallocQueue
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
    original_allocate = prealloc_queue._alloc_for_decode_prealloc
    original_pre_alloc = prealloc_queue._pre_alloc
    original_required = prealloc_queue._required_alloc_tokens
    allocation_prefix = ContextVar("ucm_decode_allocation_prefix", default=None)

    def enabled(queue):
        return getattr(queue.scheduler, "enable_decode_linker_prefetch", False)

    original_init = prealloc_queue._init_kv_manager

    @wraps(original_init)
    def init_kv_manager(queue):
        cache = queue.tree_cache
        wrapper = getattr(cache, "linker", None)
        cache_linker = getattr(wrapper, "cache_linker", None)
        if not isinstance(cache_linker, UcmDirectLinker) or not getattr(
            cache_linker, "decode_prefetch", False
        ):
            return original_init(queue)

        memory, disagg = get_memory(), get_disagg()
        if (
            memory.disable_radix_cache
            or not disagg.disaggregation_decode_enable_radix_cache
            or memory.enable_hierarchical_cache
            or disagg.disaggregation_decode_retraction_backup == "host_pool"
            or queue.scheduler.enable_hisparse
        ):
            raise ValueError("UCM decode prefetch requires the device radix cache")

        manager = original_init(queue)
        wrapper._ucm_decode_cache = True
        restore = queue.pp_size == 1
        if cache.is_swa_enabled:
            # Pure SWA and shared virtual allocators subclass the separate-pool allocator.
            restore = (
                restore
                and type(queue.token_to_kv_pool_allocator) is SWATokenToKVPoolAllocator
                and isinstance(queue.token_to_kv_pool, decode.SWAKVPool)
                and queue._uses_swa_tail_prealloc()
                and not wrapper._skip_swa
                and hasattr(cache, "dec_swa_lock_only")
            )
        if not restore:
            logger.warning(
                "Disabling UCM decode linker prefetch: requires pp_size=1 and "
                "Full KV or paged separate-pool Hybrid SWA "
                "(got pp_size=%s, is_swa_enabled=%s).",
                queue.pp_size,
                cache.is_swa_enabled,
            )
        queue.scheduler.enable_decode_linker_prefetch = restore
        queue.scheduler.enable_decode_hicache = restore
        return manager

    @wraps(original_pop)
    def dispatch_pop(queue, *args, **kwargs):
        if not enabled(queue):
            return original_pop(queue, *args, **kwargs)
        return patched_pop(queue, *args, **kwargs)

    @wraps(original_build)
    def build_decode_prefix_match(queue, req, result, *, max_prefix_len=None):
        if not enabled(queue):
            return original_build(queue, req, result)
        # The direct linker has no host tier. Probe storage after admission.
        match = prefix_match_type(
            prefix_indices=result.device_indices,
            l2_host_hit_length=0,
            l3_storage_hit_length=0,
            last_device_node=result.last_device_node,
        )

        # v0.5.21 does not carry the scheduler's prefix cap on DecodePrefixMatch.
        match.max_prefix_len = max_prefix_len
        return match

    @wraps(original_start)
    def start_hicache_prefetch(queue, req, prefix_match):
        if not enabled(queue):
            return original_start(queue, req, prefix_match)
        if prefix_match is None or decode._is_fake_transfer(req):
            return
        prefetch = queue.tree_cache.linker.prefetch
        limit = prefix_match.max_prefix_len
        if queue._uses_swa_tail_prealloc():
            _, tail = queue._prealloc_kv_lens(req)
            restored = prefetch(req, limit, swa_tail_len=tail)
        else:
            restored = prefetch(req, limit)
        prefix_match.l3_storage_hit_length = restored or 0
        prefix_match.prefetch_registered = prefix_match.l3_storage_hit_length > 0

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

    @wraps(original_allocate)
    def allocate(queue, allocator, **kwargs):
        # 0.5.21 uses prefix_len for both SWA page counts and last_loc.
        # Only the former includes the page-aligned prefix owned by the linker.
        if enabled(queue) and kwargs["uses_swa_tail"]:
            l1 = kwargs["prefix_len"]
            total = kwargs["total_prefix_len"]
            if total > l1:
                kwargs["prefix_len"] = total
                if not l1:
                    kwargs["prefix_indices"] = kwargs["prefix_indices"].new_full(
                        (1,), -1
                    )
        return original_allocate(queue, allocator, **kwargs)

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
            _complete_decode_restore(
                decode_req, wrapper.take_prefetched_prefix(request), restore_result
            )

    build_decode_prefix_match._ucm_prefetch_backport = True
    prealloc_mixin._build_decode_prefix_match = build_decode_prefix_match
    prealloc_mixin._start_hicache_prefetch = start_hicache_prefetch
    prealloc_mixin._hicache_pending_restore_tokens = hicache_pending_restore_tokens
    transfer_mixin._process_hicache_local_restores = process_hicache_local_restores
    prealloc_queue._init_kv_manager = init_kv_manager
    prealloc_queue.pop_preallocated = dispatch_pop
    prealloc_queue._required_alloc_tokens = required_alloc_tokens
    prealloc_queue._alloc_for_decode_prealloc = allocate
    prealloc_queue._pre_alloc = pre_alloc
