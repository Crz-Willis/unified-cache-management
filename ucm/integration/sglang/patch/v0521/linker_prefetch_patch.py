"""Backport the external linker prefetch lifecycle from SGLang #45600."""

from __future__ import annotations

import logging
from concurrent.futures import Future
from dataclasses import dataclass
from functools import wraps

import torch
from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.utils import get_storage_hash_str

logger = logging.getLogger(__name__)


@dataclass
class _RestoredPrefix:
    node: object
    lock: object
    indices: torch.Tensor


@dataclass
class _ExternalPrefetch:
    key: RadixKey
    anchor: object
    anchor_lock: object
    prefix: torch.Tensor
    slots: torch.Tensor | None = None
    future: Future[bool] | None = None
    discard: bool = False
    done: bool = False
    restored: _RestoredPrefix | None = None


def _min(cache, values):
    verdict = torch.tensor(values, dtype=torch.int, device="cpu")
    cache._all_reduce_attn_groups(verdict, torch.distributed.ReduceOp.MIN)
    return verdict.tolist()


def _prefetch(wrapper, req, *, match):
    """Reserve and start a device restore, returning its accepted token count."""
    cache = wrapper.cache
    if cache.disable or req.positional_embed_overrides is not None:
        return 0
    page = cache.page_size
    token_ids = req.origin_input_ids
    key = RadixKey(
        token_ids,
        req.extra_key,
        is_bigram=cache.tree_core.is_eagle,
        cache_salt=req.cache_salt,
        limit=req._compute_max_prefix_len(len(token_ids)),
    ).page_aligned(page)
    start = len(match.device_indices)
    anchor = match.last_device_node
    request = req.cache_request_handle
    state = wrapper._ucm_prefetches.get(request)
    if state is not None:
        if (
            not state.done
            and not state.discard
            and start == len(state.prefix)
            and anchor == state.anchor
        ):
            return len(state.key) - start
        # The queue has already rematched the tree with a new request lock.
        _cancel_prefetch(wrapper, request)
        return 0

    if getattr(req, "_ucm_prefetch_attempt", None) == request:
        return 0
    req._ucm_prefetch_attempt = request
    last_hash = cache.get_last_hash_value(anchor) if start else None
    if start >= len(key) or (start and last_hash is None):
        return 0
    hashes = get_storage_hash_str(key[start:], last_hash, page_size=page)
    try:
        hits = wrapper.cache_linker.lookup(
            req.rid, [PoolTransfer(PoolName.KV, keys=hashes)]
        )
    except Exception:
        logger.exception("UCM Decode prefetch lookup failed for %s", req.rid)
        hits = []

    allocator = cache.token_to_kv_pool_allocator
    free_pages = allocator.available_size() // page
    capped_hits = [p for p in hits if p <= free_pages]
    pages = wrapper._sync_restorable_prefix(
        capped_hits, num_pages=len(hashes), device_hit_pages=0
    )
    if not pages:
        return 0

    anchor_lock = cache.inc_lock_ref(anchor).to_dec_params()
    state = _ExternalPrefetch(
        key[: start + pages * page], anchor, anchor_lock, match.device_indices
    )
    try:
        state.slots = allocator.alloc(pages * page)
        if state.slots is not None:
            state.future = wrapper.cache_linker.prefetch(
                [
                    PoolTransfer(
                        PoolName.KV, device_indices=state.slots, keys=hashes[:pages]
                    )
                ]
            )
    except Exception:
        logger.exception("UCM Decode prefetch submission failed for %s", req.rid)
    wrapper._ucm_prefetches[request] = state
    (accepted,) = _min(cache, [state.future is not None])
    if not accepted:
        _cancel_prefetch(wrapper, request)
        return 0
    return pages * page


def _check_prefetch_progress(wrapper, request):
    """Wait for completion when Decode has reserved a device prefix."""
    state = wrapper._ucm_prefetches.get(request)
    return state is None or state.done


def _check_prefetch_events(wrapper, *, synchronize=True):
    pending = [
        (request, state)
        for request, state in wrapper._ucm_prefetches.items()
        if not state.done
    ]
    if not pending:
        return
    verdicts = []
    for request, state in pending:
        future = state.future
        done = future is None or future.done()
        landed = False
        if done and future is not None and not future.cancelled():
            try:
                landed = future.result() is True
            except Exception:
                logger.exception("UCM Decode prefetch failed for %s", request)
        verdicts.append([done, landed and not state.discard])
    if synchronize:
        verdicts = _min(wrapper.cache, verdicts)
    for (request, _), (done, publish) in zip(pending, verdicts, strict=True):
        if done:
            wrapper._finish_prefetch(request, publish=publish)


def _finish_prefetch(wrapper, request, *, publish):
    state = wrapper._ucm_prefetches[request]
    cache = wrapper.cache
    slots = state.slots
    try:
        if not publish:
            if slots is not None:
                cache.token_to_kv_pool_allocator.free(slots)
        else:
            start = len(state.prefix)
            try:
                # chunked=True prevents BackupKV offload and avoids inflating hit_count.
                params = InsertParams(
                    key=state.key,
                    value=torch.cat([state.prefix, slots]),
                    prev_prefix_len=start,
                    chunked=True,
                )
            except Exception:
                cache.token_to_kv_pool_allocator.free(slots)
                raise
            insert_result = cache.insert(params)
            cache.tree_core.mark_external_cache_stored_path(
                insert_result.last_device_node, state.anchor
            )
            # Insertion can free duplicate slots if another request published
            # the same prefix. Use the indices now owned by the radix tree.
            result = cache.match_prefix(MatchPrefixParams(key=state.key))
            if len(result.device_indices) == len(state.key):
                node = result.last_device_node
                state.restored = _RestoredPrefix(
                    node,
                    cache.inc_lock_ref(node).to_dec_params(),
                    result.device_indices[start:],
                )
            else:
                logger.error(
                    "UCM Decode prefetch canonical rematch mismatch for %s: "
                    "got %d tokens, expected %d",
                    request,
                    len(result.device_indices),
                    len(state.key),
                )
    finally:
        cache.dec_lock_ref(state.anchor, state.anchor_lock)
        state.slots = None
        state.done = True
    if state.discard:
        _cancel_prefetch(wrapper, request)


def _cancel_prefetch(wrapper, request):
    state = wrapper._ucm_prefetches.get(request)
    if state is None:
        return
    if not state.done:
        state.discard = True
        if state.future is not None:
            state.future.cancel()
        return
    wrapper._ucm_prefetches.pop(request)
    restored = state.restored
    if restored is not None:
        wrapper.cache.dec_lock_ref(restored.node, restored.lock)


def _take_prefetched_prefix(wrapper, request):
    state = wrapper._ucm_prefetches.get(request)
    if state is not None and state.done:
        return wrapper._ucm_prefetches.pop(request).restored
    return None


def _prefetch_size(wrapper, pool):
    if pool != PoolName.KV:
        return 0
    return sum(
        len(state.slots)
        for state in wrapper._ucm_prefetches.values()
        if state.slots is not None
    )


def apply():
    from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
        UnifiedCacheLinkerWrapper,
    )
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    wrapper = UnifiedCacheLinkerWrapper
    if hasattr(wrapper, "prefetch"):
        return

    original_init = wrapper.__init__

    @wraps(original_init)
    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._ucm_prefetches = {}

    def after_io_stops(original):
        @wraps(original)
        def finish(self):
            for request in tuple(self._ucm_prefetches):
                _cancel_prefetch(self, request)
            original(self)
            # Queues are drained after original(); reap locally without collectives.
            self.check_prefetch_events(synchronize=False)

        return finish

    original_release = wrapper.release_request

    @wraps(original_release)
    def release_request(self, rid):
        for request in tuple(self._ucm_prefetches):
            if request.rid == rid:
                _cancel_prefetch(self, request)
        return original_release(self, rid)

    original_events = UnifiedRadixCache.check_hicache_events

    @wraps(original_events)
    def check_hicache_events(cache):
        result = original_events(cache)
        if cache.linker is not None:
            cache.linker.check_prefetch_events()
        return result

    def count_pending(original):
        @wraps(original)
        def protected_size(cache):
            size = original(cache)
            if cache.linker is not None:
                size += cache.linker.prefetch_size(PoolName.KV)
            return size

        return protected_size

    wrapper.__init__ = init
    wrapper.prefetch = _prefetch
    wrapper.check_prefetch_progress = _check_prefetch_progress
    wrapper.check_prefetch_events = _check_prefetch_events
    wrapper._finish_prefetch = _finish_prefetch
    wrapper.cancel_prefetch = _cancel_prefetch
    wrapper.take_prefetched_prefix = _take_prefetched_prefix
    wrapper.prefetch_size = _prefetch_size
    wrapper.release_request = release_request
    wrapper.reset = after_io_stops(wrapper.reset)
    wrapper.close = after_io_stops(wrapper.close)
    UnifiedRadixCache.check_hicache_events = check_hicache_events
    UnifiedRadixCache.protected_size = count_pending(UnifiedRadixCache.protected_size)
    UnifiedRadixCache.full_protected_size = count_pending(
        UnifiedRadixCache.full_protected_size
    )
