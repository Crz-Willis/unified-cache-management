"""Backport the external linker prefetch lifecycle from SGLang #45600."""

from __future__ import annotations

import logging
from concurrent.futures import Future
from dataclasses import dataclass
from functools import wraps

import torch
from sglang.srt.mem_cache.base_prefix_cache import InsertParams
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.components import (
    ComponentType,
    LinkerTransferPhase,
)
from sglang.srt.mem_cache.utils import get_storage_hash_str

from .decode_prefetch_patch import _insert_stored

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
    """Return accepted tokens, or None if fallback needs fresh admission."""
    cache = wrapper.cache
    if cache.disable or req.positional_embed_overrides is not None:
        return 0
    page = cache.page_size
    token_ids = req.origin_input_ids
    max_prefix_len = req._compute_max_prefix_len(len(token_ids))
    key = RadixKey(
        token_ids,
        req.extra_key,
        is_bigram=cache.tree_core.is_eagle,
        cache_salt=req.cache_salt,
        limit=max_prefix_len,
    ).page_aligned(page)
    start = len(match.prefix_indices)
    anchor = match.last_device_node
    request = req.cache_request_handle
    if request in wrapper._ucm_prefetches:
        return 0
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

    available = cache.token_to_kv_pool_allocator.available_size()
    min_free, neg_max_free, capacity = _min(
        cache, [available, -available, available + cache.evictable_size()]
    )
    # FULL.LOAD computes its own eviction shortfall. If ranks disagree on
    # free space, use only common free slots to avoid divergent evictions.
    if min_free != -neg_max_free:
        capacity = min_free
    # Valid restore boundaries can be sparse. Apply the memory cap before
    # intersecting the valid boundaries across the attention ranks.
    pages = wrapper._sync_restorable_prefix(
        hits, num_pages=min(len(hashes), capacity // page), device_hit_pages=0
    )
    if not pages:
        return 0

    anchor_lock = cache.inc_lock_ref(anchor).to_dec_params()
    state = _ExternalPrefetch(
        key[: start + pages * page], anchor, anchor_lock, match.prefix_indices
    )
    try:
        transfer = cache.components[ComponentType.FULL].build_external_linker_transfer(
            LinkerTransferPhase.LOAD, None, hashes[:pages]
        )
        if transfer is not None:
            state.slots = transfer.device_indices
            state.future = wrapper.cache_linker.prefetch([transfer])
    except Exception:
        logger.exception("UCM Decode prefetch submission failed for %s", req.rid)
    wrapper._ucm_prefetches[request] = state
    (accepted,) = _min(cache, [state.future is not None])
    if not accepted:
        _cancel_prefetch(wrapper, request)
        # Fallback needs the full admission budget. A peer can still be
        # writing into its allocation even after cancellation.
        _check_prefetch_events(wrapper)
        return None if request in wrapper._ucm_prefetches else 0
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
    # Detach before publication: insertion can consume or free the slots
    # even if collecting the canonical indices subsequently fails.
    state = wrapper._ucm_prefetches.pop(request)
    cache = wrapper.cache
    slots = state.slots
    try:
        if publish:
            assert slots is not None
            start = len(state.prefix)
            try:
                value = torch.cat([state.prefix, slots])
            except Exception:
                cache.token_to_kv_pool_allocator.free(slots)
                raise
            inserted = _insert_stored(
                cache,
                InsertParams(
                    key=state.key,
                    value=value,
                    prev_prefix_len=start,
                ),
                state.anchor,
            )
            node = inserted.last_device_node
            indices = cache.tree_core.collect_full_device_indices(node, state.anchor)
            assert len(indices) == len(state.key) - start
            state.restored = _RestoredPrefix(
                node, cache.inc_lock_ref(node).to_dec_params(), indices
            )
        elif slots is not None:
            cache.token_to_kv_pool_allocator.free(slots)
    finally:
        cache.dec_lock_ref(state.anchor, state.anchor_lock)
    state.slots = None
    state.done = True
    if not state.discard:
        wrapper._ucm_prefetches[request] = state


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
    if getattr(wrapper, "_ucm_prefetch_backport", False):
        return

    original_init = wrapper.__init__

    @wraps(original_init)
    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self._ucm_prefetches = {}

    def after_io_stops(original, *, resetting):
        @wraps(original)
        def finish(self):
            for request in tuple(self._ucm_prefetches):
                _cancel_prefetch(self, request)
            original(self)
            # Closing a single worker must not enter attention collectives.
            self.check_prefetch_events(synchronize=resetting)
            if resetting and self._ucm_prefetches:
                raise RuntimeError("Cannot reset UCM PD with active prefetch I/O")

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
        if isinstance(cache.linker, wrapper):
            cache.linker.check_prefetch_events()
        return result

    original_progress = UnifiedRadixCache.check_prefetch_progress

    @wraps(original_progress)
    def check_prefetch_progress(cache, request):
        if (
            isinstance(cache.linker, wrapper)
            and request in cache.linker._ucm_prefetches
        ):
            return cache.linker.check_prefetch_progress(request)
        return original_progress(cache, request)

    def count_pending(original):
        @wraps(original)
        def protected_size(cache):
            size = original(cache)
            if isinstance(cache.linker, wrapper):
                size += cache.linker.prefetch_size(PoolName.KV)
            return size

        return protected_size

    wrapper.__init__ = init
    wrapper.prefetch = _prefetch
    wrapper.check_prefetch_progress = _check_prefetch_progress
    wrapper.check_prefetch_events = _check_prefetch_events
    wrapper._finish_prefetch = _finish_prefetch
    wrapper.take_prefetched_prefix = _take_prefetched_prefix
    wrapper.prefetch_size = _prefetch_size
    wrapper.release_request = release_request
    wrapper.reset = after_io_stops(wrapper.reset, resetting=True)
    wrapper.close = after_io_stops(wrapper.close, resetting=False)
    UnifiedRadixCache.check_hicache_events = check_hicache_events
    UnifiedRadixCache.check_prefetch_progress = check_prefetch_progress
    UnifiedRadixCache.protected_size = count_pending(UnifiedRadixCache.protected_size)
    UnifiedRadixCache.full_protected_size = count_pending(
        UnifiedRadixCache.full_protected_size
    )
    wrapper._ucm_prefetch_backport = True
