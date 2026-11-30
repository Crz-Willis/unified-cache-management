"""Restore D-side shared-store prefixes into the 0.5.21 radix tree."""

from __future__ import annotations

import logging
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps

import torch
from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.utils import get_storage_hash_str

from ucm.integration.sglang.ucm_direct_store_adapter import UnquiescedTransferError

logger = logging.getLogger(__name__)


@dataclass
class _Prefetch:
    key: RadixKey
    node: object
    lock: object
    prefix: torch.Tensor
    slots: torch.Tensor | None
    future: object


class DecodePrefetch:
    """One outstanding restoration per scheduler, with rank-agreed publication."""

    def __init__(self, cache, linker):
        self.cache = cache
        self.linker = linker
        self.active: tuple[str, _Prefetch] | None = None
        self.ready: dict[str, tuple] = {}
        self.quarantined_slots = []

    def _min(self, *values):
        verdict = torch.tensor(values, dtype=torch.int, device="cpu")
        self.cache._all_reduce_attn_groups(verdict, torch.distributed.ReduceOp.MIN)
        return verdict.tolist()

    def _start(self, req):
        cache = self.cache
        page = cache.page_size
        token_ids = req.origin_input_ids
        if req.positional_embed_overrides is not None:
            return
        key = RadixKey(
            token_ids,
            req.extra_key,
            is_bigram=cache.tree_core.is_eagle,
            cache_salt=req.cache_salt,
            limit=req._compute_max_prefix_len(len(token_ids)),
        ).page_aligned(page)
        match = cache.match_prefix(MatchPrefixParams(key=key))
        start = len(match.device_indices)
        anchor = match.last_device_node
        last_hash = cache.get_last_hash_value(anchor) if start else None
        if start >= len(key) or (start and last_hash is None):
            return
        hashes = get_storage_hash_str(key[start:], last_hash, page_size=page)
        try:
            hits = self.linker.lookup(req.rid, [PoolTransfer(PoolName.KV, keys=hashes)])
        except Exception:
            logger.exception("UCM Decode prefetch lookup failed for %s", req.rid)
            hits = []
        wrapper = cache.linker
        pages = wrapper._sync_restorable_prefix(
            hits, num_pages=len(hashes), device_hit_pages=0
        )
        if not pages:
            return
        receipt = cache.inc_lock_ref(anchor).to_dec_params()
        allocator = cache.token_to_kv_pool_allocator
        # Keep headroom for requests already admitted to Decode. The normal
        # preallocation path remains responsible for evicting tree nodes.
        (free_pages,) = self._min(allocator.available_size() // page)
        pages = min(pages, free_pages)
        if not pages:
            cache.dec_lock_ref(anchor, receipt)
            return
        # Restorable boundaries may be sparse across ranks. Recompute the
        # intersection with the allocation cap before reserving device pages.
        pages = wrapper._sync_restorable_prefix(
            hits, num_pages=pages, device_hit_pages=0
        )
        if not pages:
            cache.dec_lock_ref(anchor, receipt)
            return
        slots = None
        future = None
        try:
            slots = allocator.alloc(pages * page)
            if slots is not None:
                future = self.linker.prefetch(
                    [
                        PoolTransfer(
                            PoolName.KV, device_indices=slots, keys=hashes[:pages]
                        )
                    ]
                )
        except Exception:
            logger.exception("UCM Decode prefetch submission failed for %s", req.rid)
        state = _Prefetch(
            key[: start + pages * page],
            anchor,
            receipt,
            match.device_indices,
            slots,
            future,
        )
        self.active = (req.rid, state)
        (accepted,) = self._min(future is not None)
        if not accepted and future is not None:
            future.cancel()

    def progress(self, live_rids):
        if self.active is None:
            return
        rid, state = self.active
        future = state.future
        publish = rid in live_rids
        if future is not None and not publish:
            future.cancel()
        done = future is None or future.done()
        success = False
        unquiesced = False
        if done and future is not None and not future.cancelled():
            try:
                success = future.result() is True
            except UnquiescedTransferError:
                unquiesced = True
                logger.exception(
                    "UCM Decode prefix slots remain quarantined for %s", rid
                )
            except Exception:
                logger.exception("UCM Decode prefetch failed for %s", rid)
        all_done, all_success, all_quiescent = self._min(
            done, success and publish, not unquiesced
        )
        if not all_done:
            return
        self.active = None
        cache = self.cache
        try:
            if all_success:
                values = torch.cat([state.prefix, state.slots])
                inserted = _insert_stored(
                    cache,
                    InsertParams(
                        key=state.key, value=values, prev_prefix_len=len(state.prefix)
                    ),
                    state.node,
                )
                node = inserted.last_device_node
                self.ready[rid] = (node, cache.inc_lock_ref(node).to_dec_params())
            elif state.slots is not None:
                if all_quiescent:
                    cache.token_to_kv_pool_allocator.free(state.slots)
                else:
                    # A consumed native handle cannot attest that a write stopped.
                    self.quarantined_slots.append(state.slots)
        finally:
            cache.dec_lock_ref(state.node, state.lock)

    def release(self, rid):
        pinned = self.ready.pop(rid, None)
        if pinned is not None:
            self.cache.dec_lock_ref(*pinned)

    def pending_size(self):
        slots = self.active[1].slots if self.active is not None else None
        return (len(slots) if slots is not None else 0) + sum(
            len(indices) for indices in self.quarantined_slots
        )

    def reset(self):
        if self.active is not None:
            _, state = self.active
            if state.future is not None:
                state.future.cancel()
            self.progress(set())
        if self.active is not None or self.quarantined_slots:
            raise RuntimeError("Cannot reset UCM PD with unconfirmed device I/O")
        for rid in list(self.ready):
            self.release(rid)


_stored_insert = ContextVar("ucm_pd_stored_insert", default=None)


def _insert_stored(cache, params, anchor):
    token = _stored_insert.set((cache, anchor))
    try:
        return cache.insert(params)
    finally:
        _stored_insert.reset(token)


def apply():
    from sglang.srt.disaggregation import decode, decode_schedule_batch_mixin
    from sglang.srt.managers.schedule_batch import FINISH_ABORT
    from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
        UnifiedCacheLinkerWrapper,
    )
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    from .pd_conn import UcmKVManager, UcmKVReceiver

    original_waiters = decode.DecodePreallocQueue._update_handshake_waiters
    if getattr(original_waiters, "_ucm_pd", False):
        return

    def prefetcher(queue):
        mgr = queue.kv_manager
        if not isinstance(mgr, UcmKVManager):
            return None
        state = getattr(queue.tree_cache, "_ucm_decode_prefetch", None)
        if state is None:
            state = queue.tree_cache._ucm_decode_prefetch = DecodePrefetch(
                queue.tree_cache, mgr.linker
            )
        return state

    @wraps(original_waiters)
    def update_handshake_waiters(queue, rids_to_check=None, *args, **kwargs):
        original_waiters(queue, rids_to_check, *args, **kwargs)
        state = prefetcher(queue)
        if state is None:
            return
        live = {
            dr.req.rid: dr
            for dr in queue.queue
            if isinstance(dr.kv_receiver, UcmKVReceiver)
            and not isinstance(dr.req.finished_reason, FINISH_ABORT)
        }
        for rid in tuple(state.ready):
            if rid not in live:
                state.release(rid)
        state.progress(live)
        if not state.linker.decode_prefetch:
            return
        for rid, dr in live.items():
            if not dr.waiting_for_input or (
                rids_to_check is not None and rid not in rids_to_check
            ):
                continue
            if dr.is_rebootstrap or getattr(
                dr.kv_receiver, "_ucm_prefetch_started", False
            ):
                continue
            if state.active is not None:
                break
            dr.kv_receiver._ucm_prefetch_started = True
            state._start(dr.req)
        if state.active is not None:
            rid, _ = state.active
            if rid in live:
                live[rid].waiting_for_input = False

    update_handshake_waiters._ucm_pd = True
    decode.DecodePreallocQueue._update_handshake_waiters = update_handshake_waiters

    original_match = decode.DecodePreallocQueue._match_prefix_and_lock

    @wraps(original_match)
    def match_prefix_and_lock(queue, req):
        result = original_match(queue, req)
        state = prefetcher(queue)
        if state is not None:
            state.release(req.rid)
        return result

    decode.DecodePreallocQueue._match_prefix_and_lock = match_prefix_and_lock

    original_linker_match = UnifiedCacheLinkerWrapper.match

    @wraps(original_linker_match)
    def linker_match(wrapper, key, req, result):
        # Only published device prefixes are advertised to Prefill.
        if getattr(wrapper.cache, "_ucm_decode_prefetch", None) is not None:
            return result
        return original_linker_match(wrapper, key, req, result)

    UnifiedCacheLinkerWrapper.match = linker_match

    original_offload = UnifiedCacheLinkerWrapper.offload_nodes

    @wraps(original_offload)
    def offload_nodes(wrapper, node_ids):
        stored = _stored_insert.get()
        if stored is None or stored[0] is not wrapper.cache:
            original_offload(wrapper, node_ids)

    UnifiedCacheLinkerWrapper.offload_nodes = offload_nodes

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

    UnifiedRadixCache.insert = insert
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

    decode_schedule_batch_mixin.maybe_cache_unfinished_req = cache_prebuilt

    original_metadata = decode.DecodePreallocQueue._send_kv_metadata

    @wraps(original_metadata)
    def send_kv_metadata(queue, decode_req, *args, **kwargs):
        if (
            isinstance(decode_req.kv_receiver, UcmKVReceiver)
            and not decode_req.is_rebootstrap
        ):
            decode_req.req._ucm_pd_stores_prompt = True
        return original_metadata(queue, decode_req, *args, **kwargs)

    decode.DecodePreallocQueue._send_kv_metadata = send_kv_metadata

    def count_pending(original):
        @wraps(original)
        def protected_size(cache):
            state = getattr(cache, "_ucm_decode_prefetch", None)
            return original(cache) + (state.pending_size() if state is not None else 0)

        return protected_size

    UnifiedRadixCache.protected_size = count_pending(UnifiedRadixCache.protected_size)
    UnifiedRadixCache.full_protected_size = count_pending(
        UnifiedRadixCache.full_protected_size
    )
    original_reset = UnifiedCacheLinkerWrapper.reset

    @wraps(original_reset)
    def reset(wrapper):
        manager = getattr(wrapper.cache, "_ucm_pd_manager", None)
        if manager is not None:
            manager.prepare_reset()
        original_reset(wrapper)
        state = getattr(wrapper.cache, "_ucm_decode_prefetch", None)
        if state is not None:
            state.reset()

    UnifiedCacheLinkerWrapper.reset = reset

    original_release = UnifiedRadixCache.release_host_resources

    @wraps(original_release)
    def release_host_resources(cache):
        manager = getattr(cache, "_ucm_pd_manager", None)
        if manager is not None:
            manager.teardown()
        return original_release(cache)

    UnifiedRadixCache.release_host_resources = release_host_resources

    cls = decode.SchedulerDisaggregationDecodeMixin
    original_process = cls.process_decode_queue

    @wraps(original_process)
    def process_decode_queue(scheduler):
        queue = scheduler.disagg_decode_prealloc_queue
        if isinstance(queue.kv_manager, UcmKVManager):
            queue.tree_cache.check_hicache_events()
        return original_process(scheduler)

    cls.process_decode_queue = process_decode_queue
