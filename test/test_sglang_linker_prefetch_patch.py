import sys
import unittest
from concurrent.futures import Future
from contextvars import ContextVar
from functools import partial, wraps
from types import FunctionType, ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from common.sglang_utils import load_source


class RadixKey(tuple):
    def __new__(cls, tokens, extra_key, *, is_bigram, cache_salt, limit):
        return super().__new__(cls, tokens[:limit])

    def page_aligned(self, page):
        return self[: len(self) // page * page]


def insert(cache, params, anchor):
    cache.inserted = (params, anchor)
    return SimpleNamespace(last_device_node=2)


def setup_full_component(cache):
    full = Mock()
    cache.components = {"full": full}
    full.build_external_linker_transfer.return_value = SimpleNamespace(
        name="kv", device_indices=np.arange(4, 8)
    )
    # Insertion can deduplicate pages and change ownership of the slots.
    cache.tree_core.collect_full_device_indices = Mock(return_value=np.arange(104, 108))
    return full.build_external_linker_transfer


pool = SimpleNamespace(KV="kv")
linker_patch = load_source(
    "ucm/integration/sglang/patch/v0521/linker_prefetch_patch.py",
    torch=SimpleNamespace(
        tensor=lambda values, **_: np.array(values, dtype=int),
        int=int,
        cat=np.concatenate,
        distributed=SimpleNamespace(ReduceOp=SimpleNamespace(MIN="min")),
    ),
    wraps=wraps,
    RadixKey=RadixKey,
    ComponentType=SimpleNamespace(FULL="full"),
    LinkerTransferPhase=SimpleNamespace(LOAD="load"),
    InsertParams=SimpleNamespace,
    PoolName=pool,
    PoolTransfer=lambda name, **kwargs: SimpleNamespace(name=name, **kwargs),
    get_storage_hash_str=lambda ids, last, page_size: list(ids[::page_size]),
    _insert_stored=insert,
)


class WrapperPrefetchTest(unittest.TestCase):
    def setUp(self):
        self.request = SimpleNamespace(
            rid="req",
            cache_request_handle="attempt",
            positional_embed_overrides=None,
            origin_input_ids=list(range(12)),
            extra_key=None,
            cache_salt=None,
            _compute_max_prefix_len=lambda n: n - 1,
        )
        self.match = SimpleNamespace(prefix_indices=np.arange(4), last_device_node=1)
        self.cache = Mock(
            disable=False,
            page_size=4,
            tree_core=SimpleNamespace(is_eagle=False),
        )
        self.cache.evictable_size.return_value = 0
        self.cache.token_to_kv_pool_allocator.available_size.return_value = 4
        self.build_transfer = setup_full_component(self.cache)
        self.future = Future()
        self.wrapper = Mock(cache=self.cache, _ucm_prefetches={})
        self.wrapper.cache_linker.lookup.return_value = [1]
        self.wrapper.cache_linker.prefetch.return_value = self.future
        self.wrapper._sync_restorable_prefix.side_effect = (
            lambda hits, num_pages, device_hit_pages: max(
                (hit for hit in hits if hit <= num_pages), default=0
            )
        )
        self.wrapper._finish_prefetch.side_effect = (
            lambda *args, **kwargs: linker_patch._finish_prefetch(
                self.wrapper, *args, **kwargs
            )
        )

    def start(self):
        return linker_patch._prefetch(self.wrapper, self.request, match=self.match)

    def test_waits_for_peer_then_hands_off_canonical_indices(self):
        self.assertEqual(self.start(), 4)
        self.assertEqual(linker_patch._prefetch_size(self.wrapper, pool.KV), 4)
        self.future.set_result(True)
        self.cache._all_reduce_attn_groups.side_effect = lambda values, _: values.fill(
            0
        )
        linker_patch._check_prefetch_events(self.wrapper)
        self.assertFalse(linker_patch._check_prefetch_progress(self.wrapper, "attempt"))
        self.cache._all_reduce_attn_groups.side_effect = None
        linker_patch._check_prefetch_events(self.wrapper)
        restored = linker_patch._take_prefetched_prefix(self.wrapper, "attempt")
        self.assertEqual(restored.node, 2)
        self.cache.tree_core.collect_full_device_indices.assert_called_once_with(2, 1)
        self.cache.match_prefix.assert_not_called()
        np.testing.assert_array_equal(restored.indices, [104, 105, 106, 107])
        self.cache.dec_lock_ref.assert_called_once()
        self.assertEqual(linker_patch._prefetch_size(self.wrapper, pool.KV), 0)

    def test_warm_cache_delegates_eviction_and_allocation_to_full(self):
        allocator = self.cache.token_to_kv_pool_allocator
        allocator.available_size.return_value = 0
        self.cache.evictable_size.return_value = 4
        self.assertEqual(self.start(), 4)
        self.build_transfer.assert_called_once_with("load", None, [4])
        self.wrapper.cache_linker.prefetch.assert_called_once_with(
            [self.build_transfer.return_value]
        )
        allocator.alloc.assert_not_called()
        self.cache.evict_for_alloc.assert_not_called()

    def test_different_rank_budgets_only_use_common_free_pages(self):
        self.cache.evictable_size.return_value = 8
        self.request.origin_input_ids = list(range(16))
        self.wrapper.cache_linker.lookup.return_value = [1, 2]

        def more_free_on_peer(values, _):
            if values.shape == (3,):
                values[:] = np.minimum(values, [8, -8, 12])

        self.cache._all_reduce_attn_groups.side_effect = more_free_on_peer
        self.assertEqual(self.start(), 4)
        self.build_transfer.assert_called_once_with("load", None, [4])

    def test_no_common_free_page_skips_load_when_peer_would_evict(self):
        def no_free_on_peer(values, _):
            if values.shape == (3,):
                values[:] = np.minimum(values, [0, 0, 8])

        self.cache._all_reduce_attn_groups.side_effect = no_free_on_peer
        self.assertEqual(self.start(), 0)
        self.build_transfer.assert_not_called()
        self.cache.inc_lock_ref.assert_not_called()

    def test_load_declined_releases_anchor_without_submitting(self):
        self.build_transfer.return_value = None
        self.assertEqual(self.start(), 0)
        self.wrapper.cache_linker.prefetch.assert_not_called()
        self.cache.token_to_kv_pool_allocator.free.assert_not_called()
        self.cache.dec_lock_ref.assert_called_once()
        self.assertFalse(self.wrapper._ucm_prefetches)

    def test_submission_declined_releases_component_slots(self):
        self.wrapper.cache_linker.prefetch.return_value = None
        self.assertEqual(self.start(), 0)
        self.cache.token_to_kv_pool_allocator.free.assert_called_once_with(
            self.build_transfer.return_value.device_indices
        )
        self.assertFalse(self.wrapper._ucm_prefetches)
        self.cache.inc_lock_ref.assert_called_once_with(self.match.last_device_node)
        self.cache.dec_lock_ref.assert_called_once_with(
            self.match.last_device_node,
            self.cache.inc_lock_ref.return_value.to_dec_params.return_value,
        )
        self.wrapper.cache_linker.prefetch.return_value = self.future
        self.assertEqual(self.start(), 4)

    def test_peer_submission_rejection_keeps_slots_until_io_stops(self):
        self.future.set_running_or_notify_cancel()

        def reject_on_peer(values, _):
            if values.shape == (1,) and self.wrapper.cache_linker.prefetch.called:
                values[0] = 0

        self.cache._all_reduce_attn_groups.side_effect = reject_on_peer
        self.assertIsNone(self.start())
        linker_patch._check_prefetch_events(self.wrapper)
        self.cache.token_to_kv_pool_allocator.free.assert_not_called()
        self.future.set_result(True)
        linker_patch._check_prefetch_events(self.wrapper)
        self.cache.token_to_kv_pool_allocator.free.assert_called_once()
        self.assertEqual(self.wrapper._ucm_prefetches, {})
        self.wrapper.cache_linker.prefetch.assert_called_once()

    def test_duplicate_submission_keeps_existing_read(self):
        self.assertEqual(self.start(), 4)
        self.assertEqual(self.start(), 0)
        self.wrapper.cache_linker.prefetch.assert_called_once()

    def test_collect_error_does_not_repeat_publication(self):
        self.assertEqual(self.start(), 4)
        self.future.set_result(True)
        self.cache.tree_core.collect_full_device_indices.side_effect = RuntimeError(
            "collect"
        )
        with self.assertRaisesRegex(RuntimeError, "collect"):
            linker_patch._check_prefetch_events(self.wrapper)
        linker_patch._check_prefetch_events(self.wrapper)
        self.cache.dec_lock_ref.assert_called_once()
        self.cache.token_to_kv_pool_allocator.free.assert_not_called()
        self.assertFalse(self.wrapper._ucm_prefetches)

    def test_cancel_running_read_waits_before_recycling(self):
        self.future.set_running_or_notify_cancel()
        self.assertEqual(self.start(), 4)
        linker_patch._cancel_prefetch(self.wrapper, "attempt")
        linker_patch._check_prefetch_events(self.wrapper)
        self.cache.token_to_kv_pool_allocator.free.assert_not_called()
        self.future.set_result(True)
        linker_patch._check_prefetch_events(self.wrapper)
        self.cache.token_to_kv_pool_allocator.free.assert_called_once()
        self.cache.dec_lock_ref.assert_called_once()
        self.cache.match_prefix.assert_not_called()
        self.assertFalse(self.wrapper._ucm_prefetches)

    def test_failed_prefetch_frees_slots(self):
        self.assertEqual(self.start(), 4)
        self.future.set_result(False)
        linker_patch._check_prefetch_events(self.wrapper)
        self.assertIsNone(linker_patch._take_prefetched_prefix(self.wrapper, "attempt"))
        self.cache.token_to_kv_pool_allocator.free.assert_called_once()
        self.assertEqual(linker_patch._prefetch_size(self.wrapper, pool.KV), 0)

    def test_close_reaps_local_prefetch_without_attention_collective(self):
        class BaseLinker:
            pass

        class Wrapper:
            def __init__(self, cache, cache_linker):
                self.cache, self.cache_linker = cache, cache_linker

            def reset(self):
                pass

            def close(self):
                pass

            def release_request(self, rid):
                pass

        class Cache:
            check_hicache_events = Mock()
            check_prefetch_progress = Mock()
            protected_size = Mock()
            full_protected_size = Mock()

        linker_path = "sglang.srt.mem_cache.unified_cache.unified_cache_linker"
        cache_path = "sglang.srt.mem_cache.unified_radix_cache"
        with patch.dict(
            sys.modules,
            {
                linker_path: SimpleNamespace(
                    UnifiedCacheLinker=BaseLinker, UnifiedCacheLinkerWrapper=Wrapper
                ),
                cache_path: SimpleNamespace(UnifiedRadixCache=Cache),
            },
        ):
            linker_patch.apply()
            linker_patch.apply()
        wrapper = Wrapper(self.cache, BaseLinker())
        self.assertFalse(hasattr(wrapper.cache_linker, "prefetch"))
        self.assertEqual(self.start(), 4)
        wrapper._ucm_prefetches.update(self.wrapper._ucm_prefetches)
        self.cache._all_reduce_attn_groups.reset_mock()
        wrapper.close()
        self.cache._all_reduce_attn_groups.assert_not_called()
        self.cache.token_to_kv_pool_allocator.free.assert_called_once()
        self.assertEqual(wrapper.prefetch_size(pool.KV), 0)


class DecodeIntegrationTest(unittest.TestCase):
    def setUp(self):
        class PreallocMixin:
            _build_decode_prefix_match = Mock(_ucm_prefetch_backport=False)
            _start_hicache_prefetch = Mock()
            _hicache_pending_restore_tokens = Mock(return_value=99)

        class TransferMixin:
            _process_hicache_local_restores = Mock()

        class PrefixMatch(SimpleNamespace):
            @property
            def l1_prefix_len(self):
                return len(self.prefix_indices)

            @property
            def decode_prefix_len(self):
                return self.l1_prefix_len + self.l3_storage_hit_length

            @property
            def restore_token_count(self):
                return self.l3_storage_hit_length

        class PreallocQueue(PreallocMixin):
            pop_preallocated = Mock(return_value="native")
            _allocatable_token_budgets = Mock(return_value=12)

            def _pre_alloc_fill_len(self, req):
                return 12

            def _required_alloc_tokens(self, *, fill_len, prefix_len):
                return fill_len - prefix_len

            def _required_admission_tokens(
                self, req, allocated_tokens, prefix_len, retractable_tokens
            ):
                return allocated_tokens, prefix_len

            def _pre_alloc(self, req, prefix_indices, prefix_len, total_prefix_len):
                return prefix_len, self._required_alloc_tokens(
                    fill_len=12, prefix_len=prefix_len
                )

        class SchedulerMixin:
            process_decode_queue = Mock()

        self.status = SimpleNamespace(PENDING="pending", READY="ready", FAILED="failed")
        module = load_source(
            "ucm/integration/sglang/patch/v0521/decode_linker_prefetch_patch.py",
            FunctionType=FunctionType,
            ContextVar=ContextVar,
            wraps=wraps,
        )
        module.__package__ = "ucm.integration.sglang.patch.v0521"
        disagg = ModuleType("sglang.srt.disaggregation")
        disagg.decode = SimpleNamespace(
            FINISH_ABORT=type("Abort", (), {}),
            StateType=Mock(),
            _is_npu=False,
            get_disagg=lambda: SimpleNamespace(
                disaggregation_decode_enable_radix_cache=True,
                disaggregation_decode_host_receive_threshold=0,
            ),
            DecodePreallocQueue=PreallocQueue,
            SchedulerDisaggregationDecodeMixin=SchedulerMixin,
            _is_fake_transfer=lambda req: False,
        )
        disagg.decode_hicache_mixin = SimpleNamespace(
            DecodeHiCachePreallocMixin=PreallocMixin,
            DecodeHiCacheTransferMixin=TransferMixin,
            DecodePrefixMatch=PrefixMatch,
            HiCacheRestoreResult=self.status,
        )
        with patch.dict(
            sys.modules,
            {
                module.__package__
                + ".decode_prealloc": load_source(
                    "ucm/integration/sglang/patch/v0521/decode_prealloc.py"
                ),
                disagg.__name__: disagg,
                module.__package__ + ".pd_conn": SimpleNamespace(UcmKVManager=object),
            },
        ):
            module.apply()
        self.prealloc = PreallocQueue()
        self.transfer = TransferMixin()
        self.wrapper = Mock(_ucm_prefetches={})
        self.cache = Mock(linker=self.wrapper)
        self.scheduler = SimpleNamespace(enable_decode_linker_prefetch=True)
        for queue in (self.prealloc, self.transfer):
            queue.tree_cache = self.cache
            queue.scheduler = self.scheduler

    def _queue_request(self):
        q = self.prealloc
        q.pp_size = 1
        q.scheduler = SimpleNamespace(
            enable_decode_linker_prefetch=True,
            enable_decode_hicache=True,
            enable_hisparse=False,
            enable_priority_scheduling=False,
            enable_lora=False,
            running_batch=SimpleNamespace(reqs=[]),
        )
        req = SimpleNamespace(
            cache_request_handle="attempt",
            finished_reason=None,
            kv=SimpleNamespace(req_pool_idx=0),
        )
        entry = SimpleNamespace(req=req, waiting_for_input=True, is_rebootstrap=False)
        q.queue = [entry]
        q._resolve_pending_reqs = Mock()
        q._update_handshake_waiters = Mock()
        q._uses_swa_tail_prealloc = Mock(return_value=False)
        q._uses_swa_reservation = Mock(return_value=False)
        q.req_to_metadata_buffer_idx_allocator = Mock()
        q.req_to_metadata_buffer_idx_allocator.available_size.return_value = 1
        q.req_to_token_pool = SimpleNamespace(
            available_size=lambda: 1, req_to_token=[list(range(12))]
        )
        q.kv_manager = SimpleNamespace(kv_args=SimpleNamespace(state_types=[]))
        q.token_to_kv_pool_allocator = SimpleNamespace(
            page_size=4,
            translate_kv_indices_for_transfer=lambda indices: indices,
        )
        q._rebootstrap_prefill_len = lambda req: 12
        q._release_matched_prefix_lock = Mock()
        result = SimpleNamespace(device_indices=list(range(4)), last_device_node=1)
        q._match_prefix_and_lock = lambda req: q._build_decode_prefix_match(req, result)
        q._prealloc_reservation_fits = Mock(return_value=True)
        q._send_kv_metadata = Mock()
        return entry

    def test_rejected_admission_then_warm_restore(self):
        entry = self._queue_request()
        q = self.prealloc
        q._prealloc_reservation_fits.return_value = False
        self.assertEqual(q.pop_preallocated(), ([], []))
        self.wrapper.prefetch.assert_not_called()
        q._release_matched_prefix_lock.assert_called_once_with(entry.req)
        q._prealloc_reservation_fits.return_value = True
        self.wrapper.prefetch.return_value = 4
        events = Mock()
        events.attach_mock(q._prealloc_reservation_fits, "admit")
        events.attach_mock(self.wrapper.prefetch, "prefetch")
        events.attach_mock(q._send_kv_metadata, "send")
        with patch.object(q, "_pre_alloc", wraps=q._pre_alloc) as alloc:
            events.attach_mock(alloc, "allocate")
            self.assertEqual(q.pop_preallocated(), ([entry], []))
            alloc.assert_called_once_with(entry.req, list(range(4)), 4, 8)
        self.assertEqual(
            [c[0] for c in events.mock_calls], ["admit", "prefetch", "allocate", "send"]
        )
        self.assertEqual(entry.req.kv.cache_protected_len, 8)
        q._send_kv_metadata.assert_called_once_with(
            entry, list(range(8, 12)), 4, [], decode_prefix_len=8
        )
        self.assertEqual(
            q._allocatable_token_budgets.call_args.kwargs["hicache_reserved_tokens"], 0
        )
        self.assertEqual(q._pre_alloc(entry.req, list(range(4)), 4, 8), (4, 4))
        self.assertEqual(q._required_alloc_tokens(fill_len=12, prefix_len=4), 8)

    def test_miss_or_rejected_submission_only_advertises_l1(self):
        entry = self._queue_request()
        self.wrapper.prefetch.return_value = 0
        self.prealloc.pop_preallocated()
        self.assertFalse(entry.prefix_match.prefetch_registered)
        self.prealloc._send_kv_metadata.assert_called_once_with(
            entry, list(range(4, 12)), 4, [], decode_prefix_len=4
        )

    def test_draining_rejected_read_defers_allocation_until_retry(self):
        entry = self._queue_request()
        q = self.prealloc
        self.wrapper.prefetch.return_value = None
        self.cache.check_prefetch_progress.side_effect = [False, True]
        with patch.object(q, "_pre_alloc", wraps=q._pre_alloc) as alloc:
            self.assertEqual(q.pop_preallocated(), ([], []))
            self.assertEqual(q.queue, [entry])
            self.assertEqual(q.pop_preallocated(), ([], []))
            q._release_matched_prefix_lock.assert_called_once_with(entry.req)
            alloc.assert_not_called()
            q._send_kv_metadata.assert_not_called()
            self.assertEqual(q.pop_preallocated(), ([entry], []))
            alloc.assert_called_once_with(entry.req, list(range(4)), 4, 4)
            self.wrapper.prefetch.assert_called_once()

    def test_fatal_metadata_error_does_not_cancel_other_requests(self):
        self._queue_request()
        self.prealloc.queue.append(SimpleNamespace(req=Mock()))
        self.wrapper.prefetch.return_value = 4
        self.prealloc._send_kv_metadata.side_effect = RuntimeError("metadata")
        with self.assertRaisesRegex(RuntimeError, "metadata"):
            self.prealloc.pop_preallocated()
        self.wrapper.cancel_prefetch.assert_not_called()

    def test_eviction_estimate_scope_resets_on_error(self):
        q = self.prealloc
        with patch.object(
            q, "_required_alloc_tokens", side_effect=RuntimeError("budget")
        ):
            with self.assertRaisesRegex(RuntimeError, "budget"):
                q._pre_alloc(None, list(range(4)), 4, 8)
        self.assertEqual(q._required_alloc_tokens(fill_len=12, prefix_len=4), 8)

    def test_preallocation_and_linker_handoff(self):
        # Use the real wrapper lifecycle, with only storage and the radix tree stubbed.
        entry = self._queue_request()
        entry.req.__dict__.update(
            rid="req",
            origin_input_ids=list(range(12)),
            extra_key=None,
            cache_salt=None,
            positional_embed_overrides=None,
            _compute_max_prefix_len=lambda n: n - 1,
        )
        self.cache.evictable_size.return_value = 4
        self.cache.disable = False
        self.cache.page_size = 4
        self.cache.tree_core.is_eagle = False
        allocator = self.cache.token_to_kv_pool_allocator
        allocator.available_size.return_value = 0
        build_transfer = setup_full_component(self.cache)
        wrapper = self.wrapper
        wrapper.cache = self.cache
        future = Future()
        wrapper.cache_linker.lookup.return_value = [1]
        wrapper._sync_restorable_prefix.return_value = 1
        wrapper.cache_linker.prefetch.return_value = future
        wrapper.prefetch.side_effect = partial(linker_patch._prefetch, wrapper)
        wrapper._finish_prefetch.side_effect = partial(
            linker_patch._finish_prefetch, wrapper
        )
        wrapper.take_prefetched_prefix.side_effect = partial(
            linker_patch._take_prefetched_prefix, wrapper
        )
        self.cache.check_prefetch_progress.side_effect = partial(
            linker_patch._check_prefetch_progress, wrapper
        )
        self.prealloc.pop_preallocated()
        build_transfer.assert_called_once_with("load", None, [4])
        entry.hicache_restore_status = self.status.PENDING
        self.transfer._process_hicache_local_restores([entry])
        self.assertEqual(entry.hicache_restore_status, self.status.PENDING)
        future.set_result(True)
        linker_patch._check_prefetch_events(wrapper)
        self.transfer._process_hicache_local_restores([entry])
        self.assertEqual(entry.hicache_restore_status, self.status.READY)
        np.testing.assert_array_equal(
            entry.hicache_restored_kv_indices, [104, 105, 106, 107]
        )
        self.assertFalse(wrapper._ucm_prefetches)

    def test_restore_gates_transfer_and_missing_advertised_prefix_fails(self):
        req = SimpleNamespace(cache_request_handle="attempt")
        decoded = SimpleNamespace(
            req=req,
            prefix_match=SimpleNamespace(prefetch_registered=True),
            hicache_restore_status=self.status.PENDING,
        )
        self.cache.check_prefetch_progress.return_value = False
        self.transfer._process_hicache_local_restores([decoded])
        self.assertEqual(decoded.hicache_restore_status, self.status.PENDING)
        self.wrapper.take_prefetched_prefix.assert_not_called()
        self.cache.check_prefetch_progress.return_value = True
        self.wrapper.take_prefetched_prefix.return_value = None
        self.transfer._process_hicache_local_restores([decoded])
        self.assertEqual(decoded.hicache_restore_status, self.status.FAILED)
        decoded.hicache_restore_status = self.status.PENDING
        self.wrapper.take_prefetched_prefix.return_value = SimpleNamespace(
            node=2, lock="receipt", indices=[5, 6, 7, 8]
        )
        self.transfer._process_hicache_local_restores([decoded])
        self.assertEqual(decoded.hicache_restore_status, self.status.READY)
        self.assertEqual(decoded.hicache_restored_kv_indices, [5, 6, 7, 8])
        self.assertEqual(decoded.hicache_restore_lock_receipt, "receipt")

    def test_non_ucm_uses_original_queue(self):
        del self.scheduler.enable_decode_linker_prefetch
        self.assertEqual(self.prealloc.pop_preallocated(), "native")
        self.wrapper.prefetch.assert_not_called()

    def test_disabled_prefetch_keeps_native_path(self):
        self.scheduler.enable_decode_linker_prefetch = False
        self.assertEqual(self.prealloc.pop_preallocated(), "native")
        self.assertEqual(self.prealloc._hicache_pending_restore_tokens(), 99)
        self.assertEqual(self.prealloc._pre_alloc(None, None, 4, 8), (4, 8))
        self.prealloc._build_decode_prefix_match(None, None)
        self.wrapper.prefetch.assert_not_called()


class FlushCacheGuardTest(unittest.TestCase):
    def setUp(self):
        class Wrapper:
            match = Mock()
            offload_nodes = Mock(_ucm_pd=False)
            reset = Mock()

        class RadixCache:
            insert = Mock()
            release_host_resources = Mock()

        class PreallocQueue:
            _send_kv_metadata = Mock()

        class Scheduler:
            def __init__(self, tree_cache, idle=True):
                self.tree_cache = tree_cache
                self._engine_paused = False
                self._idle = idle
                self.flushed = 0

            def is_fully_idle(self, for_health_check=False, ignore_waiting=False):
                return self._idle

            def flush_cache(self, empty_cache=True):
                if self.is_fully_idle():
                    self.tree_cache.reset()
                    self.flushed += 1
                    return True
                return False

        self.patch_module = load_source(
            "ucm/integration/sglang/patch/v0521/decode_prefetch_patch.py",
            ContextVar=ContextVar,
            wraps=wraps,
        )
        self.patch_module.__package__ = "ucm.integration.sglang.patch.v0521"
        fake_torch = SimpleNamespace(
            tensor=lambda values, **_: np.array(values, dtype=int),
            int=int,
            distributed=SimpleNamespace(ReduceOp=SimpleNamespace(MIN="min")),
        )
        disagg = ModuleType("sglang.srt.disaggregation")
        disagg.decode = SimpleNamespace(DecodePreallocQueue=PreallocQueue)
        disagg.decode_schedule_batch_mixin = SimpleNamespace(
            maybe_cache_unfinished_req=Mock()
        )
        disagg_utils = ModuleType("sglang.srt.disaggregation.utils")
        disagg_utils.DisaggregationMode = SimpleNamespace(DECODE="decode")
        managers = ModuleType("sglang.srt.managers")

        class FlushWrapper:
            def __init__(self, scheduler):
                self._is_fully_idle = scheduler.is_fully_idle
                self._flush_cache = scheduler.flush_cache
                self._pending = None
                self._ipc_channels = Mock()

        managers.scheduler = SimpleNamespace(
            Scheduler=Scheduler, SchedulerFlushWrapper=FlushWrapper
        )
        with patch.dict(
            sys.modules,
            {
                "torch": fake_torch,
                disagg.__name__: disagg,
                disagg_utils.__name__: disagg_utils,
                managers.__name__: managers,
                "sglang.srt.managers.io_struct": SimpleNamespace(
                    FlushCacheReqOutput=SimpleNamespace
                ),
                "sglang.srt.mem_cache.unified_cache.unified_cache_linker": SimpleNamespace(
                    UnifiedCacheLinkerWrapper=Wrapper
                ),
                "sglang.srt.mem_cache.unified_radix_cache": SimpleNamespace(
                    UnifiedRadixCache=RadixCache
                ),
                self.patch_module.__package__
                + ".pd_conn": SimpleNamespace(UcmKVReceiver=object),
            },
        ):
            self.patch_module.apply()
        self.Scheduler = Scheduler
        self.FlushWrapper = managers.scheduler.SchedulerFlushWrapper
        self.prebuilt = disagg.decode_schedule_batch_mixin.maybe_cache_unfinished_req
        self.send_metadata = PreallocQueue._send_kv_metadata

    def _make_cache(
        self,
        *,
        request_status=None,
        decode_rooms=None,
        prefetches=None,
    ):
        manager = SimpleNamespace(
            request_status=dict(request_status or {}),
            decode_rooms=dict(decode_rooms or {}),
        )
        wrapper = SimpleNamespace(
            _ucm_prefetches=dict(prefetches or {}),
        )
        cache = Mock(
            _ucm_pd_manager=manager,
            linker=wrapper,
        )
        return cache

    def test_retraction_does_not_inherit_prompt_writeback_suppression(self):
        req = SimpleNamespace(last_node=1)
        entry = SimpleNamespace(req=req, kv_receiver=object(), is_rebootstrap=False)
        cache = self._make_cache()
        self.send_metadata(None, entry)
        self.prebuilt.__wrapped__.side_effect = (
            lambda *_: self.patch_module._stored_insert.get()
        )
        self.assertEqual(self.prebuilt(req, cache), (cache, 1))
        self.assertIsNone(self.prebuilt(req, cache))

    def test_deferred_flush_waits_for_peer_before_reset(self):
        cache = self._make_cache()
        wrapper = self.FlushWrapper(self.Scheduler(cache))
        req = SimpleNamespace(timeout_s=10)
        cache._all_reduce_attn_groups.side_effect = lambda v, _: v.__setitem__(0, 0)
        self.assertIsNone(wrapper.handle(req))
        cache.reset.assert_not_called()
        cache._all_reduce_attn_groups.assert_called_once()
        cache._all_reduce_attn_groups.side_effect = None
        wrapper.check_pending()
        cache.reset.assert_called_once()
        wrapper._ipc_channels.send_to_tokenizer.send_output.assert_called_once_with(
            SimpleNamespace(success=True), req
        )

    def test_deferred_flush_expires_together_when_peer_times_out(self):
        cache = self._make_cache(decode_rooms={1: "room"})
        wrapper = self.FlushWrapper(self.Scheduler(cache))
        self.assertIsNone(wrapper.handle(SimpleNamespace(timeout_s=10)))
        cache._all_reduce_attn_groups.side_effect = lambda v, _: v.fill(0)
        wrapper.check_pending()
        self.assertIsNone(wrapper._pending)
        cache.reset.assert_not_called()
        send = wrapper._ipc_channels.send_to_tokenizer.send_output
        self.assertFalse(send.call_args.args[0].success)

    def test_flush_rejects_safely_with_live_pd_rooms(self):
        cache = self._make_cache(request_status={1: "failed"}, decode_rooms={1: "room"})
        sched = self.Scheduler(cache)
        self.assertFalse(sched.is_fully_idle())
        self.assertTrue(sched.is_fully_idle(for_health_check=True))
        with self.assertLogs(self.patch_module.logger, level="WARNING"):
            self.assertFalse(sched.flush_cache())
        cache.reset.assert_not_called()
        self.assertEqual(sched.flushed, 0)

    def test_flush_rejects_safely_with_active_prefetch(self):
        cache = self._make_cache(prefetches={"attempt": "state"})
        sched = self.Scheduler(cache)
        self.assertFalse(sched.is_fully_idle())
        with self.assertLogs(self.patch_module.logger, level="WARNING"):
            self.assertFalse(sched.flush_cache())
        cache.reset.assert_not_called()

    def test_flush_rejects_when_peer_rank_is_blocked(self):
        cache = self._make_cache()
        cache._all_reduce_attn_groups.side_effect = lambda values, _: values.fill(0)
        sched = self.Scheduler(cache)
        self.assertTrue(sched.is_fully_idle())
        with self.assertLogs(self.patch_module.logger, level="WARNING"):
            self.assertFalse(sched.flush_cache())
        cache._all_reduce_attn_groups.assert_called_once()
        cache.reset.assert_not_called()

    def test_flush_succeeds_when_all_ranks_clear(self):
        cache = self._make_cache()
        sched = self.Scheduler(cache)
        self.assertTrue(sched.is_fully_idle())
        self.assertTrue(sched.flush_cache())
        cache._all_reduce_attn_groups.assert_called_once()
        cache.reset.assert_called_once()
        self.assertEqual(sched.flushed, 1)

    def test_non_ucm_cache_skips_collective(self):
        cache = self._make_cache()
        cache._ucm_pd_manager = None
        sched = self.Scheduler(cache)
        self.assertTrue(sched.flush_cache())
        cache._all_reduce_attn_groups.assert_not_called()
        cache.reset.assert_called_once()


if __name__ == "__main__":
    unittest.main()
