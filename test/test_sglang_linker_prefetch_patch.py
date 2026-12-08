import sys
import unittest
from concurrent.futures import Future
from contextvars import ContextVar
from functools import wraps
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from common.sglang_utils import adapter_module, load_source


class RadixKey(tuple):
    def __new__(cls, tokens, extra_key, *, is_bigram, cache_salt, limit):
        return super().__new__(cls, tokens[:limit])

    def page_aligned(self, page):
        return self[: len(self) // page * page]


def insert(cache, params, anchor):
    cache.inserted = (params, anchor)
    # The tree may use different indices from the temporary restore buffer.
    cache.device_indices = params.value + 100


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
    MatchPrefixParams=SimpleNamespace,
    InsertParams=SimpleNamespace,
    PoolName=pool,
    PoolTransfer=lambda name, **kwargs: SimpleNamespace(name=name, **kwargs),
    get_storage_hash_str=lambda ids, last, page_size: ids[::page_size],
    _insert_stored=insert,
    UnquiescedTransferError=adapter_module.UnquiescedTransferError,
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
        self.match = SimpleNamespace(device_indices=np.arange(4), last_device_node=1)
        self.cache = Mock(
            disable=False,
            page_size=4,
            tree_core=SimpleNamespace(is_eagle=False),
            device_indices=self.match.device_indices,
        )
        self.cache.token_to_kv_pool_allocator.available_size.return_value = 4
        self.cache.token_to_kv_pool_allocator.alloc.return_value = np.arange(4, 8)
        self.cache.match_prefix.side_effect = lambda _: SimpleNamespace(
            device_indices=self.cache.device_indices, last_device_node=2
        )
        self.future = Future()
        self.wrapper = Mock(
            cache=self.cache, _ucm_prefetches={}, _ucm_prefetch_quarantine=[]
        )
        self.wrapper.cache_linker.lookup.return_value = [1]
        self.wrapper.cache_linker.prefetch.return_value = self.future
        self.wrapper._sync_restorable_prefix.return_value = 1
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
        np.testing.assert_array_equal(restored.indices, [104, 105, 106, 107])
        self.cache.dec_lock_ref.assert_called_once()
        self.assertEqual(linker_patch._prefetch_size(self.wrapper, pool.KV), 0)

    def test_peer_submission_rejection_keeps_slots_until_io_stops(self):
        self.future.set_running_or_notify_cancel()

        def reject_on_peer(values, _):
            if values.ndim == 1 and values[0] == 1:
                # The first reduction agrees on the one free page. The
                # second checks whether every rank submitted the read.
                if self.wrapper.cache_linker.prefetch.called:
                    values[0] = 0

        self.cache._all_reduce_attn_groups.side_effect = reject_on_peer
        self.assertEqual(self.start(), 0)
        linker_patch._check_prefetch_events(self.wrapper)
        self.cache.token_to_kv_pool_allocator.free.assert_not_called()
        self.future.set_result(True)
        linker_patch._check_prefetch_events(self.wrapper)
        self.cache.token_to_kv_pool_allocator.free.assert_called_once()
        self.assertEqual(self.wrapper._ucm_prefetches, {})
        self.assertEqual(self.start(), 0)
        self.wrapper.cache_linker.prefetch.assert_called_once()

    def test_uncertain_writes_quarantine_slots(self):
        self.assertEqual(self.start(), 4)
        self.future.set_exception(adapter_module.UnquiescedTransferError("native"))
        with self.assertLogs(linker_patch.logger, level="ERROR"):
            linker_patch._check_prefetch_events(self.wrapper)
        self.assertIsNone(linker_patch._take_prefetched_prefix(self.wrapper, "attempt"))
        self.cache.token_to_kv_pool_allocator.free.assert_not_called()
        self.assertEqual(linker_patch._prefetch_size(self.wrapper, pool.KV), 4)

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
        self.assertIsNone(wrapper.cache_linker.prefetch([]))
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

        class PreallocQueue(PreallocMixin):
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
            ContextVar=ContextVar,
            wraps=wraps,
        )
        module.__package__ = "ucm.integration.sglang.patch.v0521"
        disagg = ModuleType("sglang.srt.disaggregation")
        disagg.decode = SimpleNamespace(
            DecodePreallocQueue=PreallocQueue,
            SchedulerDisaggregationDecodeMixin=SchedulerMixin,
            _is_fake_transfer=lambda req: False,
        )
        disagg.decode_hicache_mixin = SimpleNamespace(
            DecodeHiCachePreallocMixin=PreallocMixin,
            DecodeHiCacheTransferMixin=TransferMixin,
            DecodePrefixMatch=SimpleNamespace,
            HiCacheRestoreResult=self.status,
        )
        with patch.dict(
            sys.modules,
            {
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

    def test_registered_prefix_owns_slots_and_is_not_charged_twice(self):
        req = SimpleNamespace(cache_request_handle="attempt")
        match = SimpleNamespace(device_indices=[1, 2, 3, 4], last_device_node=1)
        self.wrapper.prefetch.return_value = 4
        self.wrapper._ucm_prefetches["attempt"] = SimpleNamespace(
            done=False, discard=False, prefix=range(4), key=range(8)
        )
        plan = self.prealloc._build_decode_prefix_match(req, match)
        self.assertTrue(plan.prefetch_registered)
        self.assertEqual(plan.l3_storage_hit_length, 4)
        self.assertEqual(self.prealloc._hicache_pending_restore_tokens(), 0)
        self.prealloc._allocatable_token_budgets(hicache_reserved_tokens=4)
        original = self.prealloc._allocatable_token_budgets.__wrapped__
        self.assertEqual(original.call_args.kwargs["hicache_reserved_tokens"], 0)
        self.assertEqual(self.prealloc._required_admission_tokens(req, 8, 4, 0), (4, 8))
        self.assertEqual(
            self.prealloc._pre_alloc(req, match.device_indices, 4, 8), (4, 4)
        )
        self.assertEqual(
            self.prealloc._required_alloc_tokens(fill_len=12, prefix_len=4), 8
        )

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

    def test_disabled_prefetch_keeps_native_path(self):
        self.scheduler.enable_decode_linker_prefetch = False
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
        managers.scheduler = SimpleNamespace(Scheduler=Scheduler)
        with patch.dict(
            sys.modules,
            {
                "torch": fake_torch,
                disagg.__name__: disagg,
                disagg_utils.__name__: disagg_utils,
                managers.__name__: managers,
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

    def _make_cache(
        self,
        *,
        request_status=None,
        decode_rooms=None,
        prefetches=None,
        quarantine=None,
    ):
        manager = SimpleNamespace(
            request_status=dict(request_status or {}),
            decode_rooms=dict(decode_rooms or {}),
        )
        wrapper = SimpleNamespace(
            _ucm_prefetches=dict(prefetches or {}),
            _ucm_prefetch_quarantine=list(quarantine or []),
        )
        cache = Mock(
            _ucm_pd_manager=manager,
            linker=wrapper,
        )
        return cache

    def test_flush_rejects_safely_with_live_pd_rooms(self):
        cache = self._make_cache(request_status={1: "failed"}, decode_rooms={1: "room"})
        sched = self.Scheduler(cache)
        self.assertFalse(sched.is_fully_idle())
        self.assertTrue(sched.is_fully_idle(for_health_check=True))
        with self.assertLogs(self.patch_module.logger, level="WARNING"):
            self.assertFalse(sched.flush_cache())
        cache.reset.assert_not_called()
        self.assertEqual(sched.flushed, 0)

    def test_flush_rejects_safely_with_quarantined_prefetch(self):
        cache = self._make_cache(quarantine=[np.arange(4)])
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
        cache = Mock(_ucm_pd_manager=None, linker=None)
        sched = self.Scheduler(cache)
        self.assertTrue(sched.flush_cache())
        cache._all_reduce_attn_groups.assert_not_called()
        cache.reset.assert_called_once()


if __name__ == "__main__":
    unittest.main()
