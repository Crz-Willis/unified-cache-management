import sys
import unittest
from concurrent.futures import Future
from contextvars import ContextVar
from enum import Enum
from functools import wraps
from types import ModuleType, SimpleNamespace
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
        self.wrapper = Mock(cache=self.cache, _ucm_prefetches={})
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

            def _init_kv_manager(self):
                return self.kv_manager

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

        class FakeDisaggregationMode(Enum):
            DECODE = "decode"
            PREFILL = "prefill"

        self.status = SimpleNamespace(PENDING="pending", READY="ready", FAILED="failed")
        self.disagg_mode = FakeDisaggregationMode
        self.memory_cfg = SimpleNamespace(
            enable_unified_cache_external_linker=True,
            disable_radix_cache=False,
            enable_hierarchical_cache=False,
        )
        self.disagg_cfg = SimpleNamespace(
            disaggregation_mode=self.disagg_mode.DECODE.value,
            disaggregation_decode_enable_radix_cache=True,
            disaggregation_decode_retraction_backup="none",
        )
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
        disagg_utils = ModuleType("sglang.srt.disaggregation.utils")
        disagg_utils.DisaggregationMode = self.disagg_mode
        runtime_context = ModuleType("sglang.srt.runtime_context")
        runtime_context.get_memory = lambda: self.memory_cfg
        runtime_context.get_disagg = lambda: self.disagg_cfg
        with patch.dict(
            sys.modules,
            {
                disagg.__name__: disagg,
                disagg_utils.__name__: disagg_utils,
                runtime_context.__name__: runtime_context,
            },
        ):
            module.apply()
        self.SchedulerMixin = SchedulerMixin
        self.prealloc = PreallocQueue()
        self.transfer = TransferMixin()
        self.wrapper = Mock(_ucm_prefetches={})
        self.cache = Mock(linker=self.wrapper)
        self.scheduler = SimpleNamespace(
            enable_decode_linker_prefetch=True,
            enable_decode_hicache=True,
            enable_hisparse=False,
        )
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

    def test_init_kv_manager_enables_decode_prefetch_for_non_ucm_backend(self):
        mooncake_mgr = SimpleNamespace(name="mooncake")
        self.prealloc.kv_manager = mooncake_mgr
        self.wrapper.cache_linker = SimpleNamespace(decode_prefetch=True)
        self.scheduler.enable_decode_linker_prefetch = False
        self.scheduler.enable_decode_hicache = False
        self.assertIs(self.prealloc._init_kv_manager(), mooncake_mgr)
        self.assertTrue(self.scheduler.enable_decode_linker_prefetch)
        self.assertTrue(self.scheduler.enable_decode_hicache)

        self.wrapper.cache_linker.decode_prefetch = False
        self.assertIs(self.prealloc._init_kv_manager(), mooncake_mgr)
        self.assertFalse(self.scheduler.enable_decode_linker_prefetch)
        self.assertFalse(self.scheduler.enable_decode_hicache)

    def test_init_kv_manager_rejects_incompatible_decode_cache_for_non_ucm_backend(
        self,
    ):
        self.prealloc.kv_manager = SimpleNamespace(name="mooncake")
        self.wrapper.cache_linker = SimpleNamespace(decode_prefetch=True)
        self.memory_cfg.enable_hierarchical_cache = True
        with self.assertRaisesRegex(ValueError, "device radix cache"):
            self.prealloc._init_kv_manager()
        self.memory_cfg.enable_hierarchical_cache = False
        self.disagg_cfg.disaggregation_decode_enable_radix_cache = False
        with self.assertRaisesRegex(ValueError, "device radix cache"):
            self.prealloc._init_kv_manager()

    def test_process_decode_queue_handles_orphans_and_events_for_non_ucm_backend(self):
        live_req = SimpleNamespace(cache_request_handle="live")
        self.prealloc.kv_manager = SimpleNamespace(name="mooncake")
        self.prealloc.queue = [SimpleNamespace(req=live_req)]
        self.prealloc.transfer_queue = SimpleNamespace(queue=[])
        self.wrapper._ucm_prefetches = {"live": object(), "orphan": object()}
        self.scheduler.disagg_decode_prealloc_queue = self.prealloc

        self.SchedulerMixin.process_decode_queue(self.scheduler)
        self.wrapper.cancel_prefetch.assert_called_once_with("orphan")

        self.scheduler.enable_decode_linker_prefetch = False
        self.cache.check_hicache_events.reset_mock()
        self.SchedulerMixin.process_decode_queue(self.scheduler)
        self.cache.check_hicache_events.assert_called_once()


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

        class FakeDisaggregationMode(Enum):
            DECODE = "decode"
            PREFILL = "prefill"

        disagg_utils = ModuleType("sglang.srt.disaggregation.utils")
        disagg_utils.DisaggregationMode = FakeDisaggregationMode
        self.disagg_cfg = SimpleNamespace(
            disaggregation_mode=FakeDisaggregationMode.DECODE.value
        )
        runtime_context = ModuleType("sglang.srt.runtime_context")
        runtime_context.get_disagg = lambda: self.disagg_cfg
        managers = ModuleType("sglang.srt.managers")
        managers.scheduler = SimpleNamespace(Scheduler=Scheduler)

        class FakeUcmKVReceiver:
            pass

        with patch.dict(
            sys.modules,
            {
                "torch": fake_torch,
                disagg.__name__: disagg,
                disagg_utils.__name__: disagg_utils,
                runtime_context.__name__: runtime_context,
                managers.__name__: managers,
                "sglang.srt.mem_cache.unified_cache.unified_cache_linker": SimpleNamespace(
                    UnifiedCacheLinkerWrapper=Wrapper
                ),
                "sglang.srt.mem_cache.unified_radix_cache": SimpleNamespace(
                    UnifiedRadixCache=RadixCache
                ),
                self.patch_module.__package__
                + ".pd_conn": SimpleNamespace(UcmKVReceiver=FakeUcmKVReceiver),
            },
        ):
            self.patch_module.apply()
        self.Wrapper = Wrapper
        self.PreallocQueue = PreallocQueue
        self.Scheduler = Scheduler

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
        cache = Mock(_ucm_pd_manager=None, linker=None)
        sched = self.Scheduler(cache)
        self.assertTrue(sched.flush_cache())
        cache._all_reduce_attn_groups.assert_not_called()
        cache.reset.assert_called_once()

    def test_flush_rejects_active_prefetch_without_ucm_pd_manager(self):
        wrapper = SimpleNamespace(_ucm_prefetches={"attempt": "state"})
        cache = Mock(_ucm_pd_manager=None, linker=wrapper)
        sched = self.Scheduler(cache)
        self.assertFalse(sched.is_fully_idle())
        with self.assertLogs(self.patch_module.logger, level="WARNING"):
            self.assertFalse(sched.flush_cache())
        cache.reset.assert_not_called()

    def test_linker_match_skips_in_decode_mode_without_ucm_pd_manager(self):
        wrapper = SimpleNamespace(cache=SimpleNamespace(_ucm_pd_manager=None))
        result = object()
        original_match = self.Wrapper.match.__wrapped__
        original_match.reset_mock()

        self.disagg_cfg.disaggregation_mode = "decode"
        self.assertIs(self.Wrapper.match(wrapper, "k", "r", result), result)
        original_match.assert_not_called()

        self.disagg_cfg.disaggregation_mode = "prefill"
        self.Wrapper.match(wrapper, "k", "r", result)
        original_match.assert_called_once_with(wrapper, "k", "r", result)

    def test_send_kv_metadata_marks_prompt_stored_for_non_ucm_receiver(self):
        queue = self.PreallocQueue()
        queue.tree_cache = SimpleNamespace(linker=SimpleNamespace(_ucm_prefetches={}))
        req = SimpleNamespace()
        decode_req = SimpleNamespace(
            kv_receiver=SimpleNamespace(name="mooncake"),
            is_rebootstrap=False,
            req=req,
        )
        queue._send_kv_metadata(decode_req)
        self.assertTrue(getattr(req, "_ucm_pd_stores_prompt", False))

        rebootstrap_req = SimpleNamespace()
        queue._send_kv_metadata(
            SimpleNamespace(
                kv_receiver=SimpleNamespace(name="mooncake"),
                is_rebootstrap=True,
                req=rebootstrap_req,
            )
        )
        self.assertFalse(getattr(rebootstrap_req, "_ucm_pd_stores_prompt", False))

        no_linker_queue = self.PreallocQueue()
        no_linker_queue.tree_cache = SimpleNamespace(linker=None)
        plain_req = SimpleNamespace()
        no_linker_queue._send_kv_metadata(
            SimpleNamespace(
                kv_receiver=SimpleNamespace(name="mooncake"),
                is_rebootstrap=False,
                req=plain_req,
            )
        )
        self.assertFalse(getattr(plain_req, "_ucm_pd_stores_prompt", False))


if __name__ == "__main__":
    unittest.main()
