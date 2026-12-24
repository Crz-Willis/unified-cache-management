import sys
import unittest
from concurrent.futures import Future
from contextvars import ContextVar
from dataclasses import dataclass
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


@dataclass(frozen=True)
class FakeHandle:
    rid: str
    attempt: int = 0


@dataclass
class FakeDecodePrefixMatch:
    prefix_indices: list
    l2_host_hit_length: int
    l3_storage_hit_length: int
    last_device_node: object
    last_host_node: object = None
    prefetch_registered: bool = False

    @property
    def l1_prefix_len(self) -> int:
        return len(self.prefix_indices)

    @property
    def decode_prefix_len(self) -> int:
        return self.l1_prefix_len + self.l2_host_hit_length + self.l3_storage_hit_length

    @property
    def needs_local_restore(self) -> bool:
        return self.decode_prefix_len > self.l1_prefix_len

    @property
    def restore_token_count(self) -> int:
        return self.decode_prefix_len - self.l1_prefix_len


pool = SimpleNamespace(KV="kv", SWA="swa", C4="c4_state")
PKG = "ucm.integration.sglang.patch.v0521"


def _ns(**kwargs):
    return SimpleNamespace(**kwargs)


def _fake_torch(all_reduce=None):
    dist = _ns(ReduceOp=_ns(MIN="min"))
    if all_reduce is not None:
        dist.all_reduce = all_reduce
    return _ns(
        tensor=lambda values, **_: np.array(values, dtype=int),
        int=int,
        cat=np.concatenate,
        distributed=dist,
    )


def _disagg_module(**attrs):
    mod = ModuleType("sglang.srt.disaggregation")
    for k, v in attrs.items():
        setattr(mod, k, v)
    return mod


def _ucm_pkg_modules(**submodules):
    pkg = ModuleType(PKG)
    mods = {PKG: pkg}
    for name, value in submodules.items():
        setattr(pkg, name, value)
        mods[f"{PKG}.{name}"] = value
    return mods


linker_patch = load_source(
    "ucm/integration/sglang/patch/v0521/linker_prefetch_patch.py",
    torch=_fake_torch(),
    wraps=wraps,
    RadixKey=RadixKey,
    MatchPrefixParams=SimpleNamespace,
    InsertParams=SimpleNamespace,
    PoolName=pool,
    PoolTransfer=lambda name, **kwargs: _ns(name=name, **kwargs),
    get_storage_hash_str=lambda ids, last, page_size: ids[::page_size],
)


class WrapperPrefetchTest(unittest.TestCase):
    def setUp(self):
        self.handle = FakeHandle("req")
        self.request = _ns(
            rid="req",
            cache_request_handle=self.handle,
            positional_embed_overrides=None,
            origin_input_ids=list(range(12)),
            extra_key=None,
            cache_salt=None,
            _compute_max_prefix_len=lambda n: n - 1,
        )
        self.match = _ns(device_indices=np.arange(4), last_device_node=1)
        self.tree_core = _ns(is_eagle=False, mark_external_cache_stored_path=Mock())
        self.cache = Mock(
            disable=False,
            page_size=4,
            tree_core=self.tree_core,
            device_indices=self.match.device_indices,
        )
        self.cache.token_to_kv_pool_allocator.available_size.return_value = 4
        self.cache.token_to_kv_pool_allocator.alloc.return_value = np.arange(4, 8)
        self.cache.insert.side_effect = self._fake_insert
        self.cache.match_prefix.side_effect = lambda _: _ns(
            device_indices=self.cache.device_indices, last_device_node=2
        )
        self.wrapper = Mock(cache=self.cache, _ucm_prefetches={})
        self.wrapper.cache_linker.lookup.return_value = [1]
        self.wrapper._sync_restorable_prefix.return_value = 1
        self.wrapper._finish_prefetch.side_effect = (
            lambda *a, **kw: linker_patch._finish_prefetch(self.wrapper, *a, **kw)
        )
        self._reset_attempt()

    def _fake_insert(self, params):
        self.cache.inserted = params
        self.cache.device_indices = params.value + 100
        return _ns(last_device_node=2)

    def _reset_attempt(self):
        self.wrapper._ucm_prefetches.clear()
        self.request._ucm_prefetch_attempt = None
        self.future = Future()
        self.wrapper.cache_linker.prefetch.return_value = self.future
        self.cache.token_to_kv_pool_allocator.free.reset_mock()
        self.cache.token_to_kv_pool_allocator.free.side_effect = None
        self.cache.dec_lock_ref.reset_mock()

    def start(self, match=None):
        return linker_patch._prefetch(
            self.wrapper, self.request, match=match or self.match
        )

    def test_waits_for_peer_then_hands_off_canonical_indices(self):
        self.request.origin_input_ids = list(range(16))
        self.wrapper.cache_linker.lookup.return_value = [1, 2]
        self.assertEqual(self.start(), 4)
        self.wrapper._sync_restorable_prefix.assert_called_once_with(
            [1], num_pages=2, device_hit_pages=0
        )
        self.cache._all_reduce_attn_groups.assert_called_once()
        self.assertEqual(linker_patch._prefetch_size(self.wrapper, pool.KV), 4)
        self.future.set_result(True)
        self.cache._all_reduce_attn_groups.side_effect = lambda v, _: v.fill(0)
        linker_patch._check_prefetch_events(self.wrapper)
        self.assertFalse(
            linker_patch._check_prefetch_progress(self.wrapper, self.handle)
        )
        self.cache._all_reduce_attn_groups.side_effect = None
        linker_patch._check_prefetch_events(self.wrapper)
        self.assertTrue(self.cache.inserted.chunked)
        restored = linker_patch._take_prefetched_prefix(self.wrapper, self.handle)
        self.assertEqual(restored.node, 2)
        np.testing.assert_array_equal(restored.indices, [104, 105, 106, 107])
        self.tree_core.mark_external_cache_stored_path.assert_called_once_with(2, 1)
        self.cache.dec_lock_ref.assert_called_once()
        self.assertEqual(linker_patch._prefetch_size(self.wrapper, pool.KV), 0)

    def test_peer_submission_rejection_keeps_slots_until_io_stops(self):
        self.future.set_running_or_notify_cancel()

        def reject_on_peer(values, _):
            if values.ndim == 1:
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

    def test_finish_prefetch_slot_ownership_and_error_paths(self):
        free = self.cache.token_to_kv_pool_allocator.free
        # Normal failure frees once.
        self.assertEqual(self.start(), 4)
        self.future.set_result(False)
        linker_patch._check_prefetch_events(self.wrapper)
        self.assertIsNone(
            linker_patch._take_prefetched_prefix(self.wrapper, self.handle)
        )
        free.assert_called_once()

        # publish=False with free() raising must NOT retry free().
        self._reset_attempt()
        free.side_effect = RuntimeError("free")
        self.assertEqual(self.start(), 4)
        self.future.set_result(False)
        with self.assertRaisesRegex(RuntimeError, "free"):
            linker_patch._check_prefetch_events(self.wrapper)
        free.assert_called_once()
        self.cache.dec_lock_ref.assert_called_once()
        self.assertTrue(
            linker_patch._check_prefetch_progress(self.wrapper, self.handle)
        )

        # InsertParams construction error frees slots once before insert() is called.
        self._reset_attempt()
        self.assertEqual(self.start(), 4)
        self.future.set_result(True)
        with (
            patch.object(linker_patch, "InsertParams", side_effect=ValueError("bad")),
            self.assertRaisesRegex(ValueError, "bad"),
        ):
            linker_patch._check_prefetch_events(self.wrapper)
        free.assert_called_once()
        self.assertEqual(linker_patch._prefetch_size(self.wrapper, pool.KV), 0)

        # insert() raising propagates without double-free; finally still settles state.
        self._reset_attempt()
        self.cache.insert.side_effect = RuntimeError("insert boom")
        self.assertEqual(self.start(), 4)
        self.future.set_result(True)
        with self.assertRaisesRegex(RuntimeError, "insert boom"):
            linker_patch._check_prefetch_events(self.wrapper)
        free.assert_not_called()
        self.cache.dec_lock_ref.assert_called_once()
        self.assertTrue(
            linker_patch._check_prefetch_progress(self.wrapper, self.handle)
        )

        # Rematch mismatch after insert marks done without freeing adopted slots.
        self._reset_attempt()
        self.cache.insert.side_effect = self._fake_insert
        self.cache.match_prefix.side_effect = lambda _: _ns(
            device_indices=np.arange(4), last_device_node=1
        )
        self.assertEqual(self.start(), 4)
        self.future.set_result(True)
        with self.assertLogs(linker_patch.logger, level="ERROR"):
            linker_patch._check_prefetch_events(self.wrapper)
        self.assertIsNone(
            linker_patch._take_prefetched_prefix(self.wrapper, self.handle)
        )
        free.assert_not_called()

    def test_rematch_cancel_and_wrapper_lifecycle_hooks(self):
        self.assertEqual(self.start(), 4)
        self.assertEqual(self.start(), 4)
        self.assertEqual(
            self.start(match=_ns(device_indices=np.arange(4), last_device_node=99)), 0
        )
        self.assertTrue(self.wrapper._ucm_prefetches[self.handle].discard)

        self._reset_attempt()
        self.assertEqual(self.start(), 4)
        self.future.set_result(True)
        linker_patch._check_prefetch_events(self.wrapper)
        self.cache.dec_lock_ref.reset_mock()
        linker_patch._cancel_prefetch(self.wrapper, self.handle)
        self.assertEqual(self.wrapper._ucm_prefetches, {})
        self.cache.dec_lock_ref.assert_called_once()

        class Wrapper:
            def __init__(self, cache, cache_linker):
                self.cache, self.cache_linker = cache, cache_linker

            reset = close = release_request = lambda self, *_: None

        Cache = type(
            "Cache",
            (),
            {
                "check_hicache_events": Mock(),
                "protected_size": Mock(return_value=10),
                "full_protected_size": Mock(return_value=10),
            },
        )
        with patch.dict(
            sys.modules,
            {
                "sglang.srt.mem_cache.unified_cache.unified_cache_linker": _ns(
                    UnifiedCacheLinkerWrapper=Wrapper
                ),
                "sglang.srt.mem_cache.unified_radix_cache": _ns(
                    UnifiedRadixCache=Cache
                ),
            },
        ):
            linker_patch.apply()
            linker_patch.apply()
        wrapper = Wrapper(self.cache, _ns())
        self._reset_attempt()
        self.assertEqual(self.start(), 4)
        wrapper._ucm_prefetches.update(self.wrapper._ucm_prefetches)
        wrapper.release_request("req")
        self.assertTrue(wrapper._ucm_prefetches[self.handle].discard)
        self.cache._all_reduce_attn_groups.reset_mock()
        wrapper.reset()
        wrapper.close()
        self.cache._all_reduce_attn_groups.assert_not_called()
        self.cache.token_to_kv_pool_allocator.free.assert_called_once()
        self.assertEqual(wrapper.prefetch_size(pool.KV), 0)


class EntryGateTest(unittest.TestCase):
    def _applied(self, *, prefill_api, native_prefetch, v0521_restore):
        init_mod = load_source(
            "ucm/integration/sglang/patch/v0521/__init__.py",
            init_logger=lambda name: linker_patch.logging.getLogger(name),
            patch_package_for=lambda v: "v0521",
            server_args_patch=_ns(apply=Mock()),
            registry_patch=_ns(apply=Mock()),
        )
        init_mod.__package__ = PKG
        names = (
            "linker_prefetch_patch",
            "decode_linker_prefetch_patch",
            "pd_backend_patch",
            "decode_prefetch_patch",
        )
        called = {name: Mock() for name in names}
        disagg = _disagg_module(
            decode=_ns(
                DecodeRequest=(
                    _ns(hicache_restore_lock_receipt=None) if v0521_restore else _ns()
                )
            ),
            prefill=_ns(
                SchedulerDisaggregationPrefillMixin=(
                    _ns(cache_unfinished_disagg_prefill=Mock())
                    if prefill_api
                    else _ns()
                )
            ),
        )
        wrapper_cls = _ns(prefetch=Mock()) if native_prefetch else _ns()
        mods = {
            disagg.__name__: disagg,
            **_ucm_pkg_modules(**{k: _ns(apply=v) for k, v in called.items()}),
        }
        with patch.dict(sys.modules, mods):
            init_mod._apply_ucm_pd_patches(
                _ns(UnifiedCacheLinkerWrapper=wrapper_cls), "0.5.21"
            )
        return {k for k, v in called.items() if v.called}

    def test_unified_entry_selects_full_backport_native_or_skip(self):
        pd_only = {"pd_backend_patch", "decode_prefetch_patch"}
        full = pd_only | {"linker_prefetch_patch", "decode_linker_prefetch_patch"}
        self.assertEqual(
            self._applied(prefill_api=True, native_prefetch=False, v0521_restore=True),
            full,
        )
        # Native wrapper.prefetch (#45600) skips both 0.5.21 backports together.
        self.assertEqual(
            self._applied(prefill_api=True, native_prefetch=True, v0521_restore=True),
            pd_only,
        )
        # v0.5.22 without cache_unfinished_disagg_prefill skips the whole 0.5.21 PD suite.
        self.assertEqual(
            self._applied(
                prefill_api=False, native_prefetch=False, v0521_restore=False
            ),
            set(),
        )


class DecodeIntegrationTest(unittest.TestCase):
    def setUp(self):
        PreallocMixin = type(
            "PM", (), {"_build_decode_prefix_match": Mock(_ucm_prefetch_backport=False)}
        )
        TransferMixin = type("TM", (), {"_process_hicache_local_restores": Mock()})
        SchedulerMixin = type("SM", (), {"process_decode_queue": Mock()})

        class PreallocQueue(PreallocMixin):
            _pre_alloc_fill_len = lambda self, req: 12
            _required_alloc_tokens = lambda self, *, fill_len, prefix_len: (
                fill_len - prefix_len
            )
            _required_admission_tokens = lambda self, req, alloc, pre, ret: (alloc, pre)

            def _pre_alloc(
                self, req, prefix_indices=None, prefix_len=None, total_prefix_len=None
            ):
                return prefix_len, self._required_alloc_tokens(
                    fill_len=12, prefix_len=prefix_len or 0
                )

        self.status = _ns(PENDING="pending", READY="ready", FAILED="failed")
        module = load_source(
            "ucm/integration/sglang/patch/v0521/decode_linker_prefetch_patch.py",
            ContextVar=ContextVar,
            wraps=wraps,
        )
        disagg = _disagg_module(
            decode=_ns(
                DecodePreallocQueue=PreallocQueue,
                SchedulerDisaggregationDecodeMixin=SchedulerMixin,
                _is_fake_transfer=lambda req: False,
            ),
            decode_hicache_mixin=_ns(
                DecodeHiCachePreallocMixin=PreallocMixin,
                DecodeHiCacheTransferMixin=TransferMixin,
                DecodePrefixMatch=FakeDecodePrefixMatch,
                HiCacheRestoreResult=self.status,
            ),
        )
        with patch.dict(sys.modules, {disagg.__name__: disagg}):
            module.apply()
        self.SchedulerMixin, self.prealloc, self.transfer = (
            SchedulerMixin,
            PreallocQueue(),
            TransferMixin(),
        )
        self.wrapper = Mock(_ucm_prefetches={})
        self.scheduler = _ns(enable_decode_linker_prefetch=True)
        for q in (self.prealloc, self.transfer):
            q.tree_cache, q.scheduler = Mock(linker=self.wrapper), self.scheduler

    def test_prefix_match_budget_exemption_and_retract_pre_alloc(self):
        req = _ns(cache_request_handle="attempt")
        match = _ns(device_indices=[1, 2, 3, 4], last_device_node=1)
        self.wrapper.prefetch.return_value = 4
        self.wrapper._ucm_prefetches["attempt"] = _ns(
            done=False, discard=False, prefix=range(4), key=range(8)
        )
        plan = self.prealloc._build_decode_prefix_match(req, match)
        self.wrapper.prefetch.assert_called_once_with(req, match=match)
        self.assertTrue(plan.prefetch_registered and plan.needs_local_restore)
        self.assertEqual((plan.decode_prefix_len, plan.restore_token_count), (8, 0))
        self.assertEqual(self.prealloc._required_admission_tokens(req, 8, 4, 0), (4, 8))
        self.assertEqual(
            self.prealloc._pre_alloc(req, match.device_indices, 4, 8), (4, 4)
        )
        # Retraction resume calls _pre_alloc(req) with total_prefix_len=None.
        self.assertEqual(self.prealloc._pre_alloc(req), (None, 12))
        self.assertEqual(
            self.prealloc._required_alloc_tokens(fill_len=12, prefix_len=4), 8
        )
        self.scheduler.enable_decode_linker_prefetch = False
        self.assertEqual(self.prealloc._pre_alloc(None, None, 4, 8), (4, 8))
        self.prealloc._build_decode_prefix_match("req", "match")
        self.wrapper.prefetch.assert_called_once()

    def test_restore_states_and_orphaned_prefetch_cleanup(self):
        decoded = _ns(
            req=_ns(cache_request_handle="attempt"),
            prefix_match=_ns(prefetch_registered=True),
            hicache_restore_status=self.status.PENDING,
        )
        self.wrapper.check_prefetch_progress.return_value = False
        self.transfer._process_hicache_local_restores([decoded])
        self.assertEqual(decoded.hicache_restore_status, self.status.PENDING)
        self.wrapper.check_prefetch_progress.return_value = True
        self.wrapper.take_prefetched_prefix.return_value = None
        self.transfer._process_hicache_local_restores([decoded])
        self.assertEqual(decoded.hicache_restore_status, self.status.FAILED)
        decoded.hicache_restore_status = self.status.PENDING
        self.wrapper.take_prefetched_prefix.return_value = _ns(
            node=2, lock="receipt", indices=[5, 6, 7, 8]
        )
        self.transfer._process_hicache_local_restores([decoded])
        self.assertEqual(decoded.hicache_restore_status, self.status.READY)
        self.assertEqual(decoded.hicache_restored_kv_indices, [5, 6, 7, 8])

        self.wrapper._ucm_prefetches = {"live_p": "s1", "live_t": "s2", "dead": "s3"}
        self.prealloc.queue = [_ns(req=_ns(cache_request_handle="live_p"))]
        self.prealloc.transfer_queue = _ns(
            queue=[_ns(req=_ns(cache_request_handle="live_t"))]
        )
        self.scheduler.disagg_decode_prealloc_queue = self.prealloc
        self.SchedulerMixin.process_decode_queue(self.scheduler)
        self.wrapper.cancel_prefetch.assert_called_once_with("dead")


class FlushCacheGuardTest(unittest.TestCase):
    def setUp(self):
        self.offload_calls = []
        Wrapper = type(
            "W",
            (),
            {
                "match": Mock(),
                "reset": Mock(),
                "offload_nodes": lambda ws, ids: self.offload_calls.append(ids),
            },
        )
        Wrapper.offload_nodes._ucm_pd = False

        @dataclass
        class FakeFlushOutput:
            success: bool
            message: str = ""

        class FakeFlushWrapper:
            def __init__(self, *, flush_cache, is_fully_idle, ipc_channels):
                self._flush_cache, self._is_fully_idle = flush_cache, is_fully_idle
                self._ipc_channels, self._pending = ipc_channels, None

            def handle(self, recv_req):
                if float(recv_req.timeout_s or 0.0) <= 0.0 or self._is_fully_idle():
                    return FakeFlushOutput(success=self._flush_cache())
                self._pending = (recv_req, 0.0)
                return None

            def check_pending(self):
                if self._pending and self._is_fully_idle():
                    req, _ = self._pending
                    self._pending = None
                    self._ipc_channels.send_to_tokenizer.send_output(
                        FakeFlushOutput(success=self._flush_cache()), req
                    )

        class Scheduler:
            def __init__(self, tree_cache, idle=True):
                self.tree_cache, self._idle, self.flushed = tree_cache, idle, 0
                self._engine_paused = False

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
        self.patch_module.__package__ = PKG
        self.pp_all_reduce, self.prebuilt_inner = Mock(), Mock()
        self.UcmManager, self.UcmReceiver = type("Mgr", (), {}), type("Rcv", (), {})
        PreallocQueue = type("PQ", (), {"_send_kv_metadata": Mock()})
        SchedulerMixin = type("SM", (), {"process_decode_queue": Mock()})
        disagg = _disagg_module(
            decode=_ns(
                DecodePreallocQueue=PreallocQueue,
                SchedulerDisaggregationDecodeMixin=SchedulerMixin,
            ),
            decode_schedule_batch_mixin=_ns(
                maybe_cache_unfinished_req=self.prebuilt_inner
            ),
        )
        mods = {
            "torch": _fake_torch(self.pp_all_reduce),
            disagg.__name__: disagg,
            "sglang.srt.disaggregation.utils": _ns(
                DisaggregationMode=_ns(DECODE="decode")
            ),
            "sglang.srt.managers": _ns(scheduler=_ns(Scheduler=Scheduler)),
            "sglang.srt.managers.io_struct": _ns(FlushCacheReqOutput=FakeFlushOutput),
            "sglang.srt.managers.scheduler_components.flush_wrapper": _ns(
                SchedulerFlushWrapper=FakeFlushWrapper
            ),
            "sglang.srt.mem_cache.unified_cache.unified_cache_linker": _ns(
                UnifiedCacheLinkerWrapper=Wrapper
            ),
            "sglang.srt.mem_cache.unified_radix_cache": _ns(
                UnifiedRadixCache=type("RC", (), {"release_host_resources": Mock()})
            ),
            **_ucm_pkg_modules(
                pd_conn=_ns(
                    UcmKVManager=self.UcmManager, UcmKVReceiver=self.UcmReceiver
                )
            ),
        }
        with patch.dict(sys.modules, mods):
            self.patch_module.apply()
        self.Wrapper, self.PreallocQueue = Wrapper, PreallocQueue
        self.SchedulerMixin, self.FakeFlushWrapper = SchedulerMixin, FakeFlushWrapper
        self.disagg, self.Scheduler = disagg, Scheduler

    def _make_cache(self, *, request_status=None, decode_rooms=None, prefetches=None):
        return Mock(
            _ucm_pd_manager=_ns(
                request_status=dict(request_status or {}),
                decode_rooms=dict(decode_rooms or {}),
            ),
            linker=_ns(_ucm_prefetches=dict(prefetches or {})),
            pp_size=2,
            pp_group="pp_grp",
        )

    def test_flush_guards_and_pp_non_blocking_scope(self):
        for kwargs in (
            dict(request_status={1: "failed"}, decode_rooms={1: "room"}),
            dict(prefetches={"attempt": "state"}),
        ):
            with self.subTest(**kwargs):
                cache = self._make_cache(**kwargs)
                sched = self.Scheduler(cache)
                self.assertTrue(sched.is_fully_idle())
                with self.assertLogs(self.patch_module.logger, level="WARNING"):
                    self.assertFalse(sched.flush_cache())
                cache.reset.assert_not_called()

        cache = self._make_cache()
        cache._all_reduce_attn_groups.side_effect = lambda v, _: v.__setitem__(0, 0)
        with self.assertLogs(self.patch_module.logger, level="WARNING"):
            self.assertFalse(self.Scheduler(cache).flush_cache())
        cache._all_reduce_attn_groups.assert_called_once()
        self.pp_all_reduce.assert_not_called()

        plain = Mock(_ucm_pd_manager=None, linker=None)
        self.assertTrue(self.Scheduler(plain).flush_cache())
        plain._all_reduce_attn_groups.assert_not_called()

    def test_deferred_flush_wrapper_coordinates_pending_recovery_and_timeout(self):
        cache = self._make_cache()
        sched, ipc = self.Scheduler(cache), Mock()
        fw = self.FakeFlushWrapper(
            flush_cache=sched.flush_cache,
            is_fully_idle=sched.is_fully_idle,
            ipc_channels=ipc,
        )
        cache._all_reduce_attn_groups.side_effect = lambda v, _: v.__setitem__(0, 0)
        req = _ns(timeout_s=5.0)
        self.assertIsNone(fw.handle(req))
        self.assertIsNotNone(fw._pending)

        cache._all_reduce_attn_groups.reset_mock()
        cache._all_reduce_attn_groups.side_effect = None
        fw.check_pending()
        self.assertIsNone(fw._pending)
        cache._all_reduce_attn_groups.assert_called_once()
        cache.reset.assert_called_once()
        self.assertTrue(ipc.send_to_tokenizer.send_output.call_args.args[0].success)

        cache._all_reduce_attn_groups.side_effect = lambda v, _: v.fill(0)
        self.assertIsNone(fw.handle(req))
        with self.assertLogs(self.patch_module.logger, level="WARNING"):
            fw.check_pending()
        self.assertIsNone(fw._pending)
        self.assertFalse(ipc.send_to_tokenizer.send_output.call_args.args[0].success)

    def test_prebuilt_prompt_offload_skip_and_pc_event_drain(self):
        cache, wrapper = Mock(), self.Wrapper()
        wrapper.cache = cache
        req = _ns(last_node="root", kv=_ns(cache_protected_len=0))
        self.PreallocQueue()._send_kv_metadata(
            _ns(req=req, kv_receiver=self.UcmReceiver(), is_rebootstrap=False)
        )

        def simulate_insert(target_req, target_cache, **kwargs):
            wrapper.offload_nodes(["prompt_node"])
            target_req.last_node = "prompt_node"
            target_req.kv.cache_protected_len = 4

        self.prebuilt_inner.side_effect = simulate_insert
        self.disagg.decode_schedule_batch_mixin.maybe_cache_unfinished_req(req, cache)
        self.assertEqual(self.offload_calls, [])
        self.assertFalse(req._ucm_pd_stores_prompt)
        cache.tree_core.mark_external_cache_stored_path.assert_called_once_with(
            "prompt_node", "root"
        )
        self.disagg.decode_schedule_batch_mixin.maybe_cache_unfinished_req(req, cache)
        self.assertEqual(self.offload_calls, [["prompt_node"]])

        queue = _ns(kv_manager=self.UcmManager(), tree_cache=cache)
        sched = _ns(disagg_decode_prealloc_queue=queue, enable_decode_hicache=False)
        self.SchedulerMixin.process_decode_queue(sched)
        cache.check_hicache_events.assert_called_once()
        cache.check_hicache_events.reset_mock()
        sched.enable_decode_hicache = True
        self.SchedulerMixin.process_decode_queue(sched)
        cache.check_hicache_events.assert_not_called()


class PdBackendPrefetchGuardTest(unittest.TestCase):
    def _apply_pd_backend(self, *, backport_active=True):
        class TransferBackend:
            @classmethod
            def _missing_(cls, value):
                raise ValueError(value)

        DecodeQueue = type("DQ", (), {"_init_kv_manager": lambda self: self.manager})
        PrefillQueue = type(
            "PQ",
            (),
            {"create_sender": Mock(), "_init_kv_manager": lambda self: self.manager},
        )
        PrefillMixin = type(
            "PM",
            (),
            {
                "cache_unfinished_disagg_prefill": Mock(),
                "release_aborted_prefill_waiting_req": Mock(),
                "_retire_aborted_prefill_result": Mock(),
            },
        )
        disagg_utils = _ns(
            TransferBackend=TransferBackend,
            KVClassType=_ns(
                KVARGS=0, MANAGER=1, SENDER=2, RECEIVER=3, BOOTSTRAP_SERVER=4
            ),
            get_kv_class=Mock(_ucm_pd=False),
            DisaggregationMode=_ns(DECODE=_ns(value="decode")),
        )
        disagg = _disagg_module(
            utils=disagg_utils,
            prefill=_ns(
                PrefillBootstrapQueue=PrefillQueue,
                SchedulerDisaggregationPrefillMixin=PrefillMixin,
                poll_and_all_reduce_attn_cp_tp_group=Mock(),
            ),
            decode=_ns(DecodePreallocQueue=DecodeQueue),
            decode_hicache_mixin=_ns(
                DecodeHiCachePreallocMixin=type(
                    "HM",
                    (),
                    {
                        "_build_decode_prefix_match": Mock(
                            _ucm_prefetch_backport=backport_active
                        )
                    },
                )
            ),
        )
        pd_patch = load_source(
            "ucm/integration/sglang/patch/v0521/pd_backend_patch.py",
            ContextVar=ContextVar,
            wraps=wraps,
        )
        pd_patch.__package__ = PKG
        cfg = _ns(
            enable_unified_cache_external_linker=True,
            disable_radix_cache=False,
            enable_hierarchical_cache=False,
            disaggregation_mode="decode",
            disaggregation_decode_enable_radix_cache=True,
            disaggregation_decode_retraction_backup="none",
        )
        mods = {
            "torch": _ns(),
            "sglang.srt.arg_groups": _ns(
                choices=_ns(add_disagg_transfer_backend_choices=Mock())
            ),
            disagg.__name__: disagg,
            "sglang.srt.disaggregation.base": _ns(KVPoll=_ns(Failed=0)),
            "sglang.srt.disaggregation.utils": disagg_utils,
            "sglang.srt.managers": _ns(disagg_service=_ns()),
            "sglang.srt.mem_cache.hicache_storage": _ns(PoolName=pool),
            "sglang.srt.runtime_context": _ns(
                get_disagg=lambda: cfg, get_memory=lambda: cfg
            ),
            **_ucm_pkg_modules(
                tail_offload_patch=_ns(apply=Mock()),
                pd_conn=_ns(
                    UcmKVArgs=Mock,
                    UcmKVBootstrapServer=Mock,
                    UcmKVManager=Mock,
                    UcmKVReceiver=type("Rcv", (), {}),
                    UcmKVSender=Mock,
                ),
            ),
        }
        with patch.dict(sys.modules, mods):
            pd_patch.apply()
        return DecodeQueue, TransferBackend._missing_("ucm")

    def _make_queue(
        self,
        queue_cls,
        backend,
        *,
        decode_prefetch=False,
        pp_size=1,
        sources=None,
        swa_tail=False,
        native_prefetch=None,
    ):
        q = queue_cls()
        q.transfer_backend, q._uses_swa_tail_prealloc = backend, (lambda: swa_tail)
        q.scheduler = _ns(enable_hisparse=False, enable_decode_hicache=False)
        if native_prefetch is not None:
            q.scheduler.enable_decode_linker_prefetch = native_prefetch
            q.scheduler.enable_decode_hicache = native_prefetch
        q.manager = _ns(
            pp_size=pp_size,
            linker=_ns(
                decode_prefetch=decode_prefetch,
                pool_group=_ns(sources=sources or {pool.KV: pool.KV}),
            ),
        )
        return q

    def test_prefetch_flag_guards_and_upgrade_safety(self):
        queue_cls, backend = self._apply_pd_backend(backport_active=True)
        q_ok = self._make_queue(queue_cls, backend, decode_prefetch=True)
        q_ok._init_kv_manager()
        self.assertTrue(
            q_ok.scheduler.enable_decode_linker_prefetch
            and q_ok.scheduler.enable_decode_hicache
        )

        for pattern, kwargs in (
            ("pp_size == 1", dict(pp_size=2)),
            ("SWA", dict(sources={pool.KV: pool.KV, pool.C4: pool.SWA})),
            ("SWA", dict(swa_tail=True)),
        ):
            with self.subTest(pattern=pattern, **kwargs):
                q_bad = self._make_queue(
                    queue_cls, backend, decode_prefetch=True, **kwargs
                )
                with self.assertRaisesRegex(ValueError, pattern):
                    q_bad._init_kv_manager()

        q_off = self._make_queue(
            queue_cls,
            backend,
            decode_prefetch=False,
            pp_size=2,
            sources={pool.KV: pool.KV, pool.C4: pool.SWA},
            swa_tail=True,
        )
        q_off._init_kv_manager()
        self.assertFalse(q_off.scheduler.enable_decode_linker_prefetch)

        q_cls2, backend2 = self._apply_pd_backend(backport_active=False)
        q_native = self._make_queue(
            q_cls2, backend2, decode_prefetch=False, native_prefetch=True
        )
        q_native._init_kv_manager()
        self.assertTrue(q_native.scheduler.enable_decode_linker_prefetch)

        q_mid = self._make_queue(q_cls2, backend2, decode_prefetch=True)
        q_mid._init_kv_manager()
        self.assertFalse(hasattr(q_mid.scheduler, "enable_decode_linker_prefetch"))
        self.assertFalse(q_mid.scheduler.enable_decode_hicache)


if __name__ == "__main__":
    unittest.main()
