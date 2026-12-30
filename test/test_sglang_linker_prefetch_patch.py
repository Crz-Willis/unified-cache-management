import ast
import inspect
import sys
import textwrap
import unittest
from collections import namedtuple
from concurrent.futures import Future
from contextvars import ContextVar
from functools import partial, update_wrapper
from types import FunctionType, ModuleType
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np
from common.sglang_utils import load_source

LINKER_MODULE = "sglang.srt.mem_cache.unified_cache.unified_cache_linker"
RADIX_MODULE = "sglang.srt.mem_cache.unified_radix_cache"


def load_patch(name, **dependencies):
    module = load_source(
        f"ucm/integration/sglang/patch/v0521/{name}.py", **dependencies
    )
    module.__package__ = "ucm.integration.sglang.patch.v0521"
    return module


def reject_on_peer(values, op):
    if values.shape == (1,):
        values[0] = 0


class RadixKey(tuple):
    def __new__(cls, tokens, extra_key, *, is_bigram, cache_salt, limit):
        return super().__new__(cls, tokens[:limit])

    def page_aligned(self, page_size):
        return self[: len(self) // page_size * page_size]


def prompt_fields():
    return dict(
        rid="req",
        origin_input_ids=list(range(12)),
        extra_key=None,
        cache_salt=None,
        positional_embed_overrides=None,
        _compute_max_prefix_len=lambda n: n - 1,
    )


def setup_full_cache(cache, wrapper, future):
    def insert(params):
        assert params.chunked
        return NS(last_device_node=2)

    wrapper.cache = cache
    wrapper._tail_hashes.return_value = [4]
    wrapper.cache_linker.lookup.return_value = [1]
    wrapper.cache_linker.prefetch.return_value = future
    wrapper._finish_prefetch.side_effect = partial(
        linker_patch._finish_prefetch, wrapper
    )
    cache.disable = False
    cache.page_size = 4
    cache.tree_core.is_eagle = False

    def update(phase, staging, transfers, end, **kwargs):
        if phase == "abort":
            for component, transfer in reversed(transfers):
                component.free(transfer.device_indices)
        elif phase == "prepare":
            staging.kv = NS(component_evicted_seqlens={"swa": end - 4})

    wrapper._update_load.side_effect = update
    wrapper._skip_swa = False
    cache.prefetch_stop_policy = "wait_complete"
    cache.prefetch_timeout_base = 1.0
    cache.prefetch_timeout_per_page = 0.25

    cache.insert.side_effect = insert
    full = Mock(free=cache.token_to_kv_pool_allocator.free)
    wrapper._components = [full]
    cache.components = {"full": full}
    # Insertion can deduplicate pages and change ownership of the slots.
    cache.tree_core.collect_full_device_indices.return_value = np.arange(104, 108)
    load = Mock(return_value=NS(name="kv", device_indices=np.arange(4, 8)))
    full.build_external_linker_transfer.side_effect = lambda phase, node, keys: (
        NS(name="kv", keys=keys) if phase == "lookup" else load(phase, node, keys)
    )
    return load


pool = NS(KV="kv", SWA="swa")
linker_patch = load_patch(
    "linker_prefetch",
    torch=NS(
        tensor=lambda values, **_: np.array(values, dtype=int),
        int=int,
        cat=np.concatenate,
        distributed=NS(ReduceOp=NS(MIN="min")),
    ),
    RadixKey=RadixKey,
    ComponentType=NS(FULL="full", SWA="swa"),
    LinkerTransferPhase=NS(LOAD="load", LOOKUP="lookup"),
    ExternalLinkerLoadPhase=NS(PREPARE="prepare", COMMIT="commit", ABORT="abort"),
    InsertParams=NS,
    SimpleNamespace=NS,
    PoolName=pool,
    PoolTransfer=lambda name, **kwargs: NS(name=name, **kwargs),
)


prefill_patch = load_patch(
    "prefill_prefetch",
    ast=ast,
    inspect=inspect,
    textwrap=textwrap,
    update_wrapper=update_wrapper,
)


class PrefillAdmissionTest(unittest.TestCase):
    def setUp(self):
        class Scheduler:
            enable_hicache_storage = enable_lmcache = False
            _engine_paused = False
            _record_scheduler_state_for_paused_engine = Mock()

            def flush_cache(self, empty_cache=True):
                return self.is_fully_idle(ignore_waiting=self._engine_paused)

            _prefetch_kvcache = Mock(_ucm_prefill_prefetch=False)

            def _get_new_batch_prefill_raw(self):
                admitted = []
                for req in self.waiting_queue:
                    if self.enable_hicache_storage or self.enable_lmcache:
                        done = self.tree_cache.check_prefetch_progress(req)
                        if not done:
                            continue
                    admitted.append(req)
                return admitted

            def is_fully_idle(self, for_health_check=False, ignore_waiting=False):
                return True

        prefill_patch._install_hooks(Scheduler)
        prefill_patch._install_hooks(Scheduler)
        self.scheduler = Scheduler()
        self.scheduler.disagg_prefill_bootstrap_queue = NS(max_total_num_tokens=4)
        self.cache = self.scheduler.tree_cache = Mock(_ucm_prefill_prefetch=True)
        self.scheduler.waiting_queue = ["pending", "ready"]
        self.cache.check_prefetch_progress.side_effect = lambda r: r == "ready"

    def test_pp_guard_and_timeout_defaults(self):
        class DirectLinker:
            load_mode = "prefetch"
            prefetch_policy = "timeout"

        registry = load_patch("registry_patch")
        registry.__package__ = "_test_prefill"
        common = Mock()
        defaults = ({}, 256, 1, 0.25, False)
        controller = NS(parse_storage_backend_extra_config=Mock(return_value=defaults))
        modules = {
            "_test_prefill": NS(
                prefill_prefetch=prefill_patch,
                linker_prefetch=common,
            ),
            "sglang.srt.managers.scheduler": NS(Scheduler=type(self.scheduler)),
            "sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller": NS(
                HybridCacheController=controller
            ),
            "ucm.integration.sglang.ucm_direct_linker": NS(
                UcmDirectLinker=DirectLinker
            ),
        }
        cache = NS(pp_size=2, page_size=128)
        with patch.dict(sys.modules, modules):
            with self.assertRaisesRegex(ValueError, "PP=1"):
                registry._install_prefetch(cache, DirectLinker(), "prefill")
            common.apply.assert_not_called()
            cache.pp_size = 1
            registry._install_prefetch(cache, DirectLinker(), "prefill")
        common.apply.assert_called_once_with()
        self.assertTrue(cache._ucm_prefill_prefetch)
        self.assertEqual(cache.prefetch_stop_policy, "timeout")
        self.assertEqual(cache.prefetch_timeout_per_page, 0.25 / 8)

    def test_pending_skipped_without_mutating_queue(self):
        self.assertEqual(self.scheduler._get_new_batch_prefill_raw(), ["ready"])
        self.assertEqual(self.scheduler.waiting_queue, ["pending", "ready"])
        self.cache._ucm_prefill_prefetch = False
        self.assertEqual(
            self.scheduler._get_new_batch_prefill_raw(), ["pending", "ready"]
        )
        self.scheduler.enable_hicache_storage = True
        self.assertEqual(self.scheduler._get_new_batch_prefill_raw(), ["ready"])

    def test_bootstrap_rejection_and_instance_isolation(self):
        req = NS(origin_input_ids=list(range(5)))
        self.scheduler._prefetch_kvcache(req)
        self.cache.linker.prefetch.assert_not_called()
        req.origin_input_ids.pop()
        self.scheduler._prefetch_kvcache(req)
        self.cache.linker.prefetch.assert_called_once_with(req)
        self.scheduler.disagg_prefill_bootstrap_queue = None
        self.scheduler._prefetch_kvcache(req)
        self.assertEqual(self.cache.linker.prefetch.call_count, 2)
        self.cache.linker._ucm_prefetches = {"pending": object()}
        self.assertFalse(self.scheduler.is_fully_idle())
        self.assertTrue(self.scheduler.is_fully_idle(for_health_check=True))
        self.cache._ucm_prefill_prefetch = False
        self.assertTrue(self.scheduler.is_fully_idle())
        self.scheduler._prefetch_kvcache(req)
        self.scheduler._prefetch_kvcache.__wrapped__.assert_called_once_with(
            self.scheduler, req, None
        )

    def test_paused_requeue_skips_prefetch_until_resume(self):
        req = NS(origin_input_ids=[1])
        self.scheduler._engine_paused = True
        self.scheduler._prefetch_kvcache(req)
        self.cache.linker.prefetch.assert_not_called()
        self.scheduler._engine_paused = False
        self.scheduler._prefetch_kvcache(req)
        self.cache.linker.prefetch.assert_called_once_with(req)

    def test_paused_flush_waits_for_peer_before_releasing_slots(self):
        scheduler = self.scheduler
        scheduler._engine_paused = True
        wrapper = self.cache.linker
        future = Future()
        setup_full_cache(self.cache, wrapper, future)
        slots = np.arange(4)
        state = linker_patch._ExternalPrefetch(
            future=future,
            for_decode=False,
            prefix=slots[:0],
            key=slots,
            anchor=1,
            anchor_lock=2,
            component_transfers=[(wrapper._components[0], NS(device_indices=slots))],
        )
        wrapper._ucm_prefetches = {"pending": state}
        wrapper.cancel_prefetch.side_effect = partial(
            linker_patch._cancel_prefetch, wrapper
        )
        wrapper.check_prefetch_events.side_effect = partial(
            linker_patch._check_prefetch_events, wrapper
        )
        future.set_result(True)
        reduce = self.cache._all_reduce_attn_groups
        reduce.side_effect = lambda values, op: values.fill(0)
        self.assertFalse(scheduler.flush_cache())
        self.assertTrue(state.discard)
        self.cache.dec_lock_ref.assert_not_called()
        self.cache.token_to_kv_pool_allocator.free.assert_not_called()

        reduce.side_effect = None
        scheduler._record_scheduler_state_for_paused_engine()
        self.assertFalse(wrapper._ucm_prefetches)
        self.assertTrue(scheduler.flush_cache())
        self.cache.insert.assert_not_called()
        self.cache.dec_lock_ref.assert_called_once_with(1, 2)
        self.cache.token_to_kv_pool_allocator.free.assert_called_once_with(slots)

    def test_changed_scheduler_fails_at_install(self):
        with self.assertRaisesRegex(RuntimeError, "admission loop"):
            prefill_patch._patch_admission(
                type(self.scheduler).is_fully_idle.__wrapped__
            )


class WrapperPrefetchTest(unittest.TestCase):
    def setUp(self):
        self.match = NS(prefix_indices=np.arange(4), last_device_node=1)
        self.request = NS(
            **prompt_fields(),
            cache_request_handle="attempt",
            prefix_indices=self.match.prefix_indices,
            last_node=self.match.last_device_node,
        )
        self.cache = Mock()
        self.cache.evictable_size.return_value = 0
        self.allocator = self.cache.token_to_kv_pool_allocator
        self.allocator.available_size.return_value = 4
        self.future = Future()
        self.wrapper = Mock(_ucm_prefetches={})
        self.linker = self.wrapper.cache_linker
        self.build_transfer = setup_full_cache(self.cache, self.wrapper, self.future)
        self.wrapper._sync_restorable_prefix.side_effect = (
            lambda hits, num_pages, device_hit_pages: max(
                (hit for hit in hits if hit <= num_pages), default=0
            )
        )

    def start(self, limit=None):
        return linker_patch._prefetch(self.wrapper, self.request, limit)

    def progress(self):
        return linker_patch._check_prefetch_progress(self.wrapper, "attempt")

    def poll(self, result=None):
        if result is not None:
            self.future.set_result(result)
        linker_patch._check_prefetch_events(self.wrapper)

    def take_prefix(self):
        return linker_patch._take_prefetched_prefix(self.wrapper, "attempt")

    def test_decode_prefix_cap_is_applied_before_page_alignment(self):
        for limit in (0, 4, 7):
            self.assertEqual(self.start(limit), 0)
        self.linker.lookup.assert_not_called()
        self.assertEqual(self.start(8), 4)

    def test_virtual_node_anchor_skips_prefetch(self):
        class _VirtualNode:
            pass

        session = "sglang.srt.session.streaming_session"
        with patch.dict(sys.modules, {session: NS(_VirtualNode=_VirtualNode)}):
            self.request.last_node = _VirtualNode()
            self.assertEqual(self.start(), 0)
            self.wrapper._tail_hashes.assert_not_called()
            self.linker.lookup.assert_not_called()
            self.cache.inc_lock_ref.assert_not_called()

            self.cache._ucm_prefill_prefetch = True
            self.request.full_untruncated_fill_ids = self.request.origin_input_ids
            self.request.last_node = None

            def assign_virtual(cache, *, cow_mamba=False):
                self.request.last_node = _VirtualNode()

            self.request.init_next_round_input = Mock(side_effect=assign_virtual)
            self.assertEqual(self.start(), 0)
            self.request.init_next_round_input.assert_called_once_with(
                self.cache, cow_mamba=False
            )
            self.wrapper._tail_hashes.assert_not_called()
            self.linker.lookup.assert_not_called()
            self.cache.inc_lock_ref.assert_not_called()

    def start_prefill(self):
        self.cache._ucm_prefill_prefetch = True
        self.cache.prefetch_loaded_tokens_by_reqid = {}
        self.cache.prefetch_loaded_storage_start_by_reqid = {}
        self.request.init_next_round_input = Mock()
        self.request.full_untruncated_fill_ids = self.request.origin_input_ids
        return self.start()

    def enable_swa(self, *, skip=False):
        cache = self.cache
        swa = cache.components["swa"] = Mock()
        self.wrapper._skip_swa = skip
        if not skip:
            self.wrapper._components.append(swa)
        swa.build_external_linker_transfer.return_value = NS(
            name="swa", keys=[4], device_indices=np.arange(40, 44)
        )
        return swa

    def test_decode_swa_reserves_rounded_tail_before_rank_consensus(self):
        self.enable_swa()
        self.allocator.swa_available_size.return_value = 8
        # A five-token PD tail needs both free pages, even with a storage hit.
        self.assertEqual(
            linker_patch._prefetch(self.wrapper, self.request, 8, swa_tail_len=5), 0
        )
        self.assertEqual(self.wrapper._sync_restorable_prefix.call_args.args[0], [])
        self.linker.prefetch.assert_not_called()
        self.build_transfer.assert_not_called()
        self.assertEqual(
            linker_patch._prefetch(self.wrapper, self.request, 8, swa_tail_len=4), 4
        )
        self.poll(True)
        restored = self.take_prefix()
        self.assertEqual(restored.node, 2)
        np.testing.assert_array_equal(restored.indices, np.arange(104, 108))
        self.assertFalse(self.wrapper._ucm_prefetches)

    def test_decode_swa_failed_peer_prevents_local_publication(self):
        swa = self.enable_swa()
        self.allocator.swa_available_size.return_value = 8
        self.assertEqual(
            linker_patch._prefetch(self.wrapper, self.request, 8, swa_tail_len=4), 4
        )
        # All ranks finished, one failed to read its share.
        self.cache._all_reduce_attn_groups.side_effect = (
            lambda values, op: values.__setitem__((0, 1), 0)
        )
        self.poll(True)
        self.assertIsNone(self.take_prefix())
        self.cache.insert.assert_not_called()
        swa.free.assert_called_once()
        self.allocator.free.assert_called_once()

    def test_decode_swa_cancel_releases_both_pools_after_io(self):
        swa = self.enable_swa()
        self.allocator.swa_available_size.return_value = 8
        self.future.set_running_or_notify_cancel()
        self.assertEqual(
            linker_patch._prefetch(self.wrapper, self.request, 8, swa_tail_len=4), 4
        )
        linker_patch._cancel_prefetch(self.wrapper, "attempt")
        swa.free.assert_not_called()
        self.poll(True)
        self.allocator.free.assert_called_once()
        swa.free.assert_called_once()
        self.cache.insert.assert_not_called()
        self.cache.dec_lock_ref.assert_called_once()
        self.assertFalse(self.wrapper._ucm_prefetches)

    def test_prefill_swa_publishes_with_native_component_hooks(self):
        swa = self.enable_swa()
        self.assertEqual(self.start_prefill(), 4)
        for name in (pool.KV, pool.SWA):
            self.assertEqual(linker_patch._prefetch_size(self.wrapper, name), 4)
        self.assertEqual(
            [c.args[0] for c in swa.build_external_linker_transfer.call_args_list],
            ["lookup", "load"],
        )
        lookup = self.linker.lookup.call_args.args[1]
        read = self.linker.prefetch.call_args.args[0]
        for transfers in (lookup, read):
            self.assertEqual([t.name for t in transfers], ["kv", "swa"])
        self.poll(True)
        params = self.cache.insert.call_args.args[0]
        self.assertEqual(params.component_evicted_seqlens, {"swa": 4})
        self.assertTrue(params.track_adopted_ranges)
        prepare, commit = self.wrapper._update_load.call_args_list
        self.assertEqual((prepare.args[0], commit.args[0]), ("prepare", "commit"))
        np.testing.assert_array_equal(
            commit.kwargs["canonical_full"], np.arange(104, 108)
        )
        self.assertEqual(linker_patch._prefetch_size(self.wrapper, pool.SWA), 0)

    def test_partial_component_allocation_rolls_back_full(self):
        swa = self.enable_swa()
        swa.build_external_linker_transfer.side_effect = [NS(name="swa"), None]
        self.assertEqual(self.start_prefill(), 0)
        self.linker.prefetch.assert_not_called()
        self.allocator.free.assert_called_once()
        swa.free.assert_not_called()
        self.assertFalse(self.wrapper._ucm_prefetches)

    def test_ring_reprefills_window_without_allocating_swa(self):
        swa = self.enable_swa(skip=True)
        self.cache.swa_reprefill_tail_tokens.return_value = 4
        self.assertEqual(self.start_prefill(), 4)
        self.poll(True)
        swa.build_external_linker_transfer.assert_not_called()
        self.assertEqual(
            self.cache.insert.call_args.args[0].component_evicted_seqlens, {"swa": 8}
        )

    def test_timeout_releases_admission_but_not_inflight_slots(self):
        swa = self.enable_swa()
        self.cache.prefetch_stop_policy = "timeout"
        self.future.set_running_or_notify_cancel()
        self.assertEqual(self.start_prefill(), 4)
        with patch.object(linker_patch.time, "perf_counter", side_effect=[10, 11, 12]):
            for expected in (False, False, True):
                self.assertEqual(self.progress(), expected)
        self.assertEqual(linker_patch._prefetch_size(self.wrapper, pool.SWA), 4)
        swa.free.assert_not_called()
        self.poll(True)
        self.cache.insert.assert_not_called()
        swa.free.assert_called_once()
        self.allocator.free.assert_called_once()

    def test_peer_timeout_stops_local_wait(self):
        self.cache.prefetch_stop_policy = "timeout"
        self.start_prefill()

        self.cache._all_reduce_attn_groups.side_effect = reject_on_peer
        self.assertTrue(self.progress())
        self.assertTrue(self.future.cancelled())
        self.poll()
        self.assertFalse(self.wrapper._ucm_prefetches)

    def test_decode_read_failure_cannot_be_consumed_as_success(self):
        self.assertEqual(self.start(), 4)
        self.future.set_exception(RuntimeError("read failed after advertisement"))
        with self.assertLogs(linker_patch.logger, level="ERROR"):
            self.poll()
        self.assertTrue(self.progress())
        self.assertIsNone(self.take_prefix())
        self.cache.insert.assert_not_called()
        self.allocator.free.assert_called_once()
        self.cache.dec_lock_ref.assert_called_once()

    def test_decode_never_abandons_advertised_prefix(self):
        self.cache.prefetch_stop_policy = "best_effort"
        self.assertEqual(self.start(), 4)
        self.assertFalse(self.progress())
        self.assertFalse(self.future.cancelled())
        self.poll(True)
        self.assertIsNotNone(self.take_prefix())

    def test_best_effort_consumes_ready_read(self):
        self.cache.prefetch_stop_policy = "best_effort"
        self.start_prefill()
        self.future.set_result(True)
        self.assertTrue(self.progress())
        self.cache.insert.assert_called_once()
        self.assertFalse(self.wrapper._ucm_prefetches)

    def test_best_effort_discards_pending_read(self):
        self.cache.prefetch_stop_policy = "best_effort"
        self.start_prefill()
        self.assertTrue(self.progress())
        self.assertTrue(self.future.cancelled())
        self.poll()
        self.cache.insert.assert_not_called()
        self.assertFalse(self.wrapper._ucm_prefetches)

    def test_disabled_cache_skips_prefetch(self):
        self.cache.disable = True
        self.assertEqual(self.start_prefill(), 0)
        self.request.init_next_round_input.assert_not_called()

    def test_prefill_publishes_without_decode_lock(self):
        self.assertEqual(self.start_prefill(), 4)
        self.assertFalse(self.progress())
        self.poll(True)
        self.assertTrue(self.progress())
        self.assertEqual(self.wrapper._ucm_prefetches, {})
        self.cache.insert.assert_called_once()
        self.cache.inc_lock_ref.assert_called_once_with(1)
        self.cache.dec_lock_ref.assert_called_once()
        self.cache.tree_core.collect_full_device_indices.assert_not_called()
        self.assertEqual(self.cache.prefetch_loaded_tokens_by_reqid, {"attempt": 4})
        self.assertEqual(
            self.cache.prefetch_loaded_storage_start_by_reqid, {"attempt": 4}
        )

    def test_prefill_failure_releases_slots_for_recomputation(self):
        self.assertEqual(self.start_prefill(), 4)
        self.poll(False)
        self.assertEqual(self.wrapper._ucm_prefetches, {})
        self.allocator.free.assert_called_once()
        self.cache.insert.assert_not_called()
        self.assertEqual(self.cache.prefetch_loaded_tokens_by_reqid, {})

    def check_cancel_running(self, start):
        self.future.set_running_or_notify_cancel()
        self.assertEqual(start(), 4)
        linker_patch._cancel_prefetch(self.wrapper, "attempt")
        self.poll()
        self.allocator.free.assert_not_called()
        self.poll(True)
        self.allocator.free.assert_called_once()
        self.assertFalse(self.wrapper._ucm_prefetches)

    def test_prefill_abort_waits_for_io(self):
        self.check_cancel_running(self.start_prefill)
        self.cache.insert.assert_not_called()

    def test_waits_for_peer_then_hands_off_canonical_indices(self):
        self.assertEqual(self.start(), 4)
        self.assertEqual(linker_patch._prefetch_size(self.wrapper, pool.KV), 4)
        self.future.set_result(True)
        self.cache._all_reduce_attn_groups.side_effect = lambda v, _: v.fill(0)
        self.poll()
        self.assertFalse(self.progress())
        self.cache._all_reduce_attn_groups.side_effect = None
        self.poll()
        restored = self.take_prefix()
        self.cache.tree_core.mark_external_cache_stored_path.assert_called_once_with(
            2, 1
        )
        self.assertEqual(restored.node, 2)
        self.cache.tree_core.collect_full_device_indices.assert_called_once_with(2, 1)
        self.cache.match_prefix.assert_not_called()
        np.testing.assert_array_equal(restored.indices, [104, 105, 106, 107])
        self.cache.dec_lock_ref.assert_called_once()
        self.assertEqual(linker_patch._prefetch_size(self.wrapper, pool.KV), 0)

    def test_warm_cache_delegates_eviction_and_allocation_to_full(self):
        self.allocator.available_size.return_value = 0
        self.cache.evictable_size.return_value = 4
        self.assertEqual(self.start(), 4)
        self.build_transfer.assert_called_once_with("load", None, [4])
        self.linker.prefetch.assert_called_once_with([self.build_transfer.return_value])
        self.allocator.alloc.assert_not_called()
        self.cache.evict_for_alloc.assert_not_called()

    def test_sparse_hits_use_full_lookup_mask_without_capacity_collectives(self):
        self.request.origin_input_ids = list(range(20))
        self.wrapper._tail_hashes.return_value = [4, 8, 12]
        self.linker.lookup.return_value = [1, 3]
        self.assertEqual(self.start(), 12)
        self.wrapper._sync_restorable_prefix.assert_called_once_with(
            [1, 3], num_pages=3, device_hit_pages=0
        )
        self.build_transfer.assert_called_once_with("load", None, [4, 8, 12])
        self.cache._all_reduce_attn_groups.assert_called_once()

    def test_load_declined_releases_anchor_without_submitting(self):
        self.build_transfer.return_value = None
        self.assertEqual(self.start(), 0)
        self.linker.prefetch.assert_not_called()
        self.allocator.free.assert_not_called()
        self.cache.dec_lock_ref.assert_called_once()
        self.assertFalse(self.wrapper._ucm_prefetches)

    def test_submission_declined_releases_component_slots(self):
        self.linker.prefetch.return_value = None
        self.assertEqual(self.start(), 0)
        self.allocator.free.assert_called_once_with(
            self.build_transfer.return_value.device_indices
        )
        self.assertFalse(self.wrapper._ucm_prefetches)
        self.cache.inc_lock_ref.assert_called_once_with(self.match.last_device_node)
        self.cache.dec_lock_ref.assert_called_once_with(
            self.match.last_device_node,
            self.cache.inc_lock_ref.return_value.to_dec_params.return_value,
        )
        self.linker.prefetch.return_value = self.future
        self.assertEqual(self.start(), 4)

    def test_peer_submission_rejection_keeps_slots_until_io_stops(self):
        self.future.set_running_or_notify_cancel()

        def reject_after_submit(values, op):
            if self.linker.prefetch.called:
                reject_on_peer(values, op)

        self.cache._all_reduce_attn_groups.side_effect = reject_after_submit
        self.assertEqual(self.start(), 0)
        self.poll()
        self.allocator.free.assert_not_called()
        self.poll(True)
        self.allocator.free.assert_called_once()
        self.assertEqual(self.wrapper._ucm_prefetches, {})
        self.linker.prefetch.assert_called_once()

    def test_duplicate_submission_keeps_existing_read(self):
        self.assertEqual(self.start(), 4)
        self.assertEqual(self.start(), 0)
        self.linker.prefetch.assert_called_once()

    def test_collect_error_does_not_repeat_publication(self):
        self.assertEqual(self.start(), 4)
        self.future.set_result(True)
        self.cache.tree_core.collect_full_device_indices.side_effect = RuntimeError(
            "collect"
        )
        with self.assertRaisesRegex(RuntimeError, "collect"):
            self.poll()
        self.poll()
        self.cache.dec_lock_ref.assert_called_once()
        self.allocator.free.assert_not_called()
        self.assertFalse(self.wrapper._ucm_prefetches)

    def test_cancel_running_read_waits_before_recycling(self):
        self.check_cancel_running(self.start)
        self.cache.dec_lock_ref.assert_called_once()
        self.cache.match_prefix.assert_not_called()

    def test_failed_prefetch_frees_slots(self):
        self.assertEqual(self.start(), 4)
        self.poll(False)
        self.assertIsNone(self.take_prefix())
        self.allocator.free.assert_called_once()
        self.assertEqual(linker_patch._prefetch_size(self.wrapper, pool.KV), 0)

    def test_close_reaps_local_prefetch_without_attention_collective(self):
        class BaseLinker:
            pass

        class Wrapper:
            def __init__(self, cache, cache_linker):
                self.cache, self.cache_linker = cache, cache_linker

            _update_load = Mock()
            reset = Mock()
            close = Mock()
            release_request = Mock()

        class Cache:
            check_hicache_events = Mock()
            check_prefetch_progress = Mock()
            protected_size = Mock()
            full_protected_size = Mock()
            swa_protected_size = Mock()
            release_aborted_request = Mock()
            claim_kv_row = Mock()

        modules = {
            LINKER_MODULE: NS(
                UnifiedCacheLinker=BaseLinker, UnifiedCacheLinkerWrapper=Wrapper
            ),
            RADIX_MODULE: NS(UnifiedRadixCache=Cache),
        }
        with patch.dict(sys.modules, modules):
            linker_patch.apply()
            linker_patch.apply()
        wrapper = Wrapper(self.cache, BaseLinker())
        prefill = Wrapper(NS(_ucm_prefill_prefetch=True), BaseLinker())
        self.assertIs(prefill.match(None, self.request, self.match), self.match)
        self.assertNotIn("match", vars(wrapper))

        Handle = namedtuple("Handle", "rid attempt_id")
        old, current = Handle("r", 0), Handle("r", 1)
        cache = Cache()
        cache.linker = prefill
        for handle in (old, current):
            prefill._ucm_prefetches[handle] = NS(
                done=False, discard=False, future=Future()
            )
        cache.release_aborted_request(old)
        self.assertTrue(prefill._ucm_prefetches[old].discard)
        req = NS(cache_request_handle=current, finished=Mock(return_value=False))
        cache.claim_kv_row(req)
        self.assertFalse(prefill._ucm_prefetches[current].discard)
        req.finished.return_value = True
        cache.claim_kv_row(req)
        self.assertTrue(prefill._ucm_prefetches[current].discard)
        self.assertFalse(hasattr(wrapper.cache_linker, "prefetch"))
        self.assertEqual(self.start(), 4)
        wrapper._update_load = self.wrapper._update_load
        wrapper._ucm_prefetches.update(self.wrapper._ucm_prefetches)
        self.cache._all_reduce_attn_groups.reset_mock()
        wrapper.close()
        self.cache._all_reduce_attn_groups.assert_not_called()
        self.allocator.free.assert_called_once()
        self.assertEqual(wrapper.prefetch_size(pool.KV), 0)


class DecodeIntegrationTest(unittest.TestCase):
    def setUp(self):
        class PreallocMixin:
            _build_decode_prefix_match = Mock(_ucm_prefetch_backport=False)
            _start_hicache_prefetch = Mock()
            _hicache_pending_restore_tokens = Mock(return_value=99)

        class TransferMixin:
            _process_hicache_local_restores = Mock()

        class PrefixMatch(NS):
            prefetch_registered = False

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
            _init_kv_manager = Mock(return_value="p2p")
            _alloc_for_decode_prealloc = Mock()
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

        self.status = NS(PENDING="pending", READY="ready", FAILED="failed")
        module = load_patch(
            "decode_prefetch",
            FunctionType=FunctionType,
            ContextVar=ContextVar,
        )
        config = NS(
            disaggregation_decode_enable_radix_cache=True,
            disaggregation_decode_retraction_backup="cpu_tensor",
            disaggregation_decode_host_receive_threshold=0,
        )
        disagg = ModuleType("sglang.srt.disaggregation")
        self.allocator_cls = type("SeparatePool", (), {})
        self.match = Mock()
        self.state_types = Mock()
        disagg.decode = NS(
            match_prefix_for_req=self.match,
            SWAKVPool=NS,
            CLIP_MAX_NEW_TOKEN=64,
            page_align_floor=lambda n, page: n // page * page,
            kv_to_page_indices=lambda slots, page: slots[::page],
            FINISH_ABORT=type("Abort", (), {}),
            StateType=self.state_types,
            _is_npu=False,
            get_disagg=lambda: config,
            DecodePreallocQueue=PreallocQueue,
            _is_fake_transfer=lambda req: False,
        )
        disagg.decode_hicache_mixin = NS(
            DecodeHiCachePreallocMixin=PreallocMixin,
            DecodeHiCacheTransferMixin=TransferMixin,
            DecodePrefixMatch=PrefixMatch,
            HiCacheRestoreResult=self.status,
        )
        memory = NS(disable_radix_cache=False, enable_hierarchical_cache=False)
        modules = {
            module.__package__ + ".decode_prealloc": load_patch("decode_prealloc"),
            "sglang.srt.mem_cache.allocator.swa": NS(
                SWATokenToKVPoolAllocator=self.allocator_cls
            ),
            disagg.__name__: disagg,
            "sglang.srt.runtime_context": NS(
                get_memory=lambda: memory, get_disagg=lambda: config
            ),
            "ucm.integration.sglang.ucm_direct_linker": NS(UcmDirectLinker=Mock),
        }
        with patch.dict(sys.modules, modules):
            module.apply()
        self.decode_module = module
        self.prealloc = PreallocQueue()
        self.prealloc.token_to_kv_pool_allocator = self.allocator_cls()
        self.prealloc.token_to_kv_pool = NS()
        self.prealloc._uses_swa_tail_prealloc = Mock(return_value=True)
        self.transfer = TransferMixin()
        self.wrapper = Mock(_ucm_prefetches={}, _skip_swa=False)
        self.cache = Mock(linker=self.wrapper)
        self.scheduler = NS(enable_decode_linker_prefetch=True)
        for queue in (self.prealloc, self.transfer):
            queue.tree_cache = self.cache
            queue.scheduler = self.scheduler

    def test_p2p_prefetch_uses_cache_layout_without_pd_manager(self):
        self.scheduler.enable_hisparse = False
        for pp, swa, expected in (
            (1, False, True),
            (2, False, False),
            (1, True, True),
            (2, True, False),
        ):
            self.cache.is_swa_enabled = swa
            self.prealloc.pp_size = pp
            if expected:
                self.assertEqual(self.prealloc._init_kv_manager(), "p2p")
            else:
                with self.assertLogs(self.decode_module.logger, level="WARNING"):
                    self.assertEqual(self.prealloc._init_kv_manager(), "p2p")
            self.assertIs(self.scheduler.enable_decode_linker_prefetch, expected)
            self.assertIs(self.scheduler.enable_decode_hicache, expected)
            self.assertIs(self.wrapper._ucm_decode_cache, True)

    def test_decode_swa_unsupported_layouts_keep_native_path(self):
        self.scheduler.enable_hisparse = False
        self.cache.is_swa_enabled = True
        q = self.prealloc
        q.pp_size = 1
        shared = type("SharedPool", (self.allocator_cls,), {})
        for allocator, ring, paged in (
            (shared(), False, True),
            (self.allocator_cls(), True, True),
            (self.allocator_cls(), False, False),
        ):
            q.token_to_kv_pool_allocator = allocator
            self.wrapper._skip_swa = ring
            q._uses_swa_tail_prealloc.return_value = paged
            with self.assertLogs(self.decode_module.logger, level="WARNING"):
                q._init_kv_manager()
            self.assertEqual(q.pop_preallocated(), "native")

    def test_decode_swa_counts_storage_pages_only_for_allocation(self):
        q = self.prealloc
        allocate = q._alloc_for_decode_prealloc
        for l1 in (0, 4, 8):
            indices = Mock()
            allocate(
                q.token_to_kv_pool_allocator,
                prefix_indices=indices,
                prefix_len=l1,
                total_prefix_len=8,
                uses_swa_tail=True,
            )
            args = allocate.__wrapped__.call_args.kwargs
            self.assertEqual(args["prefix_len"], 8)
            if l1:
                self.assertIs(args["prefix_indices"], indices)
            else:
                indices.new_full.assert_called_once_with((1,), -1)
                self.assertIs(args["prefix_indices"], indices.new_full.return_value)

    def test_p2p_prefetch_rejects_incompatible_cache(self):
        self.scheduler.enable_hisparse = True
        self.prealloc._init_kv_manager.__wrapped__.reset_mock()
        with self.assertRaisesRegex(ValueError, "device radix cache"):
            self.prealloc._init_kv_manager()
        self.prealloc._init_kv_manager.__wrapped__.assert_not_called()

    def check_native_settings(self, linker):
        self.wrapper.cache_linker = linker
        del self.scheduler.enable_decode_linker_prefetch
        self.assertEqual(self.prealloc._init_kv_manager(), "p2p")
        self.assertFalse(hasattr(self.scheduler, "enable_decode_linker_prefetch"))

    def test_ucm_linker_without_decode_prefetch_attr_keeps_native_settings(self):
        self.check_native_settings(Mock(spec=()))

    def test_other_linker_keeps_native_settings(self):
        self.check_native_settings(object())

    def _queue_request(self):
        q = self.prealloc
        q.pp_size = 1
        q.scheduler = NS(
            enable_decode_linker_prefetch=True,
            enable_decode_hicache=True,
            enable_hisparse=False,
            enable_priority_scheduling=False,
            enable_lora=False,
            running_batch=NS(reqs=[]),
        )
        req = NS(
            cache_request_handle="attempt", finished_reason=None, kv=NS(req_pool_idx=0)
        )
        entry = NS(req=req, waiting_for_input=True, is_rebootstrap=False)
        q.queue = [entry]
        q._resolve_pending_reqs = Mock()
        q._update_handshake_waiters = Mock()
        q._uses_swa_tail_prealloc = Mock(return_value=False)
        q._uses_swa_reservation = Mock(return_value=False)
        q.req_to_metadata_buffer_idx_allocator = Mock()
        q.req_to_metadata_buffer_idx_allocator.available_size.return_value = 1
        q.req_to_token_pool = NS(
            available_size=lambda: 1, req_to_token=[list(range(12))]
        )
        q.kv_manager = NS(kv_args=NS(state_types=[]))
        q.token_to_kv_pool_allocator = NS(
            page_size=4, translate_kv_indices_for_transfer=lambda indices: indices
        )
        q._rebootstrap_prefill_len = lambda req: 12
        q._release_matched_prefix_lock = Mock()
        result = NS(device_indices=list(range(4)), last_device_node=1)
        req.prefix_indices, req.last_node = (
            result.device_indices,
            result.last_device_node,
        )
        q._match_prefix_and_lock = lambda req: q._build_decode_prefix_match(req, result)
        q._prealloc_reservation_fits = Mock(return_value=True)
        q._send_kv_metadata = Mock()
        return entry

    def test_decode_swa_caps_match_before_lock_and_keeps_tail_for_pd(self):
        for hit, tail, restored in (
            (12, 4, 0),
            (4, 4, 0),
            (4, 4, 4),
            (0, 4, 8),
            (12, 12, 0),
        ):
            with self.subTest(hit=hit, tail=tail):
                entry = self._queue_request()
                req = entry.req
                req.rid = "swa"
                req.origin_input_ids = list(range(12))
                req.sampling_params = NS(max_new_tokens=1)
                q = self.prealloc
                q.scheduler.sliding_window_size = 4
                q.req_to_token_pool.req_to_token = np.arange(12).reshape(1, 12)
                q.token_to_kv_pool_allocator.translate_kv_indices_for_transfer = list
                q._swa_tail_len = Mock(return_value=tail)
                q._uses_swa_tail_prealloc.return_value = True
                q._uses_swa_reservation.return_value = True
                q._swa_aware_allocatable_token_budgets = Mock(return_value=(16, 16))
                q._swa_tail_allocatable_token_budget = Mock(return_value=16)
                q._prealloc_required_tokens = q._prealloc_kv_lens = Mock(
                    return_value=(12, tail)
                )
                q._reclaim_swa_tail_capacity = Mock(return_value=None)
                q.kv_manager.kv_args.state_types = [self.state_types.SWA]
                q.token_to_kv_pool_allocator.translate_swa_indices_for_transfer = (
                    lambda ids: ids
                )
                cap = 12 - tail
                l1 = min(hit, cap)
                self.match.return_value = NS(
                    device_indices=list(range(l1)), last_device_node=l1
                )
                self.wrapper.prefetch.return_value = restored
                self.wrapper.prefetch.reset_mock()
                self.cache.dec_swa_lock_only.reset_mock()
                self.assertEqual(q.pop_preallocated(), ([entry], []))
                self.assertEqual(self.match.call_args.args[2], list(range(cap)))
                self.cache.inc_lock_ref.assert_called_with(l1)
                self.assertEqual(self.cache.dec_swa_lock_only.called, bool(l1))
                self.wrapper.prefetch.assert_called_once_with(
                    req, cap, swa_tail_len=tail
                )
                q._send_kv_metadata.assert_called_once_with(
                    entry,
                    list(range(l1 + restored, 12)),
                    4,
                    [[8]],
                    decode_prefix_len=l1 + restored,
                )

    def test_decode_forwards_scheduler_prefix_limit(self):
        entry = self._queue_request()
        result = NS(device_indices=[], last_device_node=1)
        match = self.prealloc._build_decode_prefix_match(
            entry.req, result, max_prefix_len=8
        )
        self.wrapper.prefetch.return_value = 0
        self.prealloc._start_hicache_prefetch(entry.req, match)
        self.wrapper.prefetch.assert_called_once_with(entry.req, 8)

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
        self.cache.check_prefetch_progress.side_effect = [False, False, True]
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
        self.prealloc.queue.append(NS(req=Mock()))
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

    def _prepare_linker_read(self):
        # Use the real wrapper lifecycle, with only storage and the radix tree stubbed.
        entry = self._queue_request()
        entry.req.__dict__.update(prompt_fields())
        self.cache.evictable_size.return_value = 4
        self.cache.token_to_kv_pool_allocator.available_size.return_value = 0
        wrapper = self.wrapper
        future = Future()
        build_transfer = setup_full_cache(self.cache, wrapper, future)
        wrapper._sync_restorable_prefix.return_value = 1
        wrapper.prefetch.side_effect = partial(linker_patch._prefetch, wrapper)
        wrapper.take_prefetched_prefix.side_effect = partial(
            linker_patch._take_prefetched_prefix, wrapper
        )
        self.cache.check_prefetch_progress.side_effect = partial(
            linker_patch._check_prefetch_progress, wrapper
        )
        return entry, future, build_transfer

    def test_p2p_indexer_excludes_uninstalled_storage_slots(self):
        entry, future, _ = self._prepare_linker_read()
        q = self.prealloc
        q.kv_manager.kv_args.state_types = [self.state_types.DSA]
        q.token_to_kv_pool.page_size = 4
        q.req_to_token_pool.req_to_token = np.array(
            [list(range(4)) + [-1] * 4 + list(range(48, 52))]
        )
        self.assertEqual(q.pop_preallocated(), ([entry], []))
        self.assertFalse(future.done())
        sent = q._send_kv_metadata.call_args
        self.assertEqual(sent.kwargs["decode_prefix_len"], 8)
        # The test page converter returns the first slot of each page.
        np.testing.assert_array_equal(sent.args[3][0], [48])

    def test_common_sender_aligns_indexer_before_backend_dispatch(self):
        class Sender:
            bootstrap_room = 7
            num_kv_indices = 2

            def _prepare_send_indices(self, kv_indices, state_indices=None):
                return kv_indices, slice(1, 2), self.last, self.skip

        modules = {
            "sglang.srt.disaggregation.base.conn": NS(StateType=NS(DSA="dsa")),
            "sglang.srt.disaggregation.common.conn": NS(CommonKVSender=Sender),
        }
        p2p = load_patch("p2p_patch")
        with patch.dict(sys.modules, modules):
            p2p.apply()
            p2p.apply()
        sender = Sender()
        mgr = sender.kv_mgr = Mock(kv_args=NS(state_types=["tail", "dsa"]))
        for last, skip, sizes, expected, failed in (
            (True, False, [2, 2], [20, 30], False),
            (True, False, [3], [10, 20, 30], False),
            (False, False, [2], [10, 20, 30], False),
            (True, True, [2], [10, 20, 30], False),
            (True, False, [3, 2], [10, 20, 30], True),
            (True, False, [1], [10, 20, 30], True),
            (True, False, [None], [10, 20, 30], True),
        ):
            with self.subTest(last=last, skip=skip, sizes=sizes):
                sender.last, sender.skip = last, skip
                peers = {
                    i: NS(
                        is_dummy=False,
                        dst_state_indices=(
                            [[8], list(range(n))] if n is not None else []
                        ),
                    )
                    for i, n in enumerate(sizes)
                }
                peers[-1] = NS(is_dummy=True)
                mgr.transfer_infos = {7: peers}
                mgr.conclude_failure.reset_mock()
                state = [[7], [10, 20, 30]]
                result = sender._prepare_send_indices([30], state)
                self.assertEqual(result, ([30], slice(1, 2), last, skip or failed))
                self.assertEqual(state, [[7], expected])
                self.assertEqual(mgr.conclude_failure.called, failed)

    def test_p2p_receives_only_delta_while_storage_prefix_is_pending(self):
        entry, future, _ = self._prepare_linker_read()
        q = self.prealloc
        self.cache._ucm_pd_manager = None
        self.cache.is_swa_enabled = False
        q.scheduler.enable_decode_linker_prefetch = False
        q.scheduler.enable_decode_hicache = False
        self.assertEqual(q._init_kv_manager(), "p2p")
        self.assertTrue(q.scheduler.enable_decode_hicache)
        # Use non-contiguous physical pages to distinguish a logical prefix
        # length from the page IDs advertised to the native receiver.
        q.req_to_token_pool.req_to_token = [list(range(8)) + list(range(48, 52))]
        self.assertEqual(q.pop_preallocated(), ([entry], []))
        q._send_kv_metadata.assert_called_once_with(
            entry, [48, 49, 50, 51], 4, [], decode_prefix_len=8
        )
        self.assertFalse(future.done())
        entry.hicache_restore_status = self.status.PENDING
        self.check_restore(entry, self.status.PENDING)
        future.set_result(True)
        linker_patch._check_prefetch_events(self.wrapper)
        self.check_restore(entry, self.status.READY)
        self.assertFalse(self.wrapper._ucm_prefetches)

    def test_peer_rejection_falls_back_to_l1_only_after_write_stops(self):
        entry, future, _ = self._prepare_linker_read()
        future.set_running_or_notify_cancel()

        self.cache._all_reduce_attn_groups.side_effect = reject_on_peer
        q = self.prealloc
        self.assertEqual(q.pop_preallocated(), ([], []))
        self.assertEqual(q.pop_preallocated(), ([], []))
        q._send_kv_metadata.assert_not_called()
        self.cache.token_to_kv_pool_allocator.free.assert_not_called()
        future.set_result(True)
        linker_patch._check_prefetch_events(self.wrapper)
        self.cache.token_to_kv_pool_allocator.free.assert_called_once()
        self.assertEqual(q.pop_preallocated(), ([entry], []))
        self.wrapper.cache_linker.prefetch.assert_called_once()
        q._send_kv_metadata.assert_called_once_with(
            entry, list(range(4, 12)), 4, [], decode_prefix_len=4
        )

    def check_restore(self, entry, expected):
        self.transfer._process_hicache_local_restores([entry])
        self.assertEqual(entry.hicache_restore_status, expected)

    def test_advertised_read_failure_stops_handoff(self):
        entry, future, _ = self._prepare_linker_read()
        self.prealloc.pop_preallocated()
        self.assertEqual(
            self.prealloc._send_kv_metadata.call_args.kwargs["decode_prefix_len"], 8
        )
        entry.hicache_restore_status = self.status.PENDING
        future.set_result(False)
        linker_patch._check_prefetch_events(self.wrapper)
        self.check_restore(entry, self.status.FAILED)
        self.assertFalse(self.wrapper._ucm_prefetches)
        self.cache.insert.assert_not_called()

    def test_preallocation_and_linker_handoff(self):
        entry, future, build_transfer = self._prepare_linker_read()
        wrapper = self.wrapper
        self.prealloc.pop_preallocated()
        build_transfer.assert_called_once_with("load", None, [4])
        entry.hicache_restore_status = self.status.PENDING
        self.check_restore(entry, self.status.PENDING)
        future.set_result(True)
        linker_patch._check_prefetch_events(wrapper)
        self.check_restore(entry, self.status.READY)
        np.testing.assert_array_equal(
            entry.hicache_restored_kv_indices, [104, 105, 106, 107]
        )
        self.assertFalse(wrapper._ucm_prefetches)

    def test_restore_gates_transfer_and_missing_advertised_prefix_fails(self):
        req = NS(cache_request_handle="attempt")
        decoded = NS(
            req=req,
            prefix_match=NS(prefetch_registered=True),
            hicache_restore_status=self.status.PENDING,
        )
        self.cache.check_prefetch_progress.return_value = False
        self.check_restore(decoded, self.status.PENDING)
        self.wrapper.take_prefetched_prefix.assert_not_called()
        self.cache.check_prefetch_progress.return_value = True
        self.wrapper.take_prefetched_prefix.return_value = None
        self.check_restore(decoded, self.status.FAILED)
        decoded.hicache_restore_status = self.status.PENDING
        self.wrapper.take_prefetched_prefix.return_value = NS(
            node=2, lock="receipt", indices=[5, 6, 7, 8]
        )
        self.check_restore(decoded, self.status.READY)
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
            offload_nodes = Mock(_ucm_pd=False)
            reset = Mock()

        class RadixCache:
            insert = Mock()
            release_host_resources = Mock()

        class Scheduler:
            def __init__(self, tree_cache):
                self.tree_cache = tree_cache
                self._engine_paused = False
                self.flushed = 0

            def is_fully_idle(self, for_health_check=False, ignore_waiting=False):
                return True

            def flush_cache(self, empty_cache=True):
                if self.is_fully_idle():
                    self.tree_cache.reset()
                    self.flushed += 1
                    return True
                return False

        self.patch_module = load_patch("pd_cache", ContextVar=ContextVar)
        decode_mixin = NS(process_decode_queue=Mock())
        batch_mixin = NS(maybe_cache_unfinished_req=Mock())
        disagg = NS(
            decode=NS(SchedulerDisaggregationDecodeMixin=decode_mixin),
            decode_schedule_batch_mixin=batch_mixin,
        )

        class FlushWrapper:
            def __init__(self, scheduler):
                self._is_fully_idle = scheduler.is_fully_idle
                self._flush_cache = scheduler.flush_cache
                self._pending = None
                self._ipc_channels = Mock()

        scheduler = NS(Scheduler=Scheduler, SchedulerFlushWrapper=FlushWrapper)
        modules = {
            "torch": linker_patch.torch,
            "sglang.srt.disaggregation": disagg,
            "sglang.srt.managers": NS(scheduler=scheduler),
            "sglang.srt.managers.io_struct": NS(FlushCacheReqOutput=NS),
            LINKER_MODULE: NS(UnifiedCacheLinkerWrapper=Wrapper),
            RADIX_MODULE: NS(UnifiedRadixCache=RadixCache),
        }
        with patch.dict(sys.modules, modules):
            self.patch_module.apply()
        self.Scheduler = Scheduler
        self.FlushWrapper = scheduler.SchedulerFlushWrapper
        self.prebuilt = batch_mixin.maybe_cache_unfinished_req
        self.process_queue = decode_mixin.process_decode_queue

    def _make_cache(self, *, request_status=None, decode_rooms=None, prefetches=None):
        manager = NS(
            request_status=request_status or {}, decode_rooms=decode_rooms or {}
        )
        return Mock(
            _ucm_pd_manager=manager, linker=NS(_ucm_prefetches=prefetches or {})
        )

    def test_p2p_does_not_assume_prefill_persisted_the_prompt(self):
        cache = self._make_cache()
        cache._ucm_pd_manager = None
        cache.linker._ucm_decode_cache = True
        req = NS(last_node=1)
        self.prebuilt.__wrapped__.side_effect = (
            lambda *_: self.patch_module._stored_insert.get()
        )
        self.assertIsNone(self.prebuilt(req, cache))
        self.prebuilt.__wrapped__.assert_called_once_with(req, cache)

    def test_retraction_does_not_inherit_prompt_writeback_suppression(self):
        req = NS(last_node=1, _ucm_pd_stores_prompt=True)
        cache = self._make_cache()
        self.prebuilt.__wrapped__.side_effect = (
            lambda *_: self.patch_module._stored_insert.get()
        )
        self.assertEqual(self.prebuilt(req, cache), (cache, 1))
        self.assertIsNone(self.prebuilt(req, cache))

    def test_deferred_flush_waits_for_peer_before_reset(self):
        cache = self._make_cache()
        wrapper = self.FlushWrapper(self.Scheduler(cache))
        req = NS(timeout_s=10)
        cache._all_reduce_attn_groups.side_effect = lambda v, _: v.__setitem__(0, 0)
        self.assertIsNone(wrapper.handle(req))
        cache.reset.assert_not_called()
        cache._all_reduce_attn_groups.assert_called_once()
        cache._all_reduce_attn_groups.side_effect = None
        wrapper.check_pending()
        cache.reset.assert_called_once()
        wrapper._ipc_channels.send_to_tokenizer.send_output.assert_called_once_with(
            NS(success=True), req
        )

    def test_deferred_flush_expires_together_when_peer_times_out(self):
        cache = self._make_cache(decode_rooms={1: "room"})
        wrapper = self.FlushWrapper(self.Scheduler(cache))
        self.assertIsNone(wrapper.handle(NS(timeout_s=10)))
        cache._all_reduce_attn_groups.side_effect = lambda v, _: v.fill(0)
        wrapper.check_pending()
        self.assertIsNone(wrapper._pending)
        cache.reset.assert_not_called()
        send = wrapper._ipc_channels.send_to_tokenizer.send_output
        self.assertFalse(send.call_args.args[0].success)

    def check_blocked_flush(self, cache, *, locally_idle=False):
        sched = self.Scheduler(cache)
        self.assertEqual(sched.is_fully_idle(), locally_idle)
        if cache._ucm_pd_manager.decode_rooms:
            self.assertTrue(sched.is_fully_idle(for_health_check=True))
        with self.assertLogs(self.patch_module.logger, level="WARNING"):
            self.assertFalse(sched.flush_cache())
        cache.reset.assert_not_called()
        self.assertEqual(sched.flushed, 0)

    def test_flush_rejects_safely_with_live_pd_rooms(self):
        self.check_blocked_flush(
            self._make_cache(request_status={1: "failed"}, decode_rooms={1: "room"})
        )

    def test_flush_rejects_safely_with_active_prefetch(self):
        self.check_blocked_flush(self._make_cache(prefetches={"attempt": "state"}))

    def test_flush_rejects_when_peer_rank_is_blocked(self):
        cache = self._make_cache()
        cache._all_reduce_attn_groups.side_effect = lambda values, _: values.fill(0)
        self.check_blocked_flush(cache, locally_idle=True)
        cache._all_reduce_attn_groups.assert_called_once()

    def test_flush_succeeds_when_all_ranks_clear(self):
        cache = self._make_cache()
        sched = self.Scheduler(cache)
        self.assertTrue(sched.is_fully_idle())
        self.assertTrue(sched.flush_cache())
        cache._all_reduce_attn_groups.assert_called_once()
        cache.reset.assert_called_once()
        self.assertEqual(sched.flushed, 1)

    def test_prefetch_only_flush(self):
        cache = self._make_cache(prefetches={"r": object()})
        cache._ucm_pd_manager = None
        cache.linker._ucm_decode_cache = True
        scheduler = self.Scheduler(cache)
        self.assertFalse(scheduler.flush_cache())
        cache.reset.assert_not_called()
        cache.linker._ucm_prefetches.clear()
        self.assertTrue(scheduler.flush_cache())

    def test_offloads_drain_once_without_prefetch(self):
        cache = self._make_cache()
        cache.linker._ucm_decode_cache = True
        scheduler = NS(
            disagg_decode_prealloc_queue=NS(tree_cache=cache),
            enable_decode_hicache=False,
        )
        self.process_queue(scheduler)
        scheduler.enable_decode_hicache = True
        self.process_queue(scheduler)
        cache.check_hicache_events.assert_called_once()

    def test_non_ucm_cache_skips_collective(self):
        cache = self._make_cache()
        cache._ucm_pd_manager = None
        sched = self.Scheduler(cache)
        self.assertTrue(sched.flush_cache())
        cache._all_reduce_attn_groups.assert_not_called()
        cache.reset.assert_called_once()


if __name__ == "__main__":
    unittest.main()
