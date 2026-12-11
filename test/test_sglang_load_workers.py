"""Layer submission, completion ordering and failure draining."""

import queue
import threading
import types
import unittest
from concurrent.futures import Future
from functools import wraps
from unittest.mock import Mock, patch

from common.sglang_utils import linker_module, load_source


class LoadWorkerTest(unittest.TestCase):
    def run_worker(
        self,
        *,
        fail_submit=None,
        fail_wait=None,
        fail_check=None,
        forward_event=False,
        supports_prerequisite=False,
        handle=42,
        prefetch=False,
        protect_prefetch_targets=False,
        unquiesced_wait=True,
        cancelled=False,
        owned_layers=None,
    ):
        events = []
        submitted = []
        reaped = set()
        obj = object.__new__(linker_module.UcmDirectLinker)
        obj.num_layers = 4
        obj._owned_layers = owned_layers
        obj._report_layer_split_failure = lambda error: events.append(
            ("fatal", str(error))
        )
        obj._tp_rank = 0
        obj._dp_rank = obj._attn_dp_rank = 0
        if protect_prefetch_targets:
            obj.configure_pd_role(is_prefill=False)
        obj._requires_load_finish = True
        obj._load_queue = queue.Queue()
        obj._load_results = {
            0: types.SimpleNamespace(
                set_result=lambda ok: events.append(("result", ok))
            )
        }
        obj._page_transfers = lambda transfers, **kwargs: transfers
        obj.layer_done_counter = types.SimpleNamespace(
            complete=lambda batch, layer: events.append(("complete", layer)),
            fail=lambda batch, error: events.append(("fail", str(error))),
            load_finished=lambda batch: None,
        )

        def submit(
            prepared,
            layer,
            prerequisite_handle=0,
            *,
            require_quiescence=False,
            on_submit_error=None,
        ):
            if prefetch:
                events.append(("submit_quiescence", require_quiescence))
            self.assertEqual(require_quiescence, prefetch and protect_prefetch_targets)
            self.assertIn(("indices_ready", None), events)
            if forward_event:
                if supports_prerequisite and handle:
                    self.assertNotIn(("forward_done", None), events)
                    self.assertEqual(prerequisite_handle, handle)
                else:
                    self.assertIn(("forward_done", None), events)
                    self.assertEqual(prerequisite_handle, 0)
            events.append(("submit", layer))
            if layer == fail_submit:
                error = RuntimeError("submit failed")
                if on_submit_error is not None:
                    on_submit_error(error)
                raise error
            submitted.append(layer)
            return [layer]

        def check(layer):
            self.assertIsNone(owned_layers, "split GET must use Wait without Check")
            self.assertNotIn(layer, reaped)
            if layer == fail_check:
                raise RuntimeError("check failed")
            # First layer finishes while later layers are still being submitted.
            return layer == 0 and len(submitted) >= 2

        def wait(tasks):
            for layer in tasks:
                self.assertNotIn(layer, reaped)
                reaped.add(layer)
                events.append(("wait", layer))
                if layer == fail_wait:
                    raise RuntimeError("wait failed")

        def wait_until_quiescent(tasks):
            events.append(("strict_wait", len(tasks)))
            try:
                wait(tasks)
            except RuntimeError as error:
                if unquiesced_wait:
                    raise linker_module.UnquiescedTransferError(str(error)) from error
                raise

        obj.adapter = types.SimpleNamespace(
            supports_transfer_prerequisite=supports_prerequisite,
            prepare_load=lambda transfers: transfers,
            submit_prepared_load_layer=submit,
            check=check,
            wait=wait,
            wait_until_quiescent=wait_until_quiescent,
        )
        ready_events = [
            types.SimpleNamespace(
                synchronize=lambda: events.append(("indices_ready", None))
            )
        ]
        if forward_event:
            ready_events.append(
                types.SimpleNamespace(
                    cuda_event=handle,
                    synchronize=lambda: events.append(("forward_done", None)),
                )
            )
        if prefetch:
            future = Future()

            def record_result(completed):
                if completed.cancelled():
                    events.append(("result", "cancelled"))
                elif completed.exception() is not None:
                    events.append(("error", completed.exception()))
                else:
                    events.append(("result", completed.result()))

            future.add_done_callback(record_result)
            if cancelled:
                future.cancel()
            obj._load_queue.put(
                linker_module._PrefetchLoad([object()], ready_events, future)
            )
        else:
            obj._load_queue.put((0, {"req": [object()]}, ready_events))
        obj._load_queue.put(None)
        obj._load_worker()
        self.assertEqual(obj._load_queue.unfinished_tasks, 0)
        self.assertEqual(reaped, set(submitted))
        return events

    def test_prefetch_completes_after_all_layers_without_layer_notifications(self):
        with patch.object(linker_module, "Future", Future, create=True):
            events = self.run_worker(prefetch=True)
        self.assertEqual(events[-1], ("result", True))
        self.assertEqual(len([e for e in events if e[0] == "wait"]), 4)
        self.assertFalse(any(e[0] in ("complete", "fail") for e in events))

    def test_prefetch_failures_drain_before_future_completion(self):
        for failure in ({"fail_submit": 2}, {"fail_wait": 1}, {"fail_check": 0}):
            with self.subTest(**failure):
                events = self.run_worker(prefetch=True, **failure)
                self.assertEqual(events[-1], ("result", False))
                self.assertFalse(any(e[0] in ("complete", "fail") for e in events))

    def test_pd_prefetch_preserves_unquiesced_error_during_drain(self):
        for fail_submit, layer_count in ((None, 4), (2, 2)):
            with self.subTest(fail_submit=fail_submit):
                events = self.run_worker(
                    prefetch=True,
                    protect_prefetch_targets=True,
                    fail_wait=1,
                    fail_submit=fail_submit,
                )
                self.assertIn(("submit_quiescence", True), events)
                self.assertNotIn(("submit_quiescence", False), events)
                self.assertEqual(events.count(("strict_wait", 1)), layer_count)
                label, error = events[-1]
                self.assertEqual(label, "error")
                self.assertIsInstance(error, linker_module.UnquiescedTransferError)

    def test_pd_prefetch_deterministic_wait_error_returns_false(self):
        for fail_submit, layer_count in ((None, 4), (2, 2)):
            with self.subTest(fail_submit=fail_submit):
                events = self.run_worker(
                    prefetch=True,
                    protect_prefetch_targets=True,
                    fail_wait=1,
                    fail_submit=fail_submit,
                    unquiesced_wait=False,
                )
                self.assertEqual(events.count(("strict_wait", 1)), layer_count)
                self.assertEqual(events[-1], ("result", False))

    def test_unprotected_prefetch_uses_regular_wait(self):
        events = self.run_worker(
            prefetch=True,
            protect_prefetch_targets=False,
            fail_wait=1,
        )
        self.assertIn(("submit_quiescence", False), events)
        self.assertNotIn(("submit_quiescence", True), events)
        self.assertEqual(events.count(("strict_wait", 1)), 0)
        self.assertEqual(events[-1], ("result", False))

    def test_cancelled_prefetch_never_touches_device(self):
        events = self.run_worker(prefetch=True, cancelled=True)
        self.assertEqual(events, [("result", "cancelled")])

    def test_prefetch_entry_records_dependencies_and_rejects_unavailable_worker(self):
        obj = object.__new__(linker_module.UcmDirectLinker)
        obj.num_layers = 4
        obj._closed = False
        obj._load_thread = types.SimpleNamespace(is_alive=lambda: True)
        obj._load_queue = queue.Queue()
        obj._expand = lambda transfers, **kwargs: transfers
        obj._freeze_gc_once = lambda: None
        ready = [object()]
        obj._record_transfer_events = lambda: ready
        transfers = [object()]
        with patch.object(linker_module, "Future", Future, create=True):
            future = obj.prefetch(transfers)
            task = obj._load_queue.get_nowait()
            self.assertIs(task.future, future)
            self.assertIs(task.ready_events, ready)
            self.assertIs(task.transfers, transfers)
            self.assertFalse(future.done())
            self.assertIsNone(obj.prefetch([]))
            obj._closed = True
            self.assertIsNone(obj.prefetch(transfers))
            obj._closed = False
            obj._load_thread = types.SimpleNamespace(is_alive=lambda: False)
            self.assertIsNone(obj.prefetch(transfers))
        self.assertTrue(obj._load_queue.empty())

    def test_submission_continues_and_ready_layers_publish_early(self):
        events = self.run_worker()
        self.assertLess(events.index(("submit", 1)), events.index(("wait", 0)))
        self.assertLess(events.index(("complete", 0)), events.index(("submit", 2)))
        self.assertLess(events.index(("submit", 3)), events.index(("wait", 1)))
        self.assertEqual([e[1] for e in events if e[0] == "complete"], list(range(4)))
        self.assertEqual(events[-1], ("result", True))

    def test_failures_drain_submitted_layers(self):
        for kwargs in ({"fail_submit": 2}, {"fail_wait": 1}, {"fail_check": 0}):
            with self.subTest(**kwargs):
                events = self.run_worker(**kwargs)
                self.assertEqual(events[-1], ("result", False))
                failure = next(i for i, e in enumerate(events) if e[0] == "fail")
                self.assertTrue(
                    all(i < failure for i, e in enumerate(events) if e[0] == "wait")
                )

    def test_split_get_submits_only_owned_layers_before_waiting(self):
        events = self.run_worker(owned_layers=(2, 3))
        self.assertEqual(
            events,
            [
                ("indices_ready", None),
                ("submit", 2),
                ("submit", 3),
                ("wait", 2),
                ("complete", 2),
                ("wait", 3),
                ("complete", 3),
                ("result", True),
            ],
        )

    def test_split_get_reports_failure_before_draining_later_layers(self):
        events = self.run_worker(owned_layers=(2, 3), fail_wait=2)
        self.assertLess(
            events.index(("fatal", "wait failed")), events.index(("wait", 3))
        )
        self.assertEqual(events[-1], ("result", False))

    def test_split_owner_waits_before_broadcast_and_invalidates_old_scratch(self):
        counters = load_source(
            "ucm/integration/sglang/patch/v0520/layerwise_load_counter.py",
            Future=Future,
        )
        split = load_source(
            "ucm/integration/sglang/dsa_layer_split.py",
            wraps=wraps,
            LayerWiseLoadCounter=counters.LayerWiseLoadCounter,
        )
        broadcast = Mock()
        pool = types.SimpleNamespace(
            layer_num=4,
            start_layer=0,
            remote_kv_layer_id=2,
            index_key_cache=types.SimpleNamespace(remote_layer_id=2),
            _broadcast_tensor_from_owner=broadcast,
            _finalize_pending_kv_broadcast=Mock(),
        )
        counter = split.DsaLayerSplitLoadCounter(pool, (2, 3))
        batch = counter.update_producer()
        counter.set_consumer(batch)
        self.assertIsNone(pool.remote_kv_layer_id)
        self.assertIsNone(pool.index_key_cache.remote_layer_id)
        pool._finalize_pending_kv_broadcast.assert_called_once_with(
            set_remote_layer_id=False
        )
        with patch.object(
            counter.futures[batch][2], "result", side_effect=RuntimeError("not ready")
        ):
            with self.assertRaisesRegex(RuntimeError, "not ready"):
                pool._broadcast_tensor_from_owner("kv", 2)
        broadcast.assert_not_called()
        counter.complete(batch, 2)
        pool._broadcast_tensor_from_owner("kv", 2)
        broadcast.assert_called_once_with("kv", 2)
        counter.release_consumer(batch)
        self.assertIn(batch, counter.futures)
        counter.complete(batch, 3)
        counter.load_finished(batch)
        self.assertNotIn(batch, counter.futures)

    def test_forward_event_is_passed_to_every_layer(self):
        events = self.run_worker(forward_event=True, supports_prerequisite=True)
        self.assertEqual(events[-1], ("result", True))

    def test_forward_event_falls_back_to_cpu_wait(self):
        for supports, handle in ((False, 42), (True, 0)):
            with self.subTest(supports=supports, handle=handle):
                events = self.run_worker(
                    forward_event=True,
                    supports_prerequisite=supports,
                    handle=handle,
                )
                self.assertLess(
                    events.index(("indices_ready", None)),
                    events.index(("forward_done", None)),
                )
                self.assertEqual(events[-1], ("result", True))

    def test_start_records_indices_and_forward_on_their_streams(self):
        records = []
        forward_stream = object()

        def event():
            index = len(records)
            records.append(None)
            return types.SimpleNamespace(
                record=lambda stream=None: records.__setitem__(index, stream)
            )

        obj = object.__new__(linker_module.UcmDirectLinker)
        obj._pending_loads = {"req": [object()]}
        obj.forward_stream = forward_stream
        obj._requires_load_finish = False
        obj._freeze_gc_once = lambda: None
        obj.layer_done_counter = types.SimpleNamespace(update_producer=lambda: 0)
        obj._load_queue = queue.Queue()
        with patch.object(
            linker_module, "device_module", types.SimpleNamespace(Event=event)
        ):
            self.assertEqual(obj.start_layer_wise_loading(), 0)
        self.assertEqual(records, [None, forward_stream])
        self.assertEqual(len(obj._load_queue.get()[2]), 2)

    def test_native_transfer_ready_is_reused_for_load_and_dump(self):
        obj = object.__new__(linker_module.UcmDirectLinker)
        ready_events = [object(), object()]
        obj.forward_stream = object()
        obj._pending_loads = {"req": [object()]}
        obj._requires_load_finish = False
        obj._freeze_gc_once = lambda: None
        obj.layer_done_counter = types.SimpleNamespace(update_producer=lambda: 0)
        obj._load_queue = queue.Queue()
        obj._offload_queue = queue.Queue()
        obj._dump_ranks = (0,)
        obj._tp_rank = 0
        obj._expand = lambda transfers, **kwargs: transfers
        streams = []

        def record_ready(linker):
            streams.append(linker.forward_stream)
            return types.SimpleNamespace(events=ready_events)

        with patch.object(
            linker_module.UcmDirectLinker,
            "record_transfer_ready",
            record_ready,
            create=True,
        ):
            obj.start_layer_wise_loading()
            self.assertTrue(obj.offload([types.SimpleNamespace(keys=("a",))]))
        self.assertIs(obj._load_queue.get()[2], ready_events)
        self.assertIs(obj._offload_queue.get().events, ready_events)
        self.assertEqual(streams, [obj.forward_stream, obj.forward_stream])

    def test_legacy_transfer_ready_without_forward_stream(self):
        obj = object.__new__(linker_module.UcmDirectLinker)
        obj.forward_stream = None
        recorded = []
        event = types.SimpleNamespace(record=lambda: recorded.append(True))
        with patch.object(
            linker_module, "device_module", types.SimpleNamespace(Event=lambda: event)
        ):
            self.assertEqual(obj._record_transfer_events(), [event])
        self.assertEqual(recorded, [True])


class LayerwiseLoadSessionTest(unittest.TestCase):
    def _make_linker(self):
        obj = object.__new__(linker_module.UcmDirectLinker)
        obj.num_layers = 4
        obj._tp_rank = 0
        obj._dp_rank = obj._attn_dp_rank = 0
        obj._closed = False
        obj._gc_frozen = True
        obj._pending_loads = {}
        obj._load_results = {}
        obj._lookup_progress = {}
        obj._load_queue = queue.Queue()
        obj._offload_queue = queue.Queue()
        obj._completed_loads = queue.Queue()
        obj._offload_results = queue.Queue()
        obj._pc_lock = threading.Lock()
        obj._inflight_pc_keys = {}
        obj._load_sessions_lock = threading.Lock()
        obj._load_sessions = {}
        obj._load_wait_queue = None
        obj._load_wait_thread = None
        obj.layer_done_counter = types.SimpleNamespace(reset=lambda: None)
        obj._expand = lambda transfers, **kwargs: list(transfers)
        obj._page_transfers = lambda transfers, **kwargs: list(transfers)
        obj.configure_pd_role(is_prefill=False)
        return obj

    def test_parse_pd_layerwise_config_defaults_and_validation(self):
        parse = linker_module.UcmDirectLinker._parse_pd_layerwise_config
        with patch.dict(linker_module.os.environ, {}, clear=False):
            linker_module.os.environ.pop("UCM_PD_LAYERWISE", None)
            linker_module.os.environ.pop("UCM_PD_LAYERWISE_GRANULARITY", None)
            self.assertEqual(parse(None), ("none", 1))
            self.assertEqual(
                parse({"pd_layerwise_mode": "pipeline", "pd_layerwise_granularity": 4}),
                ("pipeline", 4),
            )
            with self.assertRaises(ValueError):
                parse({"pd_layerwise_mode": "unknown"})
            with self.assertRaises(ValueError):
                parse({"pd_layerwise_granularity": 0})
        with patch.dict(
            linker_module.os.environ,
            {"UCM_PD_LAYERWISE": "1", "UCM_PD_LAYERWISE_GRANULARITY": "2"},
        ):
            self.assertEqual(parse(None), ("pipeline", 2))

    def test_session_reuses_prepare_and_overlaps_submit_with_wait(self):
        obj = self._make_linker()
        prepare_calls = []
        sync_calls = []
        submitted = []
        layer0_waiting = threading.Event()
        release_layer0 = threading.Event()
        layer1_submitted = threading.Event()

        def prepare_load(transfers):
            prepare_calls.append(len(transfers))
            return {"prepared": True}

        def submit(prepared, layer, prerequisite_handle=0, *, require_quiescence=False):
            self.assertEqual(prepared, {"prepared": True})
            self.assertTrue(require_quiescence)
            submitted.append(layer)
            if layer == 1:
                layer1_submitted.set()
            return [layer]

        def wait_until_quiescent(tasks):
            for layer in tasks:
                if layer == 0:
                    layer0_waiting.set()
                    self.assertTrue(release_layer0.wait(2))

        obj.adapter = types.SimpleNamespace(
            supports_transfer_prerequisite=False,
            prepare_load=prepare_load,
            submit_prepared_load_layer=submit,
            wait_until_quiescent=wait_until_quiescent,
            wait=wait_until_quiescent,
            close=lambda: None,
        )
        obj._load_thread = threading.Thread(target=obj._load_worker, daemon=True)
        obj._offload_thread = threading.Thread(target=obj._offload_worker, daemon=True)
        obj._load_thread.start()
        obj._offload_thread.start()
        self.addCleanup(obj.close)

        # Wait thread is created lazily only when a session opens.
        self.assertIsNone(obj._load_wait_thread)
        ready_event = types.SimpleNamespace(synchronize=lambda: sync_calls.append(1))
        self.assertTrue(
            obj.open_layerwise_load("s1", [object()], ready_events=[ready_event])
        )
        self.assertIsNotNone(obj._load_wait_thread)
        self.assertTrue(obj._load_wait_thread.is_alive())

        f0 = obj.submit_layerwise_load("s1", [0])
        self.assertTrue(layer0_waiting.wait(2))

        # Layer 1 submits while layer 0 is still blocked inside wait_until_quiescent.
        f12 = obj.submit_layerwise_load("s1", [1, 2])
        self.assertTrue(layer1_submitted.wait(2))
        release_layer0.set()

        self.assertTrue(f0.result(timeout=2))
        self.assertTrue(f12.result(timeout=2))
        self.assertEqual(prepare_calls, [1])
        self.assertEqual(sync_calls, [1])
        self.assertEqual(submitted, [0, 1, 2])
        obj.close_layerwise_load("s1")
        self.assertIsNone(obj.submit_layerwise_load("s1", [3]))

    def test_session_propagates_unquiesced_and_cancels_on_abort(self):
        obj = self._make_linker()
        block_layer0 = threading.Event()
        layer0_started = threading.Event()
        submitted = []

        def submit(prepared, layer, prerequisite_handle=0, *, require_quiescence=False):
            submitted.append(layer)
            if layer == 0:
                layer0_started.set()
                block_layer0.wait(2)
            return [layer]

        def wait_until_quiescent(tasks):
            if 0 in tasks:
                raise linker_module.UnquiescedTransferError("stuck read")

        obj.adapter = types.SimpleNamespace(
            supports_transfer_prerequisite=False,
            prepare_load=lambda transfers: {"ok": True},
            submit_prepared_load_layer=submit,
            wait_until_quiescent=wait_until_quiescent,
            wait=wait_until_quiescent,
            close=lambda: None,
        )
        obj._load_thread = threading.Thread(target=obj._load_worker, daemon=True)
        obj._offload_thread = threading.Thread(target=obj._offload_worker, daemon=True)
        obj._load_thread.start()
        obj._offload_thread.start()
        self.addCleanup(obj.close)

        ready = types.SimpleNamespace(synchronize=lambda: None)
        self.assertTrue(obj.open_layerwise_load("s2", [object()], ready_events=[ready]))
        f0 = obj.submit_layerwise_load("s2", [0])
        self.assertTrue(layer0_started.wait(2))
        f1 = obj.submit_layerwise_load("s2", [1])
        obj.close_layerwise_load("s2", cancel_pending=True)
        self.assertTrue(f1.cancelled())
        block_layer0.set()
        with self.assertRaises(linker_module.UnquiescedTransferError):
            f0.result(timeout=2)
        self.assertEqual(submitted, [0])
