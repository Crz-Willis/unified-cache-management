"""Unit tests for standalone LayerwiseLoadSessionManager."""

import os
import threading
import types
import unittest
from concurrent.futures import Future
from dataclasses import field
from functools import wraps
from queue import Queue
from unittest.mock import patch

from common.sglang_utils import load_source

session_module = load_source(
    "ucm/integration/sglang/layerwise_load_session.py",
    Future=Future,
    Queue=Queue,
    field=field,
    os=os,
    wraps=wraps,
)


class LayerwiseLoadSessionTest(unittest.TestCase):
    def _make_linker(self):
        return types.SimpleNamespace(
            num_layers=4,
            _tp_rank=0,
            _dp_rank=0,
            _attn_dp_rank=0,
            _closed=False,
            _expand=lambda transfers, **kwargs: list(transfers),
            _page_transfers=lambda transfers, **kwargs: list(transfers),
            _freeze_gc_once=lambda: None,
            _record_transfer_events=lambda: [],
            _wait_transfer_events=lambda events: (
                [ev.synchronize() for ev in events],
                0,
            )[1],
            reset=lambda: None,
            close=lambda: None,
        )

    def test_parse_pd_layerwise_config_defaults_and_validation(self):
        parse = session_module.parse_pd_layerwise_config
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("UCM_PD_LAYERWISE", None)
            os.environ.pop("UCM_PD_LAYERWISE_GRANULARITY", None)
            self.assertEqual(parse(None), ("none", 1))
            self.assertEqual(
                parse({"pd_layerwise_mode": "pipeline", "pd_layerwise_granularity": 4}),
                ("pipeline", 4),
            )
            with self.assertRaises(ValueError):
                parse({"pd_layerwise_mode": "unknown"})
            with self.assertRaises(ValueError):
                parse({"pd_layerwise_granularity": 0})
            with self.assertRaises(ValueError):
                parse({"pd_layerwise_granularity": True})
        with patch.dict(
            os.environ,
            {"UCM_PD_LAYERWISE": "1", "UCM_PD_LAYERWISE_GRANULARITY": "2"},
        ):
            self.assertEqual(parse(None), ("pipeline", 2))

    def test_session_reuses_prepare_and_overlaps_submit_with_wait(self):
        linker = self._make_linker()
        prepare_calls = []
        sync_calls = []
        submitted = []
        layer0_waiting = threading.Event()
        release_layer0 = threading.Event()
        layer1_submitted = threading.Event()

        def prepare_load(transfers):
            prepare_calls.append(len(transfers))
            return {"prepared": True}

        def submit(prepared, layer, prerequisite_handle=0):
            self.assertEqual(prepared, {"prepared": True})
            submitted.append(layer)
            if layer == 1:
                layer1_submitted.set()
            return [layer]

        def wait(tasks):
            for layer in tasks:
                if layer == 0:
                    layer0_waiting.set()
                    self.assertTrue(release_layer0.wait(2))

        linker.adapter = types.SimpleNamespace(
            prepare_load=prepare_load,
            submit_prepared_load_layer=submit,
            wait=wait,
        )
        mgr = session_module.LayerwiseLoadSessionManager(linker).attach()
        self.addCleanup(linker.close)

        # Workers are created lazily only when a session opens.
        self.assertIsNone(mgr._submit_thread)
        self.assertIsNone(mgr._wait_thread)
        ready_event = types.SimpleNamespace(synchronize=lambda: sync_calls.append(1))
        self.assertTrue(mgr.open("s1", [object()], ready_events=[ready_event]))
        self.assertTrue(mgr._submit_thread.is_alive())
        self.assertTrue(mgr._wait_thread.is_alive())

        f0 = mgr.submit("s1", [0])
        self.assertTrue(layer0_waiting.wait(2))

        # Layer 1 submits while layer 0 is still blocked inside adapter.wait().
        f12 = mgr.submit("s1", [1, 2])
        self.assertTrue(layer1_submitted.wait(2))
        release_layer0.set()

        self.assertTrue(f0.result(timeout=2))
        self.assertTrue(f12.result(timeout=2))
        self.assertEqual(prepare_calls, [1])
        self.assertEqual(sync_calls, [1])
        self.assertEqual(submitted, [0, 1, 2])
        mgr.close_session("s1")
        self.assertIsNone(mgr.submit("s1", [3]))

    def test_session_reports_wait_failure_and_cancels_on_abort(self):
        linker = self._make_linker()
        block_layer0 = threading.Event()
        layer0_started = threading.Event()
        submitted = []

        def submit(prepared, layer, prerequisite_handle=0):
            submitted.append(layer)
            if layer == 0:
                layer0_started.set()
                block_layer0.wait(2)
            return [layer]

        def wait(tasks):
            if 0 in tasks:
                raise RuntimeError("read failed")

        linker.adapter = types.SimpleNamespace(
            prepare_load=lambda transfers: {"ok": True},
            submit_prepared_load_layer=submit,
            wait=wait,
        )
        mgr = session_module.LayerwiseLoadSessionManager(linker)
        self.addCleanup(mgr.close)

        ready = types.SimpleNamespace(synchronize=lambda: None)
        self.assertTrue(mgr.open("s2", [object()], ready_events=[ready]))
        f0 = mgr.submit("s2", [0])
        self.assertTrue(layer0_started.wait(2))
        f1 = mgr.submit("s2", [1])
        mgr.close_session("s2", cancel_pending=True)
        self.assertTrue(f1.cancelled())
        block_layer0.set()
        self.assertFalse(f0.result(timeout=2))
        self.assertEqual(submitted, [0])

    def test_submit_failure_drains_already_submitted_layers(self):
        linker = self._make_linker()
        drained = []

        def submit(prepared, layer, prerequisite_handle=0):
            if layer == 1:
                raise RuntimeError("submit failed")
            return [f"task-{layer}"]

        linker.adapter = types.SimpleNamespace(
            prepare_load=lambda transfers: {"ok": True},
            submit_prepared_load_layer=submit,
            wait=lambda tasks: drained.extend(tasks),
        )
        mgr = session_module.LayerwiseLoadSessionManager(linker)
        self.addCleanup(mgr.close)

        self.assertTrue(mgr.open("s3", [object()], ready_events=[]))
        fut = mgr.submit("s3", [0, 1])
        self.assertFalse(fut.result(timeout=2))
        self.assertEqual(drained, ["task-0"])
        with self.assertRaises(ValueError):
            mgr.submit("s3", [99])
        with self.assertRaises(ValueError):
            mgr.open("s3", [object()], ready_events=[])


if __name__ == "__main__":
    unittest.main()
