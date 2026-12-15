"""Unit tests for OffloadWriteTracker FIFO tracking and detached offload submission."""

import collections
import queue
import threading
import types
import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from functools import wraps
from typing import Any

from common.sglang_utils import load_source


@dataclass
class _StubPoolTransfer:
    name: Any
    keys: Any = ()
    indices: Any = None


pool_name = types.SimpleNamespace(KV="kv", INDEXER="indexer")
tracker_module = load_source(
    "ucm/integration/sglang/offload_write_tracker.py",
    deque=collections.deque,
    Future=Future,
    ThreadPoolExecutor=ThreadPoolExecutor,
    wraps=wraps,
    PoolName=pool_name,
    PoolTransfer=_StubPoolTransfer,
)


class OffloadWriteTrackerTest(unittest.TestCase):
    def _make_linker(self):
        offload_results = queue.Queue()
        submitted = []
        waited = []
        looked_up = []

        class _StubLinker:
            def __init__(self):
                self._closed = False
                self._tp_rank = 0
                self._offload_results = offload_results
                self.wait_fail = set()
                self.submit_gate = None
                self.adapter = types.SimpleNamespace(
                    supports_transfer_prerequisite=True,
                    lookup=lambda probes, keys: (
                        looked_up.append(list(keys))
                        or ([0] if "missing" in keys else [len(keys)])
                    ),
                    submit_offload=self._submit_offload,
                    wait=self._wait,
                )

            def _submit_offload(self, transfers, prerequisite_handle=0):
                if self.submit_gate is not None:
                    self.submit_gate.wait(2)
                key = transfers[0].keys[0]
                submitted.append((key, prerequisite_handle))
                return [key]

            def _wait(self, tasks):
                waited.extend(tasks)
                for key in tasks:
                    if key in self.wait_fail:
                        raise RuntimeError("wait failed")

            def _expand(self, transfers, **kwargs):
                return transfers

            def _page_transfers(self, transfers, for_io=False):
                return transfers

            def _freeze_gc_once(self):
                pass

            def _record_transfer_events(self):
                return [types.SimpleNamespace(cuda_event=99, synchronize=lambda: None)]

            def _wait_transfer_events(self, events):
                return events[0].cuda_event

            def offload(self, transfers):
                return bool(transfers)

            def pop_completed_offload(self):
                return self._offload_results.get_nowait()

            def reset(self):
                pass

            def close(self):
                self._closed = True

        return _StubLinker(), offload_results, submitted, waited, looked_up

    def test_attach_tracks_fifo_concurrent_writers_and_committed_lookup(self):
        linker, results, _, _, looked_up = self._make_linker()
        tracker = tracker_module.OffloadWriteTracker(linker).attach()

        # Committed hit succeeds immediately; committed miss fails immediately.
        self.assertIs(tracker.wait_keys(["present"]).result(timeout=2), True)
        self.assertIs(tracker.wait_keys(["missing"]).result(timeout=2), False)
        self.assertEqual(looked_up, [["present"], ["missing"]])

        # Two concurrent writers for key "A" + one failing write for key "B".
        self.assertTrue(linker.offload([_StubPoolTransfer(pool_name.KV, keys=["A"])]))
        self.assertTrue(linker.offload([_StubPoolTransfer(pool_name.KV, keys=["A"])]))
        self.assertTrue(linker.offload([_StubPoolTransfer(pool_name.KV, keys=["B"])]))

        wait_a = tracker.wait_keys(["present", "A"])
        wait_miss_a = tracker.wait_keys(["missing", "A"])
        wait_b = tracker.wait_keys(["B"])
        self.assertFalse(wait_a.done())
        self.assertFalse(wait_miss_a.done())
        self.assertFalse(wait_b.done())

        results.put(True)
        self.assertIs(linker.pop_completed_offload(), True)
        self.assertFalse(wait_a.done())

        results.put(True)
        self.assertIs(linker.pop_completed_offload(), True)
        self.assertIs(wait_a.result(timeout=2), True)
        self.assertIs(wait_miss_a.result(timeout=2), False)

        results.put(False)
        self.assertIs(linker.pop_completed_offload(), False)
        self.assertIs(wait_b.result(timeout=2), False)

        # Reset fails any unpopped in-flight receipts.
        self.assertTrue(linker.offload([_StubPoolTransfer(pool_name.KV, keys=["C"])]))
        wait_c = tracker.wait_keys(["C"])
        linker.reset()
        self.assertIs(wait_c.result(timeout=2), False)
        linker.close()

    def test_submit_offload_isolates_fifo_handles_failure_and_cancel(self):
        linker, results, submitted, waited, _ = self._make_linker()
        tracker = tracker_module.OffloadWriteTracker(linker).attach()
        self.addCleanup(linker.close)

        # Successful detached offload does not enter PC offload results queue.
        ok_future = tracker.submit_offload(
            [_StubPoolTransfer(pool_name.KV, keys=["tail1"])]
        )
        self.assertIs(ok_future.result(timeout=2), True)
        self.assertEqual(submitted[-1], ("tail1", 99))
        self.assertEqual(waited[-1], "tail1")
        self.assertTrue(results.empty())

        # Wait failure settles to False without raising.
        linker.wait_fail.add("tail_err")
        with self.assertLogs(tracker_module.logger, level="ERROR"):
            err_future = tracker.submit_offload(
                [_StubPoolTransfer(pool_name.KV, keys=["tail_err"])]
            )
            self.assertIs(err_future.result(timeout=2), False)

        # Queued detached offload can be cancelled before it starts running.
        linker.submit_gate = threading.Event()
        first = tracker.submit_offload(
            [_StubPoolTransfer(pool_name.KV, keys=["block"])]
        )
        second = tracker.submit_offload(
            [_StubPoolTransfer(pool_name.KV, keys=["skip"])]
        )
        self.assertTrue(second.cancel())
        linker.submit_gate.set()
        self.assertIs(first.result(timeout=2), True)
        self.assertNotIn("skip", [k for k, _ in submitted])
        self.assertTrue(results.empty())

    def test_wait_keys_waits_for_submit_offload_and_handles_cancel(self):
        linker, results, _, _, looked_up = self._make_linker()
        stored = set()
        linker.adapter.lookup = lambda probes, keys: (
            looked_up.append(list(keys))
            or ([len(keys)] if all(k in stored for k in keys) else [0])
        )
        wait_gate = threading.Event()
        orig_wait = linker._wait

        def gated_wait(tasks):
            wait_gate.wait(2)
            orig_wait(tasks)
            stored.update(tasks)

        linker.adapter.wait = gated_wait
        tracker = tracker_module.OffloadWriteTracker(linker).attach()
        self.addCleanup(linker.close)

        # While submit_offload is still blocked in adapter.wait, wait_keys waits
        # instead of immediately failing lookup, without consuming the PC FIFO.
        in_flight = tracker.submit_offload(
            [_StubPoolTransfer(pool_name.KV, keys=["K"])]
        )
        queued = tracker.submit_offload(
            [_StubPoolTransfer(pool_name.KV, keys=["K_cancel"])]
        )
        wait_k = tracker.wait_keys(["K"])
        wait_cancel = tracker.wait_keys(["K_cancel"])
        self.assertFalse(wait_k.done())
        self.assertFalse(wait_cancel.done())
        self.assertEqual(looked_up, [])

        # Cancelling the queued submit_offload resolves its waiter to False cleanly.
        self.assertTrue(queued.cancel())
        self.assertIs(wait_cancel.result(timeout=2), False)
        self.assertNotIn("K_cancel", tracker._inflight_keys)

        # Releasing adapter.wait completes both the submit_offload and wait_keys("K").
        wait_gate.set()
        self.assertIs(in_flight.result(timeout=2), True)
        self.assertIs(wait_k.result(timeout=2), True)
        self.assertNotIn("K", tracker._inflight_keys)
        self.assertTrue(results.empty())


if __name__ == "__main__":
    unittest.main()
