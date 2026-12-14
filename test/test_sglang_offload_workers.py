"""Single-worker dump polling, ordered publication and shutdown tests."""

import collections
import queue
import threading
import time
import types
import unittest
from concurrent.futures import Future, ThreadPoolExecutor
from functools import wraps

from common.sglang_utils import linker_module, load_source

tracker_module = load_source(
    "ucm/integration/sglang/offload_write_tracker.py",
    deque=collections.deque,
    Future=Future,
    ThreadPoolExecutor=ThreadPoolExecutor,
    wraps=wraps,
    PoolName=linker_module.PoolName,
    PoolTransfer=linker_module.PoolTransfer,
)

linker_module.deque = collections.deque
linker_module.Empty = queue.Empty
linker_module.time = time


class OffloadWorkerTest(unittest.TestCase):
    def setUp(self):
        self.complete_all = False
        self.complete = {key: threading.Event() for key in ("A", "B", "C")}
        self.submitted = {key: threading.Event() for key in self.complete}
        self.waited = {key: threading.Event() for key in self.complete}
        self.submit_fail, self.check_fail, self.wait_fail = set(), set(), set()
        self.reaped, self.checked_after_wait = set(), []
        self.events = {}
        obj = object.__new__(linker_module.UcmDirectLinker)
        obj._tp_rank, obj._closed = 0, False
        obj._offload_queue, obj._offload_results = queue.Queue(), queue.Queue()
        obj._load_queue, obj._completed_loads = queue.Queue(), queue.Queue()
        obj._load_results, obj._lookup_progress, obj._pending_loads = {}, {}, {}
        obj.layer_done_counter = types.SimpleNamespace(reset=lambda: None)
        obj._page_transfers = lambda transfers, **kwargs: transfers

        def submit(transfers, prerequisite_handle=0):
            key = transfers[0]
            if key in self.submit_fail:
                raise RuntimeError("test submit failure")
            self.events[key] = prerequisite_handle
            self.submitted[key].set()
            return [key]

        def check(key):
            if key in self.reaped:
                self.checked_after_wait.append(key)
                raise RuntimeError("task already reaped")
            if key in self.check_fail:
                raise RuntimeError("test check failure")
            return self.complete_all or self.complete[key].is_set()

        def wait(tasks):
            for key in tasks:
                self.reaped.add(key)
                self.waited[key].set()
                if key in self.wait_fail:
                    raise RuntimeError("test wait failure")

        obj.adapter = types.SimpleNamespace(
            supports_transfer_prerequisite=True,
            submit_offload=submit,
            check=check,
            wait=wait,
            close=lambda: None,
        )
        obj._load_thread = threading.Thread(target=obj._load_worker, daemon=True)
        obj._offload_thread = threading.Thread(target=obj._offload_worker, daemon=True)
        self.obj = obj
        self.addCleanup(self.stop)
        obj._load_thread.start()
        obj._offload_thread.start()

    def stop(self):
        self.complete_all = True
        closer = threading.Thread(target=self.obj.close, daemon=True)
        closer.start()
        closer.join(3)
        self.assertFalse(closer.is_alive(), "close() did not drain dump tasks")
        self.assertFalse(self.obj._offload_thread.is_alive())
        self.assertFalse(self.obj._load_thread.is_alive())
        self.assertEqual(self.obj._offload_queue.unfinished_tasks, 0)
        self.assertEqual(self.checked_after_wait, [])

    def enqueue(self, key):
        index_event = types.SimpleNamespace(synchronize=lambda: None)
        kv_event = types.SimpleNamespace(
            cuda_event=77,
            synchronize=lambda: self.fail("KV event should be forwarded to Store"),
        )
        self.obj._offload_queue.put(
            linker_module._OffloadWork([key], [index_event, kv_event])
        )

    def test_pending_tasks_do_not_block_new_submissions(self):
        self.enqueue("A")
        self.enqueue("B")
        self.assertTrue(self.submitted["B"].wait(2))
        self.assertFalse(self.waited["A"].is_set())
        self.assertFalse(self.waited["B"].is_set())
        self.assertEqual(self.events, {"A": 77, "B": 77})

    def test_reap_out_of_order_but_publish_in_submission_order(self):
        self.enqueue("A")
        self.enqueue("B")
        self.complete["B"].set()
        self.assertTrue(self.waited["B"].wait(2))
        self.assertTrue(self.obj._offload_results.empty())
        self.assertEqual(self.obj._offload_queue.unfinished_tasks, 2)
        # Different statuses make the publication order observable.
        with self.assertLogs(linker_module.logger, level="ERROR"):
            self.check_fail.add("A")
            self.assertFalse(self.obj._offload_results.get(timeout=2))
        self.assertTrue(self.obj._offload_results.get(timeout=2))
        self.assertTrue(self.waited["A"].is_set())

    def test_submit_failure_does_not_block_following_node(self):
        self.submit_fail.add("A")
        with self.assertLogs(linker_module.logger, level="ERROR"):
            self.enqueue("A")
            self.assertFalse(self.obj._offload_results.get(timeout=2))
        self.enqueue("B")
        self.complete["B"].set()
        self.assertTrue(self.obj._offload_results.get(timeout=2))

    def test_wait_failure_is_published_and_next_node_completes(self):
        self.wait_fail.add("A")
        self.complete["A"].set()
        with self.assertLogs(linker_module.logger, level="ERROR"):
            self.enqueue("A")
            self.assertFalse(self.obj._offload_results.get(timeout=2))
        self.enqueue("B")
        self.complete["B"].set()
        self.assertTrue(self.obj._offload_results.get(timeout=2))

    def test_empty_rank_result_does_not_overtake_owned_node(self):
        self.enqueue("A")
        self.obj._offload_queue.put(linker_module._OffloadWork([], []))
        self.enqueue("C")
        self.complete["C"].set()
        self.assertTrue(self.waited["C"].wait(2))
        self.assertTrue(self.obj._offload_results.empty())
        with self.assertLogs(linker_module.logger, level="ERROR"):
            self.wait_fail.add("A")
            self.complete["A"].set()
            self.assertFalse(self.obj._offload_results.get(timeout=2))
        self.assertTrue(self.obj._offload_results.get(timeout=2))
        self.assertTrue(self.obj._offload_results.get(timeout=2))

    def test_shutdown_drains_pending_nodes(self):
        self.enqueue("A")
        self.enqueue("B")
        self.assertTrue(self.submitted["B"].wait(2))
        # Cleanup completes the tasks, calls reset/close and checks both joins.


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
        self.assertTrue(
            linker.offload(
                [linker_module.PoolTransfer(linker_module.PoolName.KV, keys=["A"])]
            )
        )
        self.assertTrue(
            linker.offload(
                [linker_module.PoolTransfer(linker_module.PoolName.KV, keys=["A"])]
            )
        )
        self.assertTrue(
            linker.offload(
                [linker_module.PoolTransfer(linker_module.PoolName.KV, keys=["B"])]
            )
        )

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
        self.assertTrue(
            linker.offload(
                [linker_module.PoolTransfer(linker_module.PoolName.KV, keys=["C"])]
            )
        )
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
            [linker_module.PoolTransfer(linker_module.PoolName.KV, keys=["tail1"])]
        )
        self.assertIs(ok_future.result(timeout=2), True)
        self.assertEqual(submitted[-1], ("tail1", 99))
        self.assertEqual(waited[-1], "tail1")
        self.assertTrue(results.empty())

        # Wait failure settles to False without raising.
        linker.wait_fail.add("tail_err")
        with self.assertLogs(tracker_module.logger, level="ERROR"):
            err_future = tracker.submit_offload(
                [
                    linker_module.PoolTransfer(
                        linker_module.PoolName.KV, keys=["tail_err"]
                    )
                ]
            )
            self.assertIs(err_future.result(timeout=2), False)

        # Queued detached offload can be cancelled before it starts running.
        linker.submit_gate = threading.Event()
        first = tracker.submit_offload(
            [linker_module.PoolTransfer(linker_module.PoolName.KV, keys=["block"])]
        )
        second = tracker.submit_offload(
            [linker_module.PoolTransfer(linker_module.PoolName.KV, keys=["skip"])]
        )
        self.assertTrue(second.cancel())
        linker.submit_gate.set()
        self.assertIs(first.result(timeout=2), True)
        self.assertNotIn("skip", [k for k, _ in submitted])
        self.assertTrue(results.empty())


if __name__ == "__main__":
    unittest.main()
