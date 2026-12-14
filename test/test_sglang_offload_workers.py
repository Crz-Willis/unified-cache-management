"""Single-worker dump polling, ordered publication and shutdown tests."""

import collections
import queue
import threading
import time
import types
import unittest
from concurrent.futures import Future

from common.sglang_utils import linker_module, load_source

tracker_module = load_source(
    "ucm/integration/sglang/offload_write_tracker.py",
    Future=Future,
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
        obj._offload_observer = None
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

    def test_tail_result_does_not_enter_pc_completion_queue(self):
        tail = Future()
        self.obj._offload_queue.put(
            linker_module._OffloadWork(
                ["A"], [types.SimpleNamespace(synchronize=lambda: None)], tail
            )
        )
        self.complete["A"].set()
        self.assertTrue(tail.result(timeout=2))
        self.assertTrue(self.obj._offload_results.empty())

    def test_tail_check_and_wait_failures_settle_false_and_reap_handles(self):
        self.check_fail.update(("A", "B"))
        self.wait_fail.add("B")
        index_event = types.SimpleNamespace(synchronize=lambda: None)
        first, second = Future(), Future()
        with self.assertLogs(linker_module.logger, level="ERROR"):
            self.obj._offload_queue.put(
                linker_module._OffloadWork(["A"], [index_event], first)
            )
            self.obj._offload_queue.put(
                linker_module._OffloadWork(["B"], [index_event], second)
            )
            self.assertIs(first.result(timeout=2), False)
            self.assertIs(second.result(timeout=2), False)
        self.assertTrue(self.waited["A"].is_set())
        self.assertTrue(self.waited["B"].is_set())
        self.assertTrue(self.obj._offload_results.empty())

    def test_cancelled_tail_is_never_submitted(self):
        tail = Future()
        tail.cancel()
        self.obj._offload_queue.put(linker_module._OffloadWork(["A"], [], tail))
        self.enqueue("B")
        self.assertTrue(self.submitted["B"].wait(2))
        self.assertFalse(self.submitted["A"].is_set())
        self.assertTrue(self.obj._offload_results.empty())

    def test_offload_observer_receives_success_and_failure_callbacks(self):
        done_events = []

        class _Observer:
            def on_enqueue(self, transfers):
                return tuple(transfers)

            def on_done(self, token, success):
                done_events.append((token, success))

            def on_worker_exit(self):
                pass

        self.obj.set_offload_observer(_Observer())
        self.wait_fail.add("B")
        index_event = types.SimpleNamespace(synchronize=lambda: None)
        self.obj._offload_queue.put(
            linker_module._OffloadWork(["A"], [index_event], observer_token=("A",))
        )
        self.obj._offload_queue.put(
            linker_module._OffloadWork(["B"], [index_event], observer_token=("B",))
        )
        self.complete["A"].set()
        self.complete["B"].set()
        with self.assertLogs(linker_module.logger, level="ERROR"):
            self.assertIs(self.obj._offload_results.get(timeout=2), True)
            self.assertIs(self.obj._offload_results.get(timeout=2), False)
        self.assertEqual(done_events, [(("A",), True), (("B",), False)])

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

    def test_offload_write_tracker_waits_for_inflight_concurrent_and_committed_keys(
        self,
    ):
        looked_up = []
        self.obj._expand = lambda transfers: transfers
        self.obj.adapter.lookup = lambda probes, keys: (
            looked_up.append(list(keys)) or ([0] if "missing" in keys else [len(keys)])
        )
        tracker = tracker_module.OffloadWriteTracker(self.obj)
        self.obj.set_offload_observer(tracker)

        self.assertIs(tracker.wait_keys(["present"]).result(timeout=2), True)
        self.assertIs(tracker.wait_keys(["missing"]).result(timeout=2), False)
        self.assertEqual(looked_up[-2:], [["present"], ["missing"]])

        tok1 = tracker.on_enqueue(
            [linker_module.PoolTransfer(linker_module.PoolName.KV, keys=["A"])]
        )
        tok2 = tracker.on_enqueue(
            [linker_module.PoolTransfer(linker_module.PoolName.KV, keys=["A"])]
        )
        wait_ok = tracker.wait_keys(["present", "A"])
        wait_miss = tracker.wait_keys(["missing", "A"])
        self.assertFalse(wait_ok.done())
        self.assertFalse(wait_miss.done())

        index_event = types.SimpleNamespace(synchronize=lambda: None)
        self.obj._offload_queue.put(
            linker_module._OffloadWork(["A"], [index_event], observer_token=tok1)
        )
        self.obj._offload_queue.put(
            linker_module._OffloadWork(["B"], [index_event], observer_token=tok2)
        )
        self.complete["A"].set()
        self.assertIs(self.obj._offload_results.get(timeout=2), True)
        self.assertFalse(wait_ok.done())
        self.complete["B"].set()
        self.assertIs(self.obj._offload_results.get(timeout=2), True)
        self.assertIs(wait_ok.result(timeout=2), True)
        self.assertIs(wait_miss.result(timeout=2), False)

        tok3 = tracker.on_enqueue(
            [linker_module.PoolTransfer(linker_module.PoolName.KV, keys=["C"])]
        )
        self.assertIsNotNone(tok3)
        wait_exit = tracker.wait_keys(["C"])
        tracker.on_worker_exit()
        self.assertIs(wait_exit.result(timeout=2), False)


if __name__ == "__main__":
    unittest.main()
