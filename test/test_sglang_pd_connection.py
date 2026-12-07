import ctypes
import threading
import unittest
from concurrent.futures import Future
from dataclasses import field
from types import SimpleNamespace

import numpy as np
from common.sglang_utils import adapter_module, linker_module, load_source

poll = SimpleNamespace(
    Failed=0, Bootstrapping=1, WaitingForInput=2, Transferring=3, Success=4
)
pd = load_source(
    "ucm/integration/sglang/patch/v0521/pd_conn.py",
    ctypes=ctypes,
    field=field,
    Future=Future,
    KVPoll=poll,
    KVArgs=object,
    CommonKVManager=object,
    CommonKVBootstrapServer=object,
    CommonKVReceiver=object,
    CommonKVSender=object,
    KVTransferDestination=SimpleNamespace(DEVICE="device"),
    PoolName=SimpleNamespace(KV="kv"),
    PoolTransfer=lambda name, **kwargs: SimpleNamespace(name=name, **kwargs),
    UnquiescedTransferError=adapter_module.UnquiescedTransferError,
)


class UcmPDTest(unittest.TestCase):
    def setUp(self):
        self.room = 1
        self.manager = object.__new__(pd.UcmKVManager)
        self.manager.prefill_rooms = {}
        self.manager.decode_rooms = {}
        self.manager.request_status = {self.room: poll.Bootstrapping}
        self.manager.req_to_decode_prefix_len = {}
        self.manager.check_status = self.manager.request_status.__getitem__
        self.manager.update_status = self.manager.request_status.__setitem__
        self.manager.record_failure = lambda room, reason: None
        self.manager.kv_args = SimpleNamespace(page_size=64)

    def test_mla_write_owner_waits_for_extra_data_subscriber(self):
        mgr, room = self.manager, self.room
        mgr.is_mla_backend = True
        mgr.attn_tp_rank = 0
        handshake = {
            "ip": "127.0.0.1",
            "port": 5000,
            "prefix": 64,
            "control": True,
            "controls": 1,
            "subscribe": True,
            "subscribers": 2,
        }
        mgr._handle_prefill(b"HANDSHAKE", room, handshake)
        mgr.accept_prefill(room)
        self.assertEqual(mgr.check_status(room), poll.Bootstrapping)
        mgr._handle_prefill(
            b"HANDSHAKE", room, dict(handshake, port=5001, control=False)
        )
        mgr.accept_prefill(room)
        self.assertEqual(mgr.check_status(room), poll.WaitingForInput)
        self.assertEqual(mgr.req_to_decode_prefix_len[room], 64)

    def test_terminal_chunk_waits_for_prior_chunk_and_gpu_completion(self):
        mgr, room = self.manager, self.room
        mgr.request_status[room] = poll.WaitingForInput
        mgr.decode_rooms[room] = pd._DecodeRoom(np.arange(128).reshape(2, 64), [], 0)
        metadata = []
        mgr._write_aux = lambda index, aux: metadata.append((index, aux))
        loads = []

        def prefetch(transfers, *, ready_events):
            future = Future()
            loads.append((transfers[0], ready_events, future))
            return future

        mgr.linker = SimpleNamespace(prefetch=prefetch)
        mgr._handle_decode(
            b"KV_DONE", room, {"chunk": 1, "start": 1, "keys": ["b"]}, [b"aux"]
        )
        loads[0][2].set_result(True)
        self.assertEqual(mgr.poll_decode(room), poll.WaitingForInput)
        mgr._handle_decode(
            b"KV_CHUNK_READY", room, {"chunk": 0, "start": 0, "keys": ["a"]}, []
        )
        self.assertEqual(mgr.poll_decode(room), poll.WaitingForInput)
        self.assertEqual(loads[0][0].device_indices[0], 64)
        self.assertEqual(metadata, [(0, [b"aux"])])
        loads[1][2].set_result(True)
        self.assertEqual(mgr.poll_decode(room), poll.Success)

    def test_abort_cancels_queued_io_but_holds_unquiesced_pages(self):
        mgr, room = self.manager, self.room
        state = mgr.decode_rooms[room] = pd._DecodeRoom(np.empty(0), [], 0)
        running, queued = Future(), Future()
        running.set_running_or_notify_cancel()
        state.chunks = {0: running, 1: queued}
        mgr.abort_decode(room, "test")
        self.assertTrue(queued.cancelled())
        self.assertFalse(mgr.is_abort_release_safe(room, 0))
        running.set_exception(pd.UnquiescedTransferError("timed out"))
        self.assertFalse(mgr.is_abort_release_safe(room, 0))

    def test_prefill_tail_unknown_io_fails_without_releasing_source(self):
        mgr, room = self.manager, self.room
        tail = Future()
        tail.set_exception(pd.UnquiescedTransferError("timed out"))
        chunk = pd._OffloadChunk(0, ["tail"], None, tail, True, 0)
        state = pd._PrefillRoom(chunks=[chunk], aborted=True)
        with self.assertRaisesRegex(pd.UnquiescedTransferError, "unsafe to release"):
            mgr.poll_prefill(room, state)
        self.assertNotEqual(mgr.check_status(room), poll.Failed)

    def test_layer_split_decode_waits_for_all_cp_ranks_before_prefetch(self):
        mgr, room = self.manager, self.room
        mgr.request_status[room] = poll.WaitingForInput
        mgr.decode_rooms[room] = pd._DecodeRoom(
            np.arange(128).reshape(2, 64), [], 0, expected_senders=2
        )
        metadata = []
        mgr._write_aux = lambda index, aux: metadata.append((index, aux))
        loads = []

        def prefetch(transfers, *, ready_events):
            future = Future()
            loads.append((transfers[0], ready_events, future))
            return future

        mgr.linker = SimpleNamespace(prefetch=prefetch)
        # CP1 finishes final chunk first without aux; prefetch must wait for CP0.
        mgr._handle_decode(
            b"KV_DONE",
            room,
            {"chunk": 1, "start": 1, "keys": ["b"], "cp_rank": 1},
            [],
        )
        self.assertEqual(len(loads), 0)
        self.assertEqual(metadata, [])
        self.assertEqual(mgr.poll_decode(room), poll.WaitingForInput)

        # CP0 finishes final chunk with aux; chunk 1 now dispatches exactly once.
        mgr._handle_decode(
            b"KV_DONE",
            room,
            {"chunk": 1, "start": 1, "keys": ["b"], "cp_rank": 0},
            [b"aux"],
        )
        self.assertEqual(len(loads), 1)
        self.assertEqual(metadata, [(0, [b"aux"])])
        loads[0][2].set_result(True)
        self.assertEqual(mgr.poll_decode(room), poll.WaitingForInput)

        # Chunk 0 also waits for both CP ranks before prefetching.
        mgr._handle_decode(
            b"KV_CHUNK_READY",
            room,
            {"chunk": 0, "start": 0, "keys": ["a"], "cp_rank": 0},
            [],
        )
        self.assertEqual(len(loads), 1)
        mgr._handle_decode(
            b"KV_CHUNK_READY",
            room,
            {"chunk": 0, "start": 0, "keys": ["a"], "cp_rank": 1},
            [],
        )
        self.assertEqual(len(loads), 2)
        loads[1][2].set_result(True)
        self.assertEqual(mgr.poll_decode(room), poll.Success)

    def test_layer_split_decode_rejects_inconsistent_chunk_metadata(self):
        mgr, room = self.manager, self.room
        mgr.request_status[room] = poll.WaitingForInput
        mgr.decode_rooms[room] = pd._DecodeRoom(
            np.arange(128).reshape(2, 64), [], 0, expected_senders=2
        )
        mgr._handle_decode(
            b"KV_CHUNK_READY",
            room,
            {"chunk": 0, "start": 0, "keys": ["a"], "cp_rank": 0},
            [],
        )
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            mgr._handle_decode(
                b"KV_CHUNK_READY",
                room,
                {"chunk": 0, "start": 0, "keys": ["x"], "cp_rank": 1},
                [],
            )

    def test_layer_split_prefill_only_cp0_sends_aux_and_includes_cp_rank(self):
        buf = (ctypes.c_char * 4)(*b"meta")
        for cp_rank, expected_aux in ((0, [b"meta"]), (1, [])):
            mgr = object.__new__(pd.UcmKVManager)
            mgr.request_status = {self.room: poll.Transferring}
            mgr.check_status = mgr.request_status.__getitem__
            mgr.update_status = mgr.request_status.__setitem__
            mgr.is_dsa_layer_split = True
            mgr.attn_cp_rank = cp_rank
            mgr._aux_rows = lambda index: [(ctypes.addressof(buf), 4)]
            sent = []
            mgr._send = lambda peer, kind, room, payload, aux=(): sent.append(
                (peer, kind, room, payload, aux)
            )
            done = Future()
            done.set_result(True)
            chunk = pd._OffloadChunk(0, ["k0"], done, None, True, 0)
            state = pd._PrefillRoom(
                subscribers={("127.0.0.1", 6000)},
                chunks=[chunk],
            )
            self.assertEqual(mgr.poll_prefill(self.room, state), poll.Success)
            self.assertEqual(len(sent), 1)
            self.assertEqual(sent[0][1], b"KV_DONE")
            self.assertEqual(sent[0][3]["cp_rank"], cp_rank)
            self.assertEqual(sent[0][4], expected_aux)

    def test_layerwise_linker_wait_pc_keys_waits_for_receipts_and_empty_shard(self):
        linker = object.__new__(linker_module.UcmLayerWiseLinker)
        linker._pc_lock = threading.Lock()
        linker._inflight_pc_keys = {}
        receipt = Future()
        linker._page_receipts = {"k0": {1: receipt}}
        linker._owned_layers = (0, 1)
        lookup_calls = []
        linker._expand = lambda transfers: transfers
        linker._page_transfers = lambda transfers, **kwargs: transfers
        linker.adapter = SimpleNamespace(
            lookup=lambda probes, keys: lookup_calls.append(list(keys)) or [len(keys)]
        )

        wait_future = linker.wait_pc_keys(["k0"])
        self.assertFalse(wait_future.done())
        self.assertEqual(lookup_calls, [])
        receipt.set_result(True)
        self.assertTrue(wait_future.done())
        self.assertTrue(wait_future.result())

        # Empty-shard CP ranks resolve immediately without invoking lookup.
        linker._owned_layers = ()
        empty_future = linker.wait_pc_keys(["missing"])
        self.assertTrue(empty_future.done())
        self.assertTrue(empty_future.result())
        self.assertEqual(lookup_calls, [])
