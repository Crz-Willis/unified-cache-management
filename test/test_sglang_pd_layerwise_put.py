"""Unit tests for UcmLayerWiseLinker PD chunk prebinding and per-layer callbacks."""

import threading
import types
import unittest
from concurrent.futures import Future
from dataclasses import dataclass, replace
from typing import Any
from unittest.mock import patch

import numpy as np
from common.sglang_utils import linker_module


@dataclass
class PoolTransfer:
    name: Any
    device_indices: Any = None
    host_indices: Any = None
    keys: Any = ()


PoolName = types.SimpleNamespace(KV="kv", INDEXER="indexer")


class PdLayerwisePutTest(unittest.TestCase):
    def setUp(self):
        for name, value in (
            ("Future", Future),
            ("replace", replace),
            ("torch", types.SimpleNamespace(cat=np.concatenate)),
        ):
            p = patch.object(linker_module, name, value, create=True)
            p.start()
            self.addCleanup(p.stop)

    def _make_linker(self, save_layers=(0, 1, 2)):
        obj = object.__new__(linker_module.UcmLayerWiseLinker)
        obj.page_size = 4
        obj._accept_saves = True
        obj._save_owner = True
        obj._save_layers = frozenset(save_layers)
        obj._save_lock = threading.Lock()
        obj.save_plans = {}
        obj._page_receipts = {}
        obj._pinned_pages = set()
        obj._deferred_free = set()
        obj.saver = linker_module.LayerwiseSaver(obj)
        obj._expand = lambda transfers, **kwargs: [
            replace(t, host_indices=t.device_indices) for t in transfers
        ]
        return obj

    def test_pd_tail_pinned_without_pc_receipt_and_grouped_callbacks(self):
        obj = self._make_linker(save_layers=(0, 1, 2))
        events = []

        def on_layers_ready(binding, layers, ok, err):
            events.append((binding.room, binding.chunk_id, list(layers), ok, err))

        full_transfer = PoolTransfer(
            PoolName.KV,
            device_indices=np.arange(0, 4, dtype=np.int64),
            keys=["k0"],
        )
        tail_transfer = PoolTransfer(
            PoolName.KV,
            device_indices=np.arange(4, 8, dtype=np.int64),
            keys=["pd_tmp_7_tail"],
        )
        binding = linker_module._PdChunkBinding(
            room=7,
            chunk_id=0,
            start_page=0,
            keys=["k0", "pd_tmp_7_tail"],
            has_tail=True,
            is_last=True,
            layer_group_size=2,
        )

        save_idx = obj.begin_layerwise_save(
            [full_transfer],
            pd_tail_transfers=[tail_transfer],
            pd_bindings=[binding],
            on_layers_ready=on_layers_ready,
        )
        self.assertEqual(save_idx, 0)
        # Full page enters _page_receipts; tail page is pinned but NOT in _page_receipts.
        self.assertEqual(set(obj._page_receipts), {0})
        self.assertEqual(obj._pinned_pages, {0, 1})
        self.assertIsNotNone(binding.completion)

        plan = obj.save_plans[save_idx]
        plan.queued_layers.update({0, 1, 2})
        plan.pending_layer_count = 3

        obj._finish_save_layer(save_idx, True, layer_id=0)
        self.assertEqual(events, [])
        obj._finish_save_layer(save_idx, True, layer_id=1)
        self.assertEqual(events, [(7, 0, [0, 1], True, None)])
        # Final owned layer flushes even when buffer size < layer_group_size.
        obj._finish_save_layer(save_idx, True, layer_id=2)
        self.assertEqual(
            events,
            [(7, 0, [0, 1], True, None), (7, 0, [2], True, None)],
        )
        obj.finish_forward(save_idx, True)
        self.assertTrue(binding.completion.done())
        self.assertTrue(binding.completion.result())

    def test_failure_notifies_once_on_layer_or_forward_error(self):
        obj = self._make_linker(save_layers=(0, 1))
        events = []
        binding = linker_module._PdChunkBinding(
            room=9, chunk_id=0, start_page=0, keys=["pd_tmp_9_tail"], has_tail=True
        )
        tail_transfer = PoolTransfer(
            PoolName.KV,
            device_indices=np.arange(8, 12, dtype=np.int64),
            keys=["pd_tmp_9_tail"],
        )
        save_idx = obj.begin_layerwise_save(
            [],
            pd_tail_transfers=[tail_transfer],
            pd_bindings=[binding],
            on_layers_ready=lambda b, ls, ok, err: events.append((b.room, ok, err)),
        )
        plan = obj.save_plans[save_idx]
        plan.queued_layers.update({0, 1})
        plan.pending_layer_count = 2

        obj._finish_save_layer(save_idx, False, layer_id=0)
        obj._finish_save_layer(save_idx, False, layer_id=1)
        obj.finish_forward(save_idx, False)

        self.assertEqual(len(events), 1)
        self.assertEqual(events[0][0], 9)
        self.assertFalse(events[0][1])
        self.assertIsInstance(events[0][2], RuntimeError)
        self.assertFalse(binding.completion.result())


if __name__ == "__main__":
    unittest.main()
