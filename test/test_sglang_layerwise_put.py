"""Exercise the layerwise PUT pipeline with CPU test doubles."""

import os
import sys
from collections import deque
from concurrent.futures import Future
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import wraps
from queue import Empty, Queue
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
from common.sglang_utils import adapter_module, linker_module, load_source

patch_module = load_source(
    "ucm/integration/sglang/patch/v0520/layerwise_put_patch.py",
    ContextVar=ContextVar,
    wraps=wraps,
)


@dataclass
class Transfer:
    name: str
    keys: list[str]
    device_indices: np.ndarray
    host_indices: np.ndarray | None = None


def kv(keys, first_page):
    return Transfer(
        "kv", list(keys), np.arange(first_page * 4, (first_page + len(keys)) * 4)
    )


@pytest.fixture
def pipeline():
    owner = SimpleNamespace(rank=0)
    gate = Event()
    submitted, waited, ordinary_dumps, freed = Queue(), [], [], []
    ready_events = Queue()
    fail_layers = set()

    def init(linker):
        linker.page_size = 4
        linker._tp_rank, linker._dump_ranks = owner.rank, (0,)
        linker._bundles = [SimpleNamespace(layers=(0, 1))]
        linker._closed = False
        linker._load_queue, linker._completed_loads = Queue(), Queue()
        linker._pending_loads, linker._lookup_progress, linker._load_results = (
            {},
            {},
            {},
        )
        linker._offload_queue, linker._offload_results = Queue(), Queue()
        linker.layer_done_counter = Mock()
        linker._expand = lambda transfers, **kwargs: [
            replace(item, host_indices=item.device_indices) for item in transfers
        ]
        linker._page_transfers = lambda transfers, **kwargs: tuple(transfers[0].keys)
        linker._partition_offload = lambda transfers: (
            transfers if owner.rank == 0 else []
        )
        linker._freeze_gc_once = lambda: None
        linker._record_transfer_events = lambda: [
            SimpleNamespace(synchronize=lambda: None)
        ]
        linker.release_source_pages = freed.extend

    def submit(prepared, layer, prerequisite_handle):
        task = (prepared[layer], layer)
        submitted.put(task)
        return [task], RuntimeError("partial submit") if layer in fail_layers else None

    def wait(tasks):
        for task in tasks:
            assert gate.wait(3)
            waited.append(task)

    with (
        patch.multiple(
            linker_module,
            create=True,
            Queue=Queue,
            Empty=Empty,
            deque=deque,
            Future=Future,
            os=os,
            PoolName=SimpleNamespace(KV="kv"),
            torch=SimpleNamespace(cat=np.concatenate),
            device_module=SimpleNamespace(Event=lambda: ready_events.get_nowait()),
        ),
        patch.object(linker_module.UcmDirectLinker, "__init__", init),
    ):
        linkers = []

        def start(rank=0, *, native=True):
            owner.rank = rank
            linker = linker_module.UcmLayerWiseLinker()
            prepare = Mock(side_effect=lambda keys: {0: keys, 1: keys})
            linker.adapter = SimpleNamespace(
                supports_transfer_prerequisite=native,
                prepare_offload=prepare,
                submit_prepared_offload_layer=submit,
                wait=wait,
                submit_offload=lambda keys, **_: ordinary_dumps.append(keys) or [],
                check=lambda _: True,
                close=Mock(),
            )
            linker._load_thread = Thread(target=linker._load_worker, daemon=True)
            linker._offload_thread = Thread(target=linker._offload_worker, daemon=True)
            linker._load_thread.start()
            linker._offload_thread.start()
            linkers.append(linker)
            return linker

        yield SimpleNamespace(
            start=start,
            gate=gate,
            submitted=submitted,
            waited=waited,
            ready_events=ready_events,
            fail_layers=fail_layers,
            ordinary=ordinary_dumps,
            freed=freed,
        )
        gate.set()
        for linker in linkers:
            closer = Thread(target=linker.close, daemon=True)
            closer.start()
            closer.join(3)
            assert not closer.is_alive()
            assert not linker.put_wait_thread.is_alive()


def queue_layers(linker, pipeline, index, *layers, event=None):
    for _ in layers:
        pipeline.ready_events.put(
            event
            or SimpleNamespace(cuda_event=1, record=lambda: None, query=lambda: True)
        )
    linker.saver.consumer_index = index
    for layer in layers:
        linker.saver.save_layer(layer)
    linker.saver.consumer_index = -1


def test_wait_thread_does_not_block_submissions_and_releases_sources(pipeline):
    linker = pipeline.start(native=False)
    ready, waiting = Event(), Event()
    wait = linker.adapter.wait

    def wait_for_tasks(tasks):
        waiting.set()
        wait(tasks)

    linker.adapter.wait = wait_for_tasks
    first = linker.begin_layerwise_save([kv("a", 1)])
    assert linker.offload([kv("a", 1)])
    queue_layers(
        linker,
        pipeline,
        first,
        0,
        event=SimpleNamespace(record=lambda: None, query=ready.is_set),
    )
    queue_layers(linker, pipeline, first, 1)
    try:
        assert pipeline.submitted.get(timeout=2) == (("a",), 1)
        assert waiting.wait(2)
    finally:
        ready.set()
    assert pipeline.submitted.get(timeout=2) == (("a",), 0)
    linker.finish_forward(first, True)
    second = linker.begin_layerwise_save([kv("c", 3)])
    queue_layers(linker, pipeline, second, 0, 1)
    linker.finish_forward(second, True)

    assert [pipeline.submitted.get(timeout=2) for _ in range(2)] == [
        (("c",), 0),
        (("c",), 1),
    ]
    assert pipeline.waited == []
    assert linker.filter_free_pages([1, 99]) == [99]
    assert linker.num_completed_saves() == 0
    assert linker._offload_results.empty()

    pipeline.gate.set()
    assert linker._offload_results.get(timeout=2) is True
    assert pipeline.ordinary == []
    assert linker.offload([kv("b", 2)])
    assert linker._offload_results.get(timeout=2) is True
    assert pipeline.ordinary == [("b",)]
    assert linker.save_plans[second].completion.result(timeout=2) is True
    assert linker.take_completed_saves(2) == [True, True]
    linker.commit_completed_saves(2)
    assert pipeline.freed == [1]
    assert not linker.get_layerwise_receipts(["a"])
    assert linker.get_layerwise_receipts(["c"])
    assert linker.adapter.prepare_offload.call_count == 2


def test_mixed_node_rejects_offload_without_dumping_missing_pages(pipeline):
    linker = pipeline.start()
    index = linker.begin_layerwise_save([kv(["covered"], 2)])
    mixed = [kv(["left", "covered", "right"], 1)]
    assert linker.offload(mixed) is False

    queue_layers(linker, pipeline, index, 0, 1)
    linker.finish_forward(index, True)
    pipeline.gate.set()
    assert linker.save_plans[index].completion.result(timeout=2) is True
    assert linker.offload(mixed) is False
    linker._offload_queue.join()
    assert pipeline.ordinary == []
    assert linker.num_completed_offloads() == 0


@pytest.mark.parametrize("timing_enabled", [False, True])
def test_put_timing_logs_once_per_batch(pipeline, monkeypatch, caplog, timing_enabled):
    monkeypatch.setenv("UCM_LAYERWISE_PUT_TIMING", "1" if timing_enabled else "0")
    caplog.set_level("INFO", logger=linker_module.logger.name)
    linker = pipeline.start()
    index = linker.begin_layerwise_save([kv("ab", 1)])
    queue_layers(linker, pipeline, index, 0, 1)
    linker.finish_forward(index, True)
    pipeline.gate.set()
    assert linker.save_plans[index].completion.result(timeout=2) is True
    linker.put_wait_queue.join()

    records = [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("[LayerwisePutTiming]")
    ]
    assert len(records) == int(timing_enabled)
    if timing_enabled:
        assert "pages=2 queued_layers=2 submitted_layers=2 success=True" in records[0]
        assert "address_build_ms_sum=" in records[0]
        assert "enqueue_to_submit_ms_max=" in records[0]


def test_partial_submit_waits_and_fails_the_whole_node(pipeline):
    linker = pipeline.start()
    pipeline.fail_layers.add(1)
    index = linker.begin_layerwise_save([kv("a", 1)])
    assert linker.offload([kv("a", 1)])
    queue_layers(linker, pipeline, index, 0, 1)
    linker.finish_forward(index, True)
    assert [pipeline.submitted.get(timeout=2) for _ in range(2)] == [
        (("a",), 0),
        (("a",), 1),
    ]
    assert linker._offload_results.empty()
    pipeline.gate.set()
    assert linker._offload_results.get(timeout=2) is False
    assert pipeline.waited == [(("a",), 0), (("a",), 1)]
    assert pipeline.ordinary == []
    linker.commit_completed_saves(1)
    assert linker.offload([kv("a", 1)])
    assert linker._offload_results.get(timeout=2) is False


def test_non_owner_checks_forward_and_layers_only(pipeline):
    linker = pipeline.start(rank=1)
    index = linker.begin_layerwise_save([kv("a", 1)])
    queue_layers(linker, pipeline, index, 0, 0, 1)
    linker.finish_forward(index, True)
    assert linker.save_plans[index].completion.result(timeout=2) is True

    index = linker.begin_layerwise_save([kv("b", 2)])
    queue_layers(linker, pipeline, index, 0)
    linker.finish_forward(index, True)
    assert linker.save_plans[index].completion.result(timeout=2) is False
    assert pipeline.submitted.empty()


def test_reset_reaps_pending_layers_before_releasing_pins(pipeline):
    linker = pipeline.start()
    index = linker.begin_layerwise_save([kv("a", 1)])
    receipt = linker.save_plans[index].completion
    queue_layers(linker, pipeline, index, 0)
    assert pipeline.submitted.get(timeout=2) == (("a",), 0)
    assert linker.filter_free_pages([1]) == []
    assert linker.deferred_source_tokens() == 4
    reset = Thread(target=linker.reset, daemon=True)
    reset.start()
    assert not receipt.done()
    pipeline.gate.set()
    reset.join(2)
    assert not reset.is_alive()
    assert receipt.result(timeout=2) is False
    assert pipeline.waited == [(("a",), 0)]
    assert pipeline.freed == [1]
    assert linker.deferred_source_tokens() == 0
    assert not linker.has_saved_pages()


def test_layer_dump_preserves_store_shards_and_partial_handles():
    store = SimpleNamespace(dump_data=Mock(return_value=1))
    adapter = adapter_module.UcmDirectStoreAdapter(
        connector_name="test",
        module_path=None,
        store_config={},
        identity={},
    )
    address = np.array([[[11, 12], [13, 14]], [[21, 22], [23, 24]]], dtype=np.uint64)
    transfer = adapter_module.UcmLayerTransfer(
        "dsa",
        "kv",
        ("indexer", "kv"),
        (3, 7),
        16,
        (8, 8),
        ("a", "b"),
        address,
        ((8, 0),) * 4,
    )
    adapter._transfer_layout = lambda _: adapter_module._TransferLayout(
        (),
        store,
        2,
        {3: (0,), 7: (1,)},
    )
    adapter.submit_offload([transfer])
    ids, indexes, rows = store.dump_data.call_args.args
    assert indexes == [0, 0, 1, 1]
    lazy = replace(
        transfer, addresses=None, address_builder=lambda shard: address[shard]
    )
    prepared = adapter.prepare_offload([lazy])
    store.dump_data.side_effect = [1, RuntimeError("failed second bundle")]
    tasks, error = adapter.submit_prepared_offload_layer(
        {7: prepared[7] * 2},
        7,
    )
    assert len(tasks) == 1
    assert isinstance(error, RuntimeError)
    layer_ids, layer_indexes, layer_rows = store.dump_data.call_args_list[-2].args
    assert layer_ids == ids[2:]
    assert layer_indexes == indexes[2:]
    np.testing.assert_array_equal(layer_rows, rows[2:])

    native = SimpleNamespace(Dump=Mock(return_value=42))
    encoded_ids = np.frombuffer(b"".join(layer_ids), dtype=np.uint8)
    io = adapter_module._PreparedPipelineTransfer(native, encoded_ids, 2, int, False)
    native_item = replace(prepared[7][0], prepared_io=io)
    tasks, error = adapter.submit_prepared_offload_layer({7: [native_item]}, 7, 99)
    assert error is None and tasks[0].task == 42
    native_ids, native_indexes, native_rows, prerequisite = native.Dump.call_args.args
    assert native_ids is encoded_ids and prerequisite == 99
    np.testing.assert_array_equal(native_indexes, layer_indexes)
    np.testing.assert_array_equal(native_rows, layer_rows)


def test_scheduler_sets_index_after_resolve_and_clears_on_exception(monkeypatch):
    saver = SimpleNamespace(consumer_index=-1)
    original_resolve = Mock()

    class Worker:
        def forward_batch_generation(self, batch):
            assert patch_module._active_saver.get() is saver
            assert saver.consumer_index == batch.save_index == 7
            raise RuntimeError("forward failed")

    class Scheduler:
        is_generation = True
        enable_overlap = False
        enable_pdmux = False

        def run_batch(self, batch):
            scheduler.resolve_forward_inputs(batch, None)
            assert batch.save_index == 7
            self.worker.forward_batch_generation(batch)

    scheduler = SimpleNamespace(
        Scheduler=Scheduler, resolve_forward_inputs=original_resolve
    )

    class GraphRunner:
        def capture(self):
            pass

    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.managers",
        SimpleNamespace(
            scheduler=scheduler, tp_worker=SimpleNamespace(TpModelWorker=Worker)
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.model_executor.runner.prefill_cuda_graph_runner",
        SimpleNamespace(PrefillCudaGraphRunner=GraphRunner),
    )
    batch = SimpleNamespace(
        prefill_input_ids_cpu=object(),
        reqs=[SimpleNamespace(multimodal_inputs=object())],
        decoding_reqs=[object()],
        forward_mode=SimpleNamespace(name="MIXED"),
        spec_algorithm=SimpleNamespace(is_none=lambda: False),
    )
    linker = SimpleNamespace(
        finish_forward=Mock(), saver=saver, _tp_rank=0, _save_owner=True
    )

    def prepare(batch):
        original_resolve.assert_called_once_with(batch, None)
        assert batch.save_index == -1
        return 7

    owner = Scheduler()
    owner.worker = Worker()
    owner.worker.model_runner = SimpleNamespace(
        token_to_kv_pool=SimpleNamespace(set_mla_kv_buffer=Mock())
    )
    owner.tree_cache = SimpleNamespace(
        protected_size=lambda: 0,
        token_to_kv_pool_allocator=SimpleNamespace(_release_page_ids=Mock()),
    )
    patch_module.bind(owner.tree_cache, owner.worker, linker)
    owner.tree_cache._ucm_layerwise_put.prepare = prepare
    run_batch = Scheduler.run_batch
    patch_module._install_hooks()
    assert Scheduler.run_batch is run_batch

    with pytest.raises(RuntimeError, match="forward failed"):
        owner.run_batch(batch)
    assert batch.save_index == saver.consumer_index == -1
    assert (
        patch_module._scheduled_save.get() is patch_module._active_saver.get() is None
    )
    linker.finish_forward.assert_called_once_with(7, False)


def test_prefill_graph_uses_setter_on_replay(monkeypatch):
    actions = []
    layer = SimpleNamespace(layer_id=7)
    pool = SimpleNamespace(
        start_layer=7,
        layer_transfer_counter=SimpleNamespace(
            wait_until=lambda index: actions.append(("get", index))
        ),
        set_mla_kv_buffer=lambda layer: actions.append(("kv", layer.layer_id)),
    )
    attn_backend = SimpleNamespace(
        get_indexer_metadata=lambda layer_id, batch: actions.append(
            ("indexer", layer_id)
        )
    )
    saver = SimpleNamespace(
        save_layer=lambda layer_id: actions.append(("put", layer_id))
    )

    class Runner:
        def capture(self):
            self.run_layer()

        def execute(self, *, fail=False):
            self.run_layer()
            if fail:
                raise RuntimeError("replay failed")

        def run_layer(self):
            attn_backend.get_indexer_metadata(layer.layer_id, object())
            pool.set_mla_kv_buffer(layer)

    is_compiling = Mock(return_value=False)
    monkeypatch.setattr(
        patch_module.torch,
        "compiler",
        SimpleNamespace(is_compiling=is_compiling),
        raising=False,
    )

    runner = Runner()
    worker = SimpleNamespace(model_runner=SimpleNamespace(token_to_kv_pool=pool))
    cache = SimpleNamespace(
        protected_size=lambda: 0,
        token_to_kv_pool_allocator=SimpleNamespace(_release_page_ids=Mock()),
    )
    linker = SimpleNamespace(saver=saver, _tp_rank=0, _save_owner=True)
    original_execute = Runner.execute
    monkeypatch.setattr(patch_module, "_install_hooks", lambda: None)
    patch_module._patch_graph(Runner)
    assert Runner.execute is original_execute
    runner.capture()
    original_indexer_metadata = attn_backend.get_indexer_metadata
    patch_module.bind(cache, worker, linker)
    assert worker._ucm_layerwise_saver is saver
    assert attn_backend.get_indexer_metadata is original_indexer_metadata

    actions.clear()
    token = patch_module._active_saver.set(saver)
    try:
        runner.capture()
        assert actions == [("indexer", 7), ("kv", 7)]
        assert patch_module._active_saver.get() is saver
        actions.clear()

        is_compiling.return_value = True
        runner.execute()
        assert actions == [("indexer", 7), ("kv", 7)]
        is_compiling.return_value = False
        actions.clear()

        with pytest.raises(RuntimeError, match="replay failed"):
            runner.execute(fail=True)
        assert actions == [("indexer", 7), ("kv", 7), ("put", 7)]
        actions.clear()

        runner.run_layer()
        assert actions == [("indexer", 7), ("kv", 7), ("put", 7)]
    finally:
        patch_module._active_saver.reset(token)

    actions.clear()
    runner.execute()
    assert actions == [("indexer", 7), ("kv", 7)]
