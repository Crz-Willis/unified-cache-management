"""Device-pool and layer-ready hooks for UCM's DSA layer split."""

from functools import wraps

from sglang.srt.mem_cache.hicache_storage import PoolName

from ucm.integration.sglang.patch.v0520.layerwise_load_counter import (
    LayerWiseLoadCounter,
)


def build_device_pool_group(pool, page_size, layers):
    from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import (
        DevicePoolEntry,
        DevicePoolGroup,
    )

    if pool.page_size != page_size:
        raise ValueError("DSA KV page size must match the tree page size.")
    mapping = {layer: index for index, layer in enumerate(layers)}
    entries = []
    for name, buffers in (
        (PoolName.KV, pool.kv_buffer),
        (PoolName.INDEXER, pool.index_k_with_scale_buffer),
    ):
        selected = [buffers[layer - pool.start_layer] for layer in layers]
        if any(not buffer.shape[0] for buffer in selected):
            raise ValueError(f"DSA layer split requires {name} on every owned layer.")
        if selected:
            entries.append(
                DevicePoolEntry(
                    name=name,
                    indices_from_pool=PoolName.KV,
                    device_pool=pool,
                    components=[selected],
                    layer_mapping=mapping,
                    page_size=page_size,
                    rows_are_pages=(name == PoolName.INDEXER),
                )
            )
    return DevicePoolGroup(entries, pool.layer_num, page_size, rank_replicated=True)


class DsaLayerSplitLoadCounter(LayerWiseLoadCounter):
    def __init__(self, pool, layers):
        super().__init__(pool.layer_num)
        self.pool = pool
        self.owned_layers = frozenset(layer - pool.start_layer for layer in layers)
        self.released = set()
        broadcast = pool._broadcast_tensor_from_owner

        @wraps(broadcast)
        def wait_before_broadcast(tensor, layer_id, *args, **kwargs):
            self.wait_until(layer_id - pool.start_layer)
            return broadcast(tensor, layer_id, *args, **kwargs)

        pool._broadcast_tensor_from_owner = wait_before_broadcast

    def update_producer(self):
        index = super().update_producer()
        for layer, future in enumerate(self.futures[index]):
            if layer not in self.owned_layers:
                future.set_result(None)
        return index

    def set_consumer(self, index):
        if index >= 0 and index != self.consumer_index:
            self.pool._finalize_pending_kv_broadcast(set_remote_layer_id=False)
            self.pool.remote_kv_layer_id = None
            self.pool.index_key_cache.remote_layer_id = None
        super().set_consumer(index)

    def wait_until(self, threshold):
        if threshold not in self.owned_layers:
            return
        with self._lock:
            futures = self.futures.get(self.consumer_index)
        if futures is not None:
            futures[threshold].result()

    def release_consumer(self, index):
        with self._lock:
            if self.consumer_index == index:
                self.consumer_index = -1
            futures = self.futures.get(index)
            if futures is None:
                return
            if all(future.done() for future in futures):
                self.futures.pop(index)
            else:
                self.released.add(index)

    def load_finished(self, index):
        with self._lock:
            if index in self.released:
                self.released.remove(index)
                self.futures.pop(index, None)

    def reset(self):
        super().reset()
        self.released.clear()


def bind_worker(worker, counter):
    if not isinstance(counter, DsaLayerSplitLoadCounter):
        return
    forward = worker.forward_batch_generation

    @wraps(forward)
    def forward_with_consumer_release(batch=None, *args, **kwargs):
        try:
            return forward(batch, *args, **kwargs)
        finally:
            if batch is not None and batch.hicache_consumer_index >= 0:
                counter.release_consumer(batch.hicache_consumer_index)

    worker.forward_batch_generation = forward_with_consumer_release
