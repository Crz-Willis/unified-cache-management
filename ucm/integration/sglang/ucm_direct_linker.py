"""UCM implementation of SGLang's direct L1 external-cache linker.

This module owns the SGLang side only: it materializes device-pool views,
converts ``PoolTransfer`` objects to neutral UCM records, and drives SGLang's
layer-ready and completion queues. Store setup and I/O stay in the adapter.
"""

from __future__ import annotations

import hashlib
import os
import signal
import threading
import time
from collections import OrderedDict, deque
from concurrent.futures import Future
from dataclasses import dataclass, field, replace
from queue import Empty, Queue
from typing import Any

import numpy as np
import torch
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import (
    DevicePoolEntry,
    resolve_hybrid_device_pool_group,
)
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
    LayerWiseLoadCounter,
    UnifiedCacheLinker,
)
from sglang.srt.runtime_context import get_model, get_parallel
from sglang.srt.utils import freeze_gc, get_device_module

from ucm.integration.sglang.ucm_direct_store_adapter import (
    UcmDirectStoreAdapter,
    UcmLayerTransfer,
    UcmPoolMetadata,
    UnquiescedTransferError,
)
from ucm.logger import init_logger

logger = init_logger(__name__)
device_module = get_device_module()
_LOOKUP_PROGRESS_MAX_REQUESTS = 128
_OFFLOAD_POLL_INTERVAL_S = 0.005
_LAYERWISE_POLL_INTERVAL_S = 0.001
_LAYERWISE_PUT_LOG_LIMIT = 3


def _pool_group_name(pools: tuple[str, ...], shard_bytes: int, shard_count: int) -> str:
    """Build the Store group base name from the shortest pool and shard geometry."""
    name = min(pools, key=lambda value: (len(value), value))
    return f"{name}_{shard_bytes}x{shard_count}"


@dataclass(frozen=True)
class _PoolBundle:
    """Physical pools persisted together as one UCM block payload.

    A bundle is deliberately stricter than ``indices_from_pool`` alone: its
    entries must also cover the same logical-layer set.  DSA's KV and INDEXER
    entries satisfy this, so one page/layer becomes one composite Store block.
    """

    name: str
    source_pool: PoolName
    layers: tuple[int, ...]
    entries: tuple[DevicePoolEntry, ...]
    fragments: tuple[tuple[int, int], ...]
    tensor_size_list: tuple[int, ...]
    shard_size: int


@dataclass(frozen=True)
class _LookupProgress:
    page_keys: tuple[str, ...]
    transfer_keys: tuple[tuple[object, ...], ...]
    hit_pages: int


@dataclass(frozen=True)
class _LayerPointerLayout:
    """Fixed buffer addresses, strides and fragment schema for one pool layer."""

    bases: np.ndarray
    strides: np.ndarray
    schema: tuple[tuple[int, int], ...]


@dataclass
class _PendingOffload:
    sequence: int
    tasks: list[Any]
    transfers: list[UcmLayerTransfer]
    ready_events: list[object]
    result: bool | None = None
    future: Future[bool] | None = None
    pc_keys: tuple[str, ...] = ()
    pc_receipt: Future[bool] | None = None
    protect_source: bool = False
    error: UnquiescedTransferError | None = None
    receipts: set[Future[bool]] | None = None


@dataclass
class _OffloadWork:
    transfers: list[PoolTransfer]
    events: list[object]
    future: Future[bool] | None = None
    pc_keys: tuple[str, ...] = ()
    pc_receipt: Future[bool] | None = None


@dataclass(frozen=True)
class _NodeAck:
    receipts: set[Future[bool]]


@dataclass(frozen=True)
class _LayerPut:
    save_index: int
    layer_id: int
    ready_event: object
    enqueued_at: float | None = None


@dataclass
class _PrefetchLoad:
    transfers: list[PoolTransfer]
    ready_events: list[object]
    future: Future[bool]


@dataclass
class _LayerwiseLoadSession:
    session_id: str
    transfers: list[PoolTransfer]
    ready_events: list[object]
    prepared: dict[int, list[Any]] | None = None
    prerequisite_handle: int = 0
    events_waited: bool = False
    closed: bool = False
    aborted: bool = False
    futures: list[Future[bool]] = field(default_factory=list)


@dataclass
class _LayerLoadWork:
    session_id: str
    layer_ids: tuple[int, ...]
    future: Future[bool]


def _complete_transfer_future(
    future: Future[bool], success: bool, error: BaseException | None
) -> None:
    if error is None:
        future.set_result(success)
    else:
        future.set_exception(error)


class UcmDirectLinker(UnifiedCacheLinker):
    """Link SGLang's L1 cache pools to a UCM Store adapter.

    ``adapter`` is injectable for focused tests. In a normal process it is
    created from the UCM configuration.
    """

    _track_pd_writes = False
    _protect_pc_write_sources = False
    _protect_prefetch_targets = False
    pd_layerwise_mode = "none"
    pd_layerwise_granularity = 1
    _attn_cp_rank = 0

    def __init__(
        self,
        server_args: Any,
        params: CacheInitParams,
        *,
        components,
        extra_config: dict[str, Any] | None = None,
        forward_stream: Any = None,
        adapter: UcmDirectStoreAdapter | None = None,
    ):
        del server_args
        self.forward_stream = forward_stream
        self.page_size = params.page_size
        self.decode_prefetch = (extra_config or {}).get("decode_prefetch", True)
        if not isinstance(self.decode_prefetch, bool):
            raise TypeError("UCM linker decode_prefetch must be a boolean")
        self.pd_layerwise_mode, self.pd_layerwise_granularity = (
            self._parse_pd_layerwise_config(extra_config)
        )
        self._kv_allocator = params.token_to_kv_pool_allocator
        kvcache = self._kv_allocator.get_kvcache()
        self._kv_cache = kvcache
        self._owned_layers: tuple[int, ...] | None = None
        if getattr(kvcache, "layer_shard_enabled", False):
            from ucm.integration.sglang.dsa_layer_split import build_device_pool_group

            if (
                params.pp_size != 1
                or kvcache.start_layer != 0
                or params.attn_cp_size != kvcache.layer_shard_size
                or params.attn_cp_rank != kvcache.layer_shard_rank
                or getattr(params, "mtp_draft_device_pools", ())
            ):
                raise ValueError("Unsupported UCM DSA layer split pool layout.")
            start, end = kvcache._owned_local_layer_range()
            self._owned_layers = tuple(range(start, end))
            self.pool_group = build_device_pool_group(
                kvcache, self.page_size, self._owned_layers
            )
        else:
            self.pool_group = resolve_hybrid_device_pool_group(
                kvcache=kvcache,
                page_size=self.page_size,
                params=params,
                components=components,
            )
        self.pools = self.pool_group.entry_map
        self.num_layers = self.pool_group.num_layers
        self._bundles = self._build_pool_bundles()
        self._layer_pointer_layouts = self._build_layer_pointer_layouts()
        self._closed = False
        self._gc_frozen = False
        # Scheduler-owned state; workers receive batches through _load_queue.
        self._pending_loads: dict[str, list[PoolTransfer]] = {}
        self._load_queue: Queue[
            tuple[int, dict[str, list[PoolTransfer]], list[object]]
            | _PrefetchLoad
            | _LayerLoadWork
            | None
        ] = Queue()
        self._load_sessions_lock = threading.Lock()
        self._load_sessions: dict[str, _LayerwiseLoadSession] = {}
        self._load_wait_queue: (
            Queue[tuple[_LayerLoadWork, list[Any], bool, BaseException | None] | None]
            | None
        ) = None
        self._load_wait_thread: threading.Thread | None = None
        self._completed_loads: Queue[list[str]] = Queue()
        self._requires_load_finish = hasattr(
            UnifiedCacheLinker, "finish_layer_wise_loading"
        )
        self._load_results: dict[int, Future[bool]] = {}
        self._offload_queue: Queue[_OffloadWork | _LayerPut | _NodeAck | None] = Queue()
        self._pc_lock = threading.Lock()
        self._inflight_pc_keys: dict[str, set[Future[bool]]] = {}
        self._track_pd_writes = False
        self._protect_pc_write_sources = False
        self._protect_prefetch_targets = False
        self._offload_results: Queue[bool | UnquiescedTransferError] = Queue()
        self._lookup_progress: OrderedDict[str, _LookupProgress] = OrderedDict()

        self._tp_rank = 0
        parallel = get_parallel()
        self._tp_size = parallel.tp_size
        self._dp_rank = int(getattr(parallel, "dp_rank", None) or 0)
        self._attn_dp_rank = int(getattr(parallel, "attn_dp_rank", None) or 0)
        self._attn_cp_rank = params.attn_cp_rank
        tp_group = params.attn_tp_cache_group or params.tp_cache_group
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            self._tp_rank = torch.distributed.get_rank(group=tp_group)
            self._tp_size = torch.distributed.get_world_size(group=tp_group)
        if self._owned_layers is not None and self._tp_size != 1:
            raise ValueError("UCM DSA layer split requires attention TP size 1.")
        self._lookup_owner = self._owned_layers != ()
        self._dump_ranks = (0,) if self.pool_group.rank_replicated else (self._tp_rank,)
        self._log_pool_topology()
        try:
            self.adapter = adapter or self._create_adapter(params, extra_config)
            self.adapter.register_device_pools(self._pool_metadata())
            self._select_store_ranks(tp_group, params.attn_cp_size)
        except Exception:
            logger.exception(
                "UCM linker initialization failed: layers=%d tp=%d/%d replicated=%s.",
                self.num_layers,
                self._tp_rank,
                self._tp_size,
                self.pool_group.rank_replicated,
            )
            raise

        if self._owned_layers is None:
            self.layer_done_counter = LayerWiseLoadCounter(self.num_layers)
        else:
            from ucm.integration.sglang.dsa_layer_split import DsaLayerSplitLoadCounter

            self.layer_done_counter = DsaLayerSplitLoadCounter(
                kvcache, self._owned_layers
            )
            logger.info(
                "UCM DSA layer split: cp_rank=%d/%d owned_layers=%s",
                params.attn_cp_rank,
                params.attn_cp_size,
                self._owned_layers,
            )
        if PoolName.MAMBA in self.pools:
            register = getattr(
                params.req_to_token_pool, "register_layer_transfer_counter", None
            )
            if callable(register):
                register(self.layer_done_counter)
            elif not callable(
                getattr(self._kv_cache, "register_layer_transfer_counter", None)
            ):
                raise RuntimeError(
                    "SGLang provides no layer transfer counter registration"
                )
            # New SGLang registers the KV pool in its cache registry after
            # constructing the linker, including Mamba layer-router setup.

        self._load_thread = threading.Thread(
            target=self._load_worker, daemon=True, name=f"ucm-load-tp{self._tp_rank}"
        )
        self._offload_thread = threading.Thread(
            target=self._offload_worker,
            daemon=True,
            name=f"ucm-offload-tp{self._tp_rank}",
        )
        self._load_thread.start()
        self._offload_thread.start()

    def _select_store_ranks(self, tp_group: Any, attn_cp_size: int) -> None:
        """Find shared-Cache peers for lookup deduplication and dump partitioning."""
        if (
            not self.pool_group.rank_replicated
            or attn_cp_size != 1
            or tp_group is None
            or self._tp_size <= 1
            or not torch.distributed.is_initialized()
        ):
            return

        # Ranks on one host are assumed to share /dev/shm. Keep separate
        # readers for different hosts or Store identities.
        config = getattr(self.adapter, "_store_config", {})
        shared_cache = (
            getattr(self.adapter, "_connector_name", None) == "UcmPipelineStore"
            and str(config.get("store_pipeline", "")).startswith("Cache|")
            and config.get("share_buffer_enable", True) is True
        )
        store_signatures = getattr(self.adapter, "_lookup_store_signatures", {})
        cache_identity = None
        if shared_cache and store_signatures:
            try:
                with open("/proc/sys/kernel/random/boot_id", encoding="ascii") as f:
                    boot_id = f.read().strip()
                if boot_id:
                    cache_identity = (
                        boot_id,
                        tuple(sorted(store_signatures.items())),
                    )
            except OSError:
                pass
        identities: list[Any] = [None] * self._tp_size
        torch.distributed.all_gather_object(identities, cache_identity, group=tp_group)
        if cache_identity is not None:
            self._dump_ranks = tuple(
                rank
                for rank, identity in enumerate(identities)
                if identity == cache_identity
            )
            self._lookup_owner = self._tp_rank == self._dump_ranks[0]
        if self._lookup_owner:
            logger.info(
                "UCM linker lookup owner dp_rank=%d tp_rank=%d tp_size=%d "
                "shared_cache_identified=%s dump_ranks=%s",
                self._dp_rank,
                self._tp_rank,
                self._tp_size,
                cache_identity is not None,
                self._dump_ranks,
            )

    def _create_adapter(
        self, params: CacheInitParams, extra_config: dict[str, Any] | None
    ) -> UcmDirectStoreAdapter:
        parallel = get_parallel()
        # Like vLLM: derive node-local workers from the launch world and node count,
        # then limit the Cache domain to its attention TP group.
        world_size = self._tp_size
        local_world_size = parallel.tp_size * parallel.pp_size // parallel.nnodes
        local_count = min(world_size, local_world_size)
        identity = {
            "model": getattr(get_model(), "model_path", None),
            "tp_rank": self._tp_rank,
            "tp_size": self._tp_size,
            "cache_local_rank_size": local_count,
            "dp_rank": self._dp_rank,
            "attn_dp_rank": self._attn_dp_rank,
            "pp_rank": params.pp_rank,
            "pp_size": params.pp_size,
            "attn_cp_rank": params.attn_cp_rank,
            "attn_cp_size": params.attn_cp_size,
            "rank_replicated": self.pool_group.rank_replicated,
            "device_id": int(device_module.current_device()),
        }
        owned_layers = getattr(self, "_owned_layers", None)
        if owned_layers is not None:
            identity["dsa_layer_split"] = True

        # Both split and full-replica DSA must agree on one full-model Store block.
        if (
            params.pp_size == 1
            and (self._tp_size == 1 or owned_layers is None)
            and not getattr(params, "mtp_draft_device_pools", ())
            and self.pool_group.rank_replicated
            and len(self.pools) == 2
            and hasattr(PoolName, "KV")
            and hasattr(PoolName, "INDEXER")
            and set(self.pools) == {PoolName.KV, PoolName.INDEXER}
            and len(self._bundles) == 1
            and len(self._bundles[0].tensor_size_list) == 2
            and (
                owned_layers is not None
                or self._bundles[0].layers == tuple(range(self.num_layers))
            )
        ):
            bundle = self._bundles[0]
            identity["dsa_shared_layout"] = (
                self.num_layers,
                bundle.tensor_size_list,
                _pool_group_name(
                    tuple(map(str, self.pools)), bundle.shard_size, self.num_layers
                ),
            )
        elif owned_layers:
            raise ValueError(
                "UCM DSA layer split requires uniform KV and Indexer shards."
            )
        return UcmDirectStoreAdapter.from_config(extra_config or {}, identity)

    def _pool_metadata(self) -> list[UcmPoolMetadata]:
        metadata = []
        for bundle in self._bundles:
            for entry in bundle.entries:
                if bundle.source_pool == PoolName.KV:
                    tokens = getattr(self._kv_allocator, "size_full", None)
                    if tokens is None:
                        tokens = getattr(self._kv_allocator, "size", None)
                    if tokens is None:
                        tokens = getattr(self._kv_cache, "size", None)
                elif bundle.source_pool == PoolName.SWA:
                    tokens = getattr(self._kv_allocator, "size_swa", None)
                    if tokens is None:
                        tokens = getattr(self._kv_cache, "swa_size", None)
                else:
                    tokens = None
                if tokens is not None and int(tokens) > 0:
                    capacity_pages = (
                        int(tokens) + entry.page_size - 1
                    ) // entry.page_size
                else:
                    # Pool rows are already in page units when _row_span is 1.
                    capacity_pages = int(entry._row_count) // int(entry._row_span)
                layer_schemas = tuple(
                    (layer, self._entry_layer_schema(entry, layer))
                    for layer in bundle.layers
                )
                metadata.append(
                    UcmPoolMetadata(
                        name=f"{bundle.name}:{entry.name}",
                        pool_name=str(entry.name),
                        source_pool=str(bundle.source_pool),
                        store_group=bundle.name,
                        page_size=entry.page_size,
                        capacity_pages=capacity_pages,
                        layer_schemas=layer_schemas,
                        device_buffers=tuple(
                            (int(buffer.data_ptr()), int(buffer.nbytes))
                            for buffer in entry.kv_buffer
                            if buffer.data_ptr() and buffer.nbytes
                        ),
                    )
                )
        return metadata

    def _build_pool_bundles(self) -> tuple[_PoolBundle, ...]:
        """Group entries that can share one page/layer Store block schema."""
        grouped: dict[
            tuple[PoolName, tuple[tuple[int, int | tuple[int, ...]], ...]],
            list[DevicePoolEntry],
        ] = {}
        for entry in self.pools.values():
            mapping = tuple(
                (layer, mapped if isinstance(mapped, int) else tuple(mapped))
                for layer, mapped in sorted(entry.layer_mapping.items())
            )
            layers = tuple(layer for layer, _ in mapping)
            if not layers:
                continue
            if any(layer < 0 or layer >= self.num_layers for layer in layers):
                raise ValueError(
                    f"UCM pool {entry.name} has out-of-range layers {layers}."
                )
            grouped.setdefault((entry.indices_from_pool, mapping), []).append(entry)

        bundles = []
        for (source_pool, mapping), entries in grouped.items():
            layers = tuple(layer for layer, _ in mapping)
            ordered = tuple(sorted(entries, key=lambda entry: str(entry.name)))
            pool_names = tuple(str(entry.name) for entry in ordered)
            by_schema: dict[tuple[int, ...], list[int]] = {}
            for layer in layers:
                schema = tuple(
                    size
                    for entry in ordered
                    for size, _ in self._entry_layer_schema(entry, layer)
                )
                if not schema:
                    raise ValueError(
                        f"UCM pool group {source_pool} has no fragments at layer {layer}."
                    )
                by_schema.setdefault(schema, []).append(layer)
            for tensor_sizes, schema_layers in sorted(by_schema.items()):
                shard_size = sum(tensor_sizes)
                name = _pool_group_name(pool_names, shard_size, len(schema_layers))
                bundles.append(
                    _PoolBundle(
                        name,
                        source_pool,
                        tuple(schema_layers),
                        ordered,
                        tuple(
                            fragment
                            for layer in schema_layers
                            for entry in ordered
                            for fragment in self._entry_layer_schema(entry, layer)
                        ),
                        tensor_sizes,
                        shard_size,
                    )
                )
        name_counts: dict[str, int] = {}
        for bundle in bundles:
            name_counts[bundle.name] = name_counts.get(bundle.name, 0) + 1
        if any(count > 1 for count in name_counts.values()):
            # Keep short names unless distinct bundles have the same shortest
            # pool name, total shard bytes, and layer count.
            disambiguated = []
            for bundle in bundles:
                if name_counts[bundle.name] > 1:
                    layout = (
                        str(bundle.source_pool),
                        tuple(str(entry.name) for entry in bundle.entries),
                        bundle.layers,
                        bundle.tensor_size_list,
                        bundle.fragments,
                    )
                    suffix = hashlib.sha256(repr(layout).encode("utf-8")).hexdigest()[
                        :10
                    ]
                    bundle = replace(bundle, name=f"{bundle.name}__h{suffix}")
                disambiguated.append(bundle)
            bundles = disambiguated
        names = [bundle.name for bundle in bundles]
        if len(names) != len(set(names)):
            raise ValueError(
                "UCM Store group names remain ambiguous after layout hashing."
            )
        return tuple(bundles)

    def _log_pool_topology(self) -> None:
        logger.info(
            "UCM device-pool topology: layers=%d page_size=%d pools=%d bundles=%d "
            "tp=%d/%d replicated=%s.",
            self.num_layers,
            self.page_size,
            len(self.pools),
            len(self._bundles),
            self._tp_rank,
            self._tp_size,
            self.pool_group.rank_replicated,
        )
        for bundle in self._bundles:
            logger.info(
                "UCM pool bundle=%s source=%s pools=%s "
                "page_block_tensors=%d page_block_bytes=%d.",
                bundle.name,
                bundle.source_pool,
                [str(entry.name) for entry in bundle.entries],
                len(bundle.fragments),
                bundle.shard_size * len(bundle.layers),
            )

    @staticmethod
    def _entry_layer_schema(
        entry: DevicePoolEntry, layer: int
    ) -> tuple[tuple[int, int], ...]:
        mapped = entry.layer_mapping.get(layer)
        if mapped is None:
            return ()
        buffer_indices = (mapped,) if isinstance(mapped, int) else tuple(mapped)
        return tuple(
            (int(component[index][2]), int(offsets[index]))
            for component, offsets in zip(entry.buffer_meta, entry._component_offsets)
            for index in buffer_indices
        )

    def _build_layer_pointer_layouts(
        self,
    ) -> dict[tuple[PoolName, int], _LayerPointerLayout]:
        layouts: dict[tuple[PoolName, int], _LayerPointerLayout] = {}
        for bundle in self._bundles:
            for entry in bundle.entries:
                for layer in bundle.layers:
                    key = (entry.name, layer)
                    if key in layouts:
                        continue
                    mapped = entry.layer_mapping[layer]
                    buffer_indices = (
                        (mapped,) if isinstance(mapped, int) else tuple(mapped)
                    )
                    # Match DevicePoolEntry.get_prepared_layer_range_meta's
                    # component-then-buffer order exactly.
                    items = [
                        (*component[index], offsets[index])
                        for component, offsets in zip(
                            entry.buffer_meta, entry._component_offsets
                        )
                        for index in buffer_indices
                    ]
                    if not items or (not entry.packed and len(items) != 1):
                        raise ValueError(
                            f"UCM pool {entry.name} layer={layer} has an unsupported "
                            f"address layout: fragments={len(items)} packed={entry.packed}."
                        )
                    bases = np.asarray([item[0] for item in items], dtype=np.uint64)
                    strides = np.asarray([item[1] for item in items], dtype=np.uint64)
                    bases.setflags(write=False)
                    strides.setflags(write=False)
                    layouts[key] = _LayerPointerLayout(
                        bases=bases,
                        strides=strides,
                        schema=tuple((int(item[2]), int(item[3])) for item in items),
                    )
        return layouts

    def _entry_layer_rows(
        self,
        entry: DevicePoolEntry,
        layer: int,
        locations: np.ndarray,
    ) -> tuple[np.ndarray, tuple[tuple[int, int], ...]]:
        layout = self._layer_pointer_layouts[(entry.name, layer)]
        # Only the page rows change per transfer. Compute the address matrix
        # without rebuilding a Python size/offset list for every page.
        pointer_matrix = (
            locations[:, None] * layout.strides[None, :] + layout.bases[None, :]
        )
        return pointer_matrix, layout.schema

    def _page_transfers(
        self,
        transfers: list[PoolTransfer],
        *,
        for_io: bool,
        lazy_addresses: bool = False,
        put_timing: _LayerwisePutTiming | None = None,
    ) -> list[UcmLayerTransfer]:
        by_name = {transfer.name: transfer for transfer in transfers}
        result: list[UcmLayerTransfer] = []
        locations_by_pool: dict[PoolName, np.ndarray] = {}
        cpu_indices: dict[int, torch.Tensor] = {}
        for bundle in self._bundles:
            members = [(entry, by_name.get(entry.name)) for entry in bundle.entries]
            if any(transfer is None or not transfer.keys for _, transfer in members):
                continue
            page_keys = tuple(members[0][1].keys)
            hit_policy = members[0][1].hit_policy
            if any(
                tuple(transfer.keys) != page_keys or transfer.hit_policy != hit_policy
                for _, transfer in members[1:]
            ):
                raise ValueError(
                    f"UCM store bundle {bundle.name} has inconsistent source transfer metadata."
                )

            addresses = None
            address_builder = None
            if for_io:
                prepared_locations = []
                for entry, transfer in members:
                    if transfer.host_indices is None:
                        raise ValueError(
                            f"UCM {entry.name} transfer has no device indices."
                        )
                    if entry.name not in locations_by_pool:
                        # KV and sidecar pools can share one source tensor.
                        # Snapshot it once, but preserve each pool's row geometry.
                        indices = transfer.host_indices
                        source_id = id(indices)
                        if source_id not in cpu_indices:
                            cpu_indices[source_id] = indices.detach().cpu()
                        locations_by_pool[entry.name] = np.asarray(
                            entry.prepare_locations(cpu_indices[source_id]),
                            dtype=np.uint64,
                        )
                    prepared_locations.append(locations_by_pool[entry.name])

                page_count = len(page_keys)

                def build_addresses(
                    layer_index,
                    rows=None,
                    bundle=bundle,
                    locations=tuple(prepared_locations),
                    page_count=page_count,
                ):
                    started_at = time.perf_counter() if put_timing is not None else 0.0
                    layer = bundle.layers[layer_index]
                    if rows is None:
                        rows = np.empty(
                            (page_count, len(bundle.tensor_size_list)), dtype=np.uint64
                        )
                    column = 0
                    for entry, pool_locations in zip(bundle.entries, locations):
                        entry_rows, schema = self._entry_layer_rows(
                            entry, layer, pool_locations
                        )
                        if entry_rows.shape != (page_count, len(schema)):
                            raise ValueError(
                                f"UCM bundle {bundle.name} is missing "
                                f"{entry.name} layer={layer}."
                            )
                        next_column = column + len(schema)
                        rows[:, column:next_column] = entry_rows
                        column = next_column
                    if put_timing is not None:
                        put_timing.address_build_s += time.perf_counter() - started_at
                    return rows

                if lazy_addresses:
                    address_builder = build_addresses
                else:
                    addresses = np.empty(
                        (
                            len(bundle.layers),
                            page_count,
                            len(bundle.tensor_size_list),
                        ),
                        dtype=np.uint64,
                    )
                    for i in range(len(bundle.layers)):
                        build_addresses(i, rows=addresses[i])
            result.append(
                UcmLayerTransfer(
                    store_group=bundle.name,
                    source_pool=str(bundle.source_pool),
                    pools=tuple(str(entry.name) for entry in bundle.entries),
                    layers=bundle.layers,
                    shard_size=bundle.shard_size,
                    tensor_size_list=bundle.tensor_size_list,
                    page_keys=page_keys,
                    addresses=addresses,
                    address_builder=address_builder,
                    fragments=bundle.fragments,
                    hit_policy=str(getattr(hit_policy, "value", hit_policy)),
                )
            )
        return result

    def _expand(self, transfers: list[PoolTransfer], **kwargs) -> list[PoolTransfer]:
        if getattr(self, "_owned_layers", None) == ():
            return [
                transfer
                for transfer in transfers
                if transfer.name == PoolName.KV and transfer.keys
            ]
        return self.pool_group.resolve_transfers(transfers, **kwargs)

    def lookup(self, rid: str, transfers: list[PoolTransfer]) -> list[int]:
        expanded = self._expand(transfers)
        if not expanded:
            return []
        kv_transfer = next(
            (transfer for transfer in transfers if transfer.name == PoolName.KV),
            None,
        )
        page_keys = list(kv_transfer.keys or ()) if kv_transfer is not None else []
        if not page_keys:
            return []
        if not self._lookup_owner:
            # SGLang intersects each rank's restorable-boundary set. Supplying
            # every boundary is neutral while the local host owner probes its
            # shared Cache/Posix view.
            return list(range(1, len(page_keys) + 1))
        lookup_transfers = self._page_transfers(expanded, for_io=False)
        if not lookup_transfers:
            return []
        transfer_keys = tuple(
            (
                transfer.store_group,
                transfer.source_pool,
                transfer.pools,
                transfer.layers,
                transfer.hit_policy,
                transfer.page_keys,
            )
            for transfer in lookup_transfers
        )
        previous = self._lookup_progress.get(rid)
        resume_from_pages = 0
        if (
            previous is not None
            and previous.hit_pages <= len(page_keys)
            and previous.page_keys == tuple(page_keys[: len(previous.page_keys)])
            and len(previous.transfer_keys) == len(transfer_keys)
            and all(
                old[:-1] == new[:-1] and old[-1] == new[-1][: len(old[-1])]
                for old, new in zip(previous.transfer_keys, transfer_keys)
            )
        ):
            resume_from_pages = previous.hit_pages
        try:
            result = self.adapter.lookup(
                lookup_transfers,
                page_keys,
                resume_from_pages=resume_from_pages,
            )
        except Exception:
            logger.exception(
                "[dp_rank=%d attn_dp_rank=%d tp_rank=%d] "
                "[CacheLookup] lookup_failed request_id=%s external_query_tokens=%d",
                self._dp_rank,
                self._attn_dp_rank,
                self._tp_rank,
                rid,
                len(page_keys) * self.page_size,
            )
            raise
        self._lookup_progress[rid] = _LookupProgress(
            tuple(page_keys), transfer_keys, result[-1] if result else 0
        )
        self._lookup_progress.move_to_end(rid)
        if len(self._lookup_progress) > _LOOKUP_PROGRESS_MAX_REQUESTS:
            self._lookup_progress.popitem(last=False)
        return result

    def load(self, rid: str, transfers: list[PoolTransfer]) -> bool:
        self._lookup_progress.pop(rid, None)
        try:
            expanded = self._expand(
                transfers, allow_partial=True, allow_missing_kv=True
            )
        except Exception:
            logger.exception(
                "[dp_rank=%d attn_dp_rank=%d tp_rank=%d] "
                "[CacheLoad] load_failed request_id=%s",
                self._dp_rank,
                self._attn_dp_rank,
                self._tp_rank,
                rid,
            )
            raise
        if not expanded:
            return False
        if rid in self._pending_loads:
            logger.error(
                "[dp_rank=%d attn_dp_rank=%d tp_rank=%d] "
                "[CacheLoad] load_rejected request_id=%s reason=already_queued",
                self._dp_rank,
                self._attn_dp_rank,
                self._tp_rank,
                rid,
            )
            raise RuntimeError(f"UCM load for rid={rid} is already queued.")
        self._pending_loads[rid] = expanded
        return True

    def prefetch(
        self, transfers: list[PoolTransfer], *, ready_events=None
    ) -> Future[bool] | None:
        """Queue all-layer restoration; completion means device writes stopped."""
        if self._closed or not self._load_thread.is_alive():
            return None
        expanded = self._expand(transfers, allow_partial=True, allow_missing_kv=True)
        if not expanded:
            return None
        self._freeze_gc_once()
        if ready_events is None:
            ready_events = self._record_transfer_events()
        future: Future[bool] = Future()
        self._load_queue.put(_PrefetchLoad(expanded, ready_events, future))
        return future

    @staticmethod
    def _parse_pd_layerwise_config(
        extra_config: dict[str, Any] | None,
    ) -> tuple[str, int]:
        cfg = extra_config or {}
        raw_mode = cfg.get("pd_layerwise_mode")
        if raw_mode is None:
            env_mode = os.getenv("UCM_PD_LAYERWISE", "").strip().lower()
            if env_mode in ("", "0", "false", "none"):
                raw_mode = "none"
            elif env_mode in ("1", "true", "pipeline"):
                raw_mode = "pipeline"
            else:
                raw_mode = env_mode
        if not isinstance(raw_mode, str) or raw_mode.strip().lower() not in (
            "none",
            "pipeline",
        ):
            raise ValueError(
                f"Unsupported UCM pd_layerwise_mode: {raw_mode!r} "
                "(expected 'none' or 'pipeline')"
            )
        mode = raw_mode.strip().lower()

        raw_granularity = cfg.get("pd_layerwise_granularity")
        if raw_granularity is None:
            env_gran = os.getenv("UCM_PD_LAYERWISE_GRANULARITY", "").strip()
            raw_granularity = int(env_gran) if env_gran else 1
        if (
            isinstance(raw_granularity, bool)
            or not isinstance(raw_granularity, int)
            or raw_granularity < 1
        ):
            raise ValueError(
                f"UCM pd_layerwise_granularity must be a positive int, got {raw_granularity!r}"
            )
        return mode, raw_granularity

    def _ensure_load_wait_worker(
        self,
    ) -> Queue[tuple[_LayerLoadWork, list[Any], bool, BaseException | None] | None]:
        with self._load_sessions_lock:
            if self._load_wait_queue is None:
                self._load_wait_queue = Queue()
                self._load_wait_thread = threading.Thread(
                    target=self._load_wait_worker,
                    daemon=True,
                    name=f"ucm-load-wait-tp{self._tp_rank}",
                )
                self._load_wait_thread.start()
            return self._load_wait_queue

    def open_layerwise_load(
        self,
        session_id: str,
        transfers: list[PoolTransfer],
        *,
        ready_events: list[object] | None = None,
    ) -> bool:
        """Open a persistent per-chunk load session to reuse prepare_load across layers."""
        if self._closed or not self._load_thread.is_alive():
            return False
        expanded = self._expand(transfers, allow_partial=True, allow_missing_kv=True)
        if not expanded:
            return False
        self._freeze_gc_once()
        if ready_events is None:
            ready_events = self._record_transfer_events()
        self._ensure_load_wait_worker()
        with self._load_sessions_lock:
            existing = self._load_sessions.get(session_id)
            if existing is not None and not existing.closed:
                raise ValueError(
                    f"UCM layerwise load session {session_id!r} is already open"
                )
            self._load_sessions[session_id] = _LayerwiseLoadSession(
                session_id=session_id,
                transfers=expanded,
                ready_events=list(ready_events),
            )
        return True

    def submit_layerwise_load(
        self, session_id: str, layer_ids: list[int] | tuple[int, ...]
    ) -> Future[bool] | None:
        """Queue layer-granularity reads against an open _LayerwiseLoadSession."""
        if self._closed or not self._load_thread.is_alive():
            return None
        layers = tuple(dict.fromkeys(int(layer) for layer in layer_ids))
        for layer in layers:
            if not 0 <= layer < self.num_layers:
                raise ValueError(
                    f"UCM layerwise load layer {layer} out of range [0, {self.num_layers})"
                )
        with self._load_sessions_lock:
            session = self._load_sessions.get(session_id)
            if session is None or session.closed or session.aborted:
                return None
            if not layers:
                done: Future[bool] = Future()
                done.set_result(True)
                return done
            future: Future[bool] = Future()
            session.futures.append(future)
        self._load_queue.put(_LayerLoadWork(session_id, layers, future))
        return future

    def close_layerwise_load(
        self, session_id: str, *, cancel_pending: bool = False
    ) -> None:
        """Close a layerwise load session and optionally cancel unstarted layer tasks."""
        with self._load_sessions_lock:
            session = self._load_sessions.pop(session_id, None)
            if session is None:
                return
            session.closed = True
            if cancel_pending:
                session.aborted = True
                for future in session.futures:
                    future.cancel()
            session.futures.clear()

    def _handle_layer_load_work(self, work: _LayerLoadWork) -> None:
        if not work.future.set_running_or_notify_cancel():
            return
        with self._load_sessions_lock:
            session = self._load_sessions.get(work.session_id)
        if session is None or session.aborted:
            _complete_transfer_future(work.future, False, None)
            return

        require_quiescence = getattr(self, "_protect_prefetch_targets", False)
        submitted_tasks: list[Any] = []
        active_layer = -1
        try:
            if not session.events_waited:
                session.prerequisite_handle = self._wait_transfer_events(
                    session.ready_events
                )
                session.events_waited = True
                if not session.prerequisite_handle:
                    session.ready_events = []
            if session.prepared is None:
                page_transfers = self._page_transfers(
                    session.transfers, for_io=True, lazy_addresses=True
                )
                session.prepared = self.adapter.prepare_load(page_transfers)
            for layer in work.layer_ids:
                active_layer = layer
                layer_tasks = self.adapter.submit_prepared_load_layer(
                    session.prepared,
                    layer,
                    prerequisite_handle=session.prerequisite_handle,
                    require_quiescence=require_quiescence,
                )
                submitted_tasks.extend(layer_tasks)
        except BaseException as error:
            unquiesced = error if isinstance(error, UnquiescedTransferError) else None
            logger.exception(
                "[dp_rank=%d attn_dp_rank=%d tp_rank=%d] "
                "[CacheLoad] layerwise_load_submit_failed session=%s layer=%d",
                self._dp_rank,
                self._attn_dp_rank,
                self._tp_rank,
                work.session_id,
                active_layer,
            )
            if submitted_tasks:
                wait_queue = self._ensure_load_wait_worker()
                wait_queue.put((work, submitted_tasks, False, unquiesced))
            else:
                _complete_transfer_future(work.future, False, unquiesced)
            return

        if not submitted_tasks:
            _complete_transfer_future(work.future, True, None)
            return
        wait_queue = self._ensure_load_wait_worker()
        wait_queue.put((work, submitted_tasks, True, None))

    def _load_wait_worker(self) -> None:
        wait_queue = self._load_wait_queue
        assert wait_queue is not None
        while (item := wait_queue.get()) is not None:
            work, tasks, submit_ok, submit_error = item
            landed = submit_ok
            unquiesced = submit_error
            require_quiescence = getattr(self, "_protect_prefetch_targets", False)
            wait_tasks = (
                self.adapter.wait_until_quiescent
                if require_quiescence
                else self.adapter.wait
            )
            try:
                wait_tasks(tasks)
            except UnquiescedTransferError as error:
                landed = False
                if unquiesced is None:
                    unquiesced = error
                logger.exception(
                    "[dp_rank=%d attn_dp_rank=%d tp_rank=%d] "
                    "[CacheLoad] layerwise_load_wait_unquiesced session=%s layers=%s",
                    self._dp_rank,
                    self._attn_dp_rank,
                    self._tp_rank,
                    work.session_id,
                    work.layer_ids,
                )
            except BaseException:
                landed = False
                logger.exception(
                    "[dp_rank=%d attn_dp_rank=%d tp_rank=%d] "
                    "[CacheLoad] layerwise_load_wait_failed session=%s layers=%s",
                    self._dp_rank,
                    self._attn_dp_rank,
                    self._tp_rank,
                    work.session_id,
                    work.layer_ids,
                )
            finally:
                if not work.future.done():
                    _complete_transfer_future(work.future, landed, unquiesced)
                wait_queue.task_done()
            del item, work, tasks
        wait_queue.task_done()

    def cancel_queued_load(self, rid: str) -> bool:
        return self._pending_loads.pop(rid, None) is not None

    def num_completed_loads(self) -> int:
        return self._completed_loads.qsize()

    def pop_completed_load(self) -> list[str]:
        return self._completed_loads.get_nowait()

    def _freeze_gc_once(self) -> None:
        if not self._gc_frozen:
            freeze_gc("UCM direct linker")
            self._gc_frozen = True

    def _record_transfer_events(self) -> list[object]:
        record_ready = getattr(self, "record_transfer_ready", None)
        if record_ready is not None:
            return record_ready().events

        # Fall back when this SGLang build has no record_transfer_ready helper.
        indices_ready = device_module.Event()
        indices_ready.record()
        events = [indices_ready]
        if self.forward_stream is not None:
            forward_done = device_module.Event()
            forward_done.record(self.forward_stream)
            events.append(forward_done)
        return events

    def _wait_transfer_events(self, events: list[object]) -> int:
        # Address preparation reads indices on CPU. Only the dependency on
        # earlier device-page use can be delegated to Cache's copy streams.
        events[0].synchronize()
        if len(events) == 1:
            return 0
        forward_done = events[1]
        if getattr(self.adapter, "supports_transfer_prerequisite", False):
            handle = int(getattr(forward_done, "cuda_event", 0) or 0)
            if handle:
                return handle
        forward_done.synchronize()
        return 0

    def start_layer_wise_loading(self) -> int:
        if not self._pending_loads:
            return -1
        pending = self._pending_loads
        self._pending_loads = {}
        self._freeze_gc_once()
        counter_index = self.layer_done_counter.update_producer()
        if self._requires_load_finish:
            self._load_results[counter_index] = Future()
        ready_events = self._record_transfer_events()
        self._load_queue.put((counter_index, pending, ready_events))
        return counter_index

    def finish_layer_wise_loading(self, counter_index: int) -> bool:
        if counter_index < 0:
            return True
        result = self._load_results[counter_index]
        try:
            landed = result.result()
            return self.layer_done_counter.finish(counter_index) and landed
        finally:
            self._load_results.pop(counter_index, None)

    def _load_worker(self) -> None:
        logged_completion = False
        owned_layers = getattr(self, "_owned_layers", None)
        layer_split = owned_layers is not None
        while True:
            task = self._load_queue.get()
            try:
                if task is None:
                    return
                if isinstance(task, _LayerLoadWork):
                    self._handle_layer_load_work(task)
                    continue
                prefetch = isinstance(task, _PrefetchLoad)
                if prefetch:
                    if not task.future.set_running_or_notify_cancel():
                        continue
                    counter_index = -1
                    pending = {"prefetch": task.transfers}
                    ready_events = task.ready_events
                else:
                    counter_index, pending, ready_events = task
                landed = True
                unquiesced = None
                active_layer = -1
                reported_failure = False

                def report_failure(
                    error, *, prefetch=prefetch, counter_index=counter_index
                ):
                    nonlocal reported_failure
                    if reported_failure:
                        return
                    reported_failure = True
                    if not prefetch:
                        self.layer_done_counter.fail(counter_index, error)
                    self._report_layer_split_failure(error)

                try:
                    prerequisite_handle = self._wait_transfer_events(ready_events)
                    page_transfers = [
                        transfer
                        for request in pending.values()
                        for transfer in self._page_transfers(
                            request, for_io=True, lazy_addresses=True
                        )
                    ]
                    prepared_transfers = self.adapter.prepare_load(page_transfers)
                    # Keep submitting without blocking on an earlier layer.
                    # Reap ready layers between submissions so the first layer
                    # can start computing before the entire batch is submitted.
                    in_flight: dict[int, list[Any]] = {}
                    next_complete = 0
                    require_quiescence = prefetch and getattr(
                        self, "_protect_prefetch_targets", False
                    )
                    wait_tasks = (
                        self.adapter.wait_until_quiescent
                        if require_quiescence
                        else self.adapter.wait
                    )
                    submit_options = {}
                    if require_quiescence:
                        submit_options["require_quiescence"] = True
                    if layer_split:
                        submit_options["on_submit_error"] = report_failure
                    try:
                        for layer in (
                            owned_layers if layer_split else range(self.num_layers)
                        ):
                            active_layer = layer
                            in_flight[layer] = self.adapter.submit_prepared_load_layer(
                                prepared_transfers,
                                layer,
                                prerequisite_handle=prerequisite_handle,
                                **submit_options,
                            )
                            if layer_split:
                                continue
                            while next_complete <= layer:
                                active_layer = next_complete
                                tasks = in_flight[next_complete]
                                if not logged_completion and tasks:
                                    logger.info(
                                        "[CacheIO] op=layerwise_get completion=check_then_wait "
                                        "cp_rank=%d tp_rank=%d batch=%d layer=%d prefetch=%s",
                                        self._attn_cp_rank,
                                        self._tp_rank,
                                        counter_index,
                                        next_complete,
                                        prefetch,
                                    )
                                    logged_completion = True
                                if not all(self.adapter.check(t) for t in tasks):
                                    break
                                wait_tasks(in_flight.pop(next_complete))
                                if not prefetch:
                                    self.layer_done_counter.complete(
                                        counter_index, next_complete
                                    )
                                next_complete += 1

                        while in_flight:
                            active_layer = next(iter(in_flight))
                            tasks = in_flight.pop(active_layer)
                            if layer_split and not logged_completion and tasks:
                                logger.info(
                                    "[CacheIO] op=layerwise_get completion=direct_wait "
                                    "cp_rank=%d tp_rank=%d batch=%d layer=%d prefetch=%s",
                                    self._attn_cp_rank,
                                    self._tp_rank,
                                    counter_index,
                                    active_layer,
                                    prefetch,
                                )
                                logged_completion = True
                            wait_tasks(tasks)
                            if not prefetch:
                                self.layer_done_counter.complete(
                                    counter_index, active_layer
                                )
                    except BaseException as error:
                        if layer_split:
                            report_failure(error)
                        raise
                    finally:
                        # A failed submit or wait must not leave prefetched
                        # tasks writing into device slots after this batch ends.
                        for drain_layer, tasks in in_flight.items():
                            try:
                                wait_tasks(tasks)
                            except Exception as error:
                                if (
                                    require_quiescence
                                    and isinstance(error, UnquiescedTransferError)
                                    and unquiesced is None
                                ):
                                    unquiesced = error
                                logger.exception(
                                    "[dp_rank=%d attn_dp_rank=%d tp_rank=%d] "
                                    "[CacheLoad] cleanup_failed request_ids=%s "
                                    "load_batch_id=%d layer=%d",
                                    self._dp_rank,
                                    self._attn_dp_rank,
                                    self._tp_rank,
                                    list(pending),
                                    counter_index,
                                    drain_layer,
                                )
                except BaseException as error:
                    landed = False
                    if isinstance(error, UnquiescedTransferError):
                        unquiesced = error
                    if layer_split:
                        report_failure(error)
                    elif not prefetch:
                        self.layer_done_counter.fail(counter_index, error)
                    logger.exception(
                        "[dp_rank=%d attn_dp_rank=%d tp_rank=%d] "
                        "[CacheLoad] load_failed load_batch_id=%d "
                        "layer=%d requests=%d request_ids=%s",
                        self._dp_rank,
                        self._attn_dp_rank,
                        self._tp_rank,
                        counter_index,
                        active_layer,
                        len(pending),
                        list(pending),
                    )
                finally:
                    if prefetch:
                        _complete_transfer_future(task.future, landed, unquiesced)
                    elif self._requires_load_finish:
                        self._load_results[counter_index].set_result(landed)
                    elif landed or not layer_split:
                        self._completed_loads.put(list(pending))
                    if layer_split and not prefetch:
                        self.layer_done_counter.load_finished(counter_index)
            finally:
                self._load_queue.task_done()

    def _report_layer_split_failure(self, error: BaseException) -> None:
        logger.error("UCM DSA layer split worker failed: %s", error)
        # The peer may be blocked in a CP collective. Use SGLang's worker
        # supervisor signal, which is independent of that communicator.
        os.kill(os.getppid(), signal.SIGQUIT)

    def _partition_offload(self, expanded: list[PoolTransfer]) -> list[PoolTransfer]:
        # Empty transfers cannot be dumped or supply a tail key for owner selection.
        if not all(transfer.keys for transfer in expanded):
            expanded = [transfer for transfer in expanded if transfer.keys]
        if not expanded:
            return []
        if len(self._dump_ranks) == 1:
            return expanded if self._tp_rank == self._dump_ranks[0] else []

        rank_index = self._dump_ranks.index(self._tp_rank)
        rank_count = len(self._dump_ranks)
        selected = []
        index_views: dict[tuple[int, int, int], torch.Tensor] = {}
        tail_owner = None
        for transfer in expanded:
            entry = self.pools[transfer.name]
            if entry.indices_from_pool != PoolName.KV:
                if tail_owner is None:
                    # Keep every auxiliary pool at a node boundary together.
                    # Prefer a nonempty KV tail key; otherwise use an auxiliary
                    # tail key. The choice is independent of local GPU addresses.
                    key_transfer = min(
                        expanded,
                        key=lambda t: (
                            self.pools[t.name].indices_from_pool != PoolName.KV,
                            str(t.name),
                        ),
                    )
                    digest = hashlib.sha256(
                        key_transfer.keys[-1].encode("utf-8")
                    ).digest()
                    tail_owner = self._dump_ranks[
                        int.from_bytes(digest[:8], "little") % rank_count
                    ]
                if self._tp_rank == tail_owner:
                    selected.append(transfer)
                continue

            pages = len(transfer.keys)
            start = pages * rank_index // rank_count
            end = pages * (rank_index + 1) // rank_count
            if start == end:
                continue
            if start == 0 and end == pages:
                selected.append(transfer)
                continue
            # Slice complete physical pages before any CPU snapshot. Reuse the
            # view when KV/indexer pools share the same source and page range.
            indices = transfer.host_indices
            first, last = start * entry.page_size, end * entry.page_size
            view_key = (id(indices), first, last)
            if view_key not in index_views:
                index_views[view_key] = indices.reshape(-1)[first:last]
            selected.append(
                replace(
                    transfer,
                    keys=transfer.keys[start:end],
                    host_indices=index_views[view_key],
                )
            )
        return selected

    def offload(
        self, transfers: list[PoolTransfer], session_id: str | None = None
    ) -> bool:
        # Newer SGLang passes session ownership for optional backend
        # attribution. UCM block identities are independent of that hint.
        del session_id
        expanded = self._expand(transfers, allow_partial=True)
        if not expanded:
            return False
        self._freeze_gc_once()
        selected = self._partition_offload(expanded)
        if getattr(self, "_owned_layers", None) == ():
            selected = []
        if not selected:
            # Empty ranks still occupy their position in the node-result FIFO.
            self._offload_queue.put(_OffloadWork([], []))
            return True
        ready_events = self._record_transfer_events()
        keys: tuple[str, ...] = ()
        receipt: Future[bool] | None = None
        if getattr(self, "_track_pd_writes", False):
            # wait_pc_keys tracks page hashes via the primary KV pool.
            keys = tuple(
                key
                for transfer in selected
                if transfer.name == PoolName.KV
                for key in transfer.keys
            )
            if keys:
                receipt = Future()
                with self._pc_lock:
                    for key in keys:
                        self._inflight_pc_keys.setdefault(key, set()).add(receipt)
        self._offload_queue.put(
            _OffloadWork(selected, ready_events, pc_keys=keys, pc_receipt=receipt)
        )
        return True

    def configure_pd_role(self, *, is_prefill: bool) -> None:
        """Enable role-specific PD write tracking and quiescence protection."""
        self._track_pd_writes = is_prefill
        self._protect_pc_write_sources = is_prefill
        self._protect_prefetch_targets = not is_prefill

    def _collect_pc_waiters(
        self, page_hashes: list[str]
    ) -> tuple[set[Future[bool]], list[str]]:
        if getattr(self, "_owned_layers", None) == ():
            return set(), []
        pending: set[Future[bool]] = set()
        committed: list[str] = []
        with self._pc_lock:
            for key in page_hashes:
                receipts = self._inflight_pc_keys.get(key)
                if receipts:
                    pending.update(receipts)
                else:
                    committed.append(key)
        return pending, committed

    def wait_pc_keys(self, page_hashes: list[str]) -> Future[bool]:
        """Wait for in-flight writes and verify keys that have no local receipt."""
        result: Future[bool] = Future()
        pending, committed = self._collect_pc_waiters(page_hashes)
        committed_ok = True
        if committed:
            transfers = self._expand([PoolTransfer(PoolName.KV, keys=committed)])
            probes = self._page_transfers(transfers, for_io=False)
            hits = self.adapter.lookup(probes, committed) if probes else []
            if not hits or hits[-1] != len(committed):
                committed_ok = False

        lock = threading.Lock()

        def complete(_=None):
            with lock:
                if not result.done() and all(future.done() for future in pending):
                    for future in pending:
                        error = future.exception()
                        if error is not None:
                            result.set_exception(error)
                            return
                    result.set_result(
                        committed_ok and all(future.result() for future in pending)
                    )

        for future in pending:
            future.add_done_callback(complete)
        complete()
        return result

    def offload_async(self, transfers: list[PoolTransfer]) -> Future[bool] | None:
        if self._closed or not self._offload_thread.is_alive():
            return None
        if getattr(self, "_owned_layers", None) == ():
            future: Future[bool] = Future()
            future.set_result(True)
            return future
        expanded = self._expand(transfers, allow_partial=True)
        if not expanded:
            return None
        self._freeze_gc_once()
        future = Future()
        self._offload_queue.put(
            _OffloadWork(expanded, self._record_transfer_events(), future)
        )
        return future

    def _offload_worker(self) -> None:
        # Submit nodes without waiting for earlier Store tasks. Reap completed
        # tasks independently, then publish results in SGLang's node order.
        in_flight: deque[_PendingOffload] = deque()
        layer_puts: deque[_LayerPut] = deque()
        no_task = object()
        next_poll_at = 0.0
        sequence = 0
        logged_completion = False
        layer_split = getattr(self, "_owned_layers", None) is not None

        def submit(pending: _PendingOffload, task: _OffloadWork) -> None:
            nonlocal logged_completion
            expanded, ready_events = task.transfers, task.events
            if not expanded:
                pending.result = True
                return
            protect_source = task.future is not None or getattr(
                self, "_protect_pc_write_sources", False
            )
            pending.protect_source = protect_source
            try:
                prerequisite_handle = self._wait_transfer_events(ready_events)
                pending.transfers = self._page_transfers(expanded, for_io=True)
                quiescence = {"require_quiescence": True} if protect_source else {}
                pending.tasks = self.adapter.submit_offload(
                    pending.transfers,
                    prerequisite_handle=prerequisite_handle,
                    **quiescence,
                )
                if layer_split:
                    if not logged_completion and pending.tasks:
                        logger.info(
                            "[CacheIO] op=ordinary_put completion=direct_wait "
                            "cp_rank=%d tp_rank=%d node_sequence=%d",
                            self._attn_cp_rank,
                            self._tp_rank,
                            pending.sequence,
                        )
                        logged_completion = True
                    if protect_source:
                        self.adapter.wait_until_quiescent(pending.tasks)
                    else:
                        self.adapter.wait(pending.tasks)
                    pending.result = True
            except BaseException as error:
                logger.exception(
                    "UCM offload failed tp_rank=%d node=%d",
                    self._tp_rank,
                    pending.sequence,
                )
                pending.result = False
                if isinstance(error, UnquiescedTransferError):
                    pending.error = error
            else:
                # Keep address arrays and events alive until the tasks are reaped.
                pending.ready_events = ready_events

        def settle_pc_receipt(
            pc_keys: tuple[str, ...],
            pc_receipt: Future[bool] | None,
            success: bool,
            error: BaseException | None,
        ) -> None:
            if pc_receipt is None:
                return
            with self._pc_lock:
                for key in pc_keys:
                    bucket = self._inflight_pc_keys.get(key)
                    if bucket is not None:
                        bucket.discard(pc_receipt)
                        if not bucket:
                            self._inflight_pc_keys.pop(key, None)
            if not pc_receipt.done():
                _complete_transfer_future(pc_receipt, success, error)

        worker_error: BaseException | None = None
        try:
            while True:
                try:
                    task = (
                        self._offload_queue.get(
                            timeout=max(0.0, next_poll_at - time.perf_counter())
                        )
                        if in_flight or layer_puts
                        else self._offload_queue.get()
                    )
                except Empty:
                    task = no_task
                if task is None:
                    # close() enqueues the sentinel after reset() drains work.
                    self._offload_queue.task_done()
                    return

                if isinstance(task, _LayerPut):
                    if self._try_submit_layer(task):
                        self._offload_queue.task_done()
                    else:
                        layer_puts.append(task)
                        next_poll_at = min(
                            next_poll_at,
                            time.perf_counter() + _LAYERWISE_POLL_INTERVAL_S,
                        )
                elif task is not no_task:
                    if (
                        isinstance(task, _OffloadWork)
                        and task.future is not None
                        and not task.future.set_running_or_notify_cancel()
                    ):
                        self._offload_queue.task_done()
                        continue
                    sequence += 1
                    pending = _PendingOffload(sequence, [], [], [])
                    in_flight.append(pending)
                    if isinstance(task, _NodeAck):
                        pending.receipts = task.receipts
                    else:
                        pending.future = task.future
                        pending.pc_keys = task.pc_keys
                        pending.pc_receipt = task.pc_receipt
                        submit(pending, task)

                now = time.perf_counter()
                if (in_flight or layer_puts) and now >= next_poll_at:
                    for _ in range(len(layer_puts)):
                        layer_put = layer_puts.popleft()
                        if self._try_submit_layer(layer_put):
                            self._offload_queue.task_done()
                        else:
                            layer_puts.append(layer_put)
                    for pending in in_flight:
                        if pending.result is not None:
                            continue
                        if (receipts := pending.receipts) is not None:
                            if all(f.done() for f in receipts):
                                for f in receipts:
                                    err = f.exception()
                                    if isinstance(err, UnquiescedTransferError):
                                        pending.error = err
                                        pending.result = False
                                        break
                                    if err is not None or not f.result():
                                        pending.result = False
                                        break
                                if pending.result is None:
                                    pending.result = True
                            continue
                        check_failed = False
                        try:
                            if not logged_completion and pending.tasks:
                                logger.info(
                                    "[CacheIO] op=ordinary_put completion=check_then_wait "
                                    "cp_rank=%d tp_rank=%d node_sequence=%d",
                                    self._attn_cp_rank,
                                    self._tp_rank,
                                    pending.sequence,
                                )
                                logged_completion = True
                            completed = all(
                                self.adapter.check(t) for t in pending.tasks
                            )
                        except BaseException:
                            logger.exception(
                                "UCM offload check failed tp_rank=%d node=%d",
                                self._tp_rank,
                                pending.sequence,
                            )
                            # An error may leave native tasks active. Wait reaps
                            # every handle before tree locks are released.
                            check_failed = True
                            pending.result = False
                            completed = True
                        if not completed:
                            continue
                        if pending.result is None:
                            pending.result = True
                        try:
                            # Check does not consume a task handle. Wait obtains its
                            # final status and releases it after Check reports done.
                            self.adapter.wait(pending.tasks)
                        except BaseException as error:
                            logger.exception(
                                "UCM offload failed tp_rank=%d node=%d",
                                self._tp_rank,
                                pending.sequence,
                            )
                            pending.result = False
                            # check() already gated completion, so a post-check wait()
                            # error from the store binding is a deterministic terminal
                            # status; only check() failures or explicit unquiesced
                            # errors leave quiescence unknown.
                            uncertain = check_failed or isinstance(
                                error, UnquiescedTransferError
                            )
                            if uncertain and pending.protect_source:
                                if isinstance(error, UnquiescedTransferError):
                                    pending.error = error
                                else:
                                    pending.error = UnquiescedTransferError(str(error))
                                    pending.error.__cause__ = error
                        pending.tasks = []
                        pending.transfers = []
                        pending.ready_events = []
                    next_poll_at = time.perf_counter() + (
                        _LAYERWISE_POLL_INTERVAL_S
                        if layer_puts
                        else _OFFLOAD_POLL_INTERVAL_S
                    )

                while in_flight and in_flight[0].result is not None:
                    pending = in_flight.popleft()
                    settle_pc_receipt(
                        pending.pc_keys,
                        pending.pc_receipt,
                        pending.result,
                        pending.error,
                    )
                    if pending.future is None:
                        self._offload_results.put(pending.error or pending.result)
                    elif not pending.future.done():
                        _complete_transfer_future(
                            pending.future, pending.result, pending.error
                        )
                    self._offload_queue.task_done()
                if not in_flight and not layer_puts:
                    next_poll_at = 0.0
        except BaseException as error:
            worker_error = error
            raise
        finally:
            while in_flight:
                pending = in_flight.popleft()
                settle_pc_receipt(
                    pending.pc_keys, pending.pc_receipt, False, worker_error
                )
                if pending.future is not None and not pending.future.done():
                    _complete_transfer_future(pending.future, False, worker_error)
                self._offload_queue.task_done()
            with self._pc_lock:
                remaining_receipts = [
                    receipt
                    for bucket in self._inflight_pc_keys.values()
                    for receipt in bucket
                ]
                self._inflight_pc_keys.clear()
            for receipt in remaining_receipts:
                if not receipt.done():
                    _complete_transfer_future(receipt, False, worker_error)

    def num_completed_offloads(self) -> int:
        return self._offload_results.qsize()

    def pop_completed_offload(self) -> bool:
        result = self._offload_results.get_nowait()
        if isinstance(result, UnquiescedTransferError):
            # Fail the scheduler before its radix cache consumes this completion
            # and releases the source node. Wait has already consumed the handles.
            raise result
        return result

    @staticmethod
    def _drain(queue: Queue) -> None:
        while True:
            try:
                queue.get_nowait()
            except Empty:
                return

    def reset(self) -> None:
        self._lookup_progress.clear()
        self._pending_loads.clear()
        sessions_lock = getattr(self, "_load_sessions_lock", None)
        if sessions_lock is not None:
            with sessions_lock:
                for session in self._load_sessions.values():
                    session.closed = True
                    session.aborted = True
                    for future in session.futures:
                        future.cancel()
                self._load_sessions.clear()
        self._load_queue.join()
        load_wait_queue = getattr(self, "_load_wait_queue", None)
        if load_wait_queue is not None:
            load_wait_queue.join()
        self._load_results.clear()
        self._offload_queue.join()
        self._drain(self._completed_loads)
        self._drain(self._offload_results)
        self.layer_done_counter.reset()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.reset()
        self._stop_workers()
        self.adapter.close()

    def _stop_workers(self) -> None:
        self._load_queue.put(None)
        self._offload_queue.put(None)
        self._load_thread.join()
        load_wait_queue = getattr(self, "_load_wait_queue", None)
        load_wait_thread = getattr(self, "_load_wait_thread", None)
        if load_wait_queue is not None:
            load_wait_queue.put(None)
            if load_wait_thread is not None:
                load_wait_thread.join()
        self._offload_thread.join()


@dataclass
class _LayerwisePutTiming:
    started_at: float
    plan_s: float = 0.0
    linker_prepare_s: float = 0.0
    adapter_prepare_s: float = 0.0
    address_build_s: float = 0.0
    submit_s: float = 0.0
    enqueue_to_submit_max_s: float = 0.0
    store_wait_s: float = 0.0
    submitted_layers: int = 0


@dataclass
class _PdChunkBinding:
    room: int
    chunk_id: int
    start_page: int
    keys: list[str]
    has_tail: bool = False
    is_last: bool = False
    layer_group_size: int = 1
    ready_buffer: list[int] = field(default_factory=list)
    published_layers: set[int] = field(default_factory=set)
    completion: Future[bool] | None = None


@dataclass
class _SavePlan:
    transfers: list[PoolTransfer]
    page_ids: set[int]
    completion: Future[bool]
    queued_layers: set[int] = field(default_factory=set)
    outstanding: int = 0
    forward_success: bool | None = None
    failed: bool = False
    settled: bool = False
    prepared: dict | None = None
    timing: _LayerwisePutTiming | None = None
    error: UnquiescedTransferError | None = None
    pd_bindings: list[_PdChunkBinding] = field(default_factory=list)
    on_layers_ready: Any = None
    pd_failure_notified: bool = False


class LayerwiseSaver:
    def __init__(self, linker: UcmLayerWiseLinker):
        self._linker = linker
        self.producer_index = -1
        self.consumer_index = -1

    def save_layer(self, layer_id: int) -> None:
        self._linker._enqueue_save_layer(self.consumer_index, layer_id)


class UcmLayerWiseLinker(UcmDirectLinker):
    layerwise_save_enabled = True

    def __init__(self, *args, **kwargs):
        self.saver = LayerwiseSaver(self)
        self.save_plans: dict[int, _SavePlan] = {}
        self._save_lock = threading.Lock()
        self.put_wait_queue = Queue()
        # Source-page bookkeeping is accessed only by the cache-owning thread.
        self._page_receipts: dict[str, dict[int, Future[bool]]] = {}
        self._saved_page_keys: dict[int, str] = {}
        self._pinned_pages: set[int] = set()
        self._deferred_free: set[int] = set()
        self.release_source_pages = None
        self._accept_saves = True
        self._logged_layer_put_count = 0
        self._log_put_timing = os.getenv("UCM_LAYERWISE_PUT_TIMING") == "1"
        super().__init__(*args, **kwargs)
        self._save_owner = (
            getattr(self, "_owned_layers", None) != ()
            and self._tp_rank == self._dump_ranks[0]
        )
        self._save_layers = frozenset(
            layer for bundle in self._bundles for layer in bundle.layers
        )
        self.put_wait_thread = threading.Thread(
            target=self._put_wait_worker,
            daemon=True,
            name=f"ucm-put-wait-tp{self._tp_rank}",
        )
        self.put_wait_thread.start()

    def begin_layerwise_save(
        self,
        transfers: list[PoolTransfer],
        *,
        pd_tail_transfers: list[PoolTransfer] | None = None,
        pd_bindings: list[_PdChunkBinding] | None = None,
        on_layers_ready: Any = None,
    ) -> int:
        if not self._accept_saves:
            return -1
        timing = (
            _LayerwisePutTiming(time.perf_counter())
            if self._log_put_timing and self._save_owner
            else None
        )
        completion = Future()
        new_pages = set()
        registrations = {}
        by_pool: dict[PoolName, list[PoolTransfer]] = {}
        for transfer in transfers:
            slots = transfer.device_indices.reshape(-1, self.page_size)
            page_ids = (slots[:, 0] // self.page_size).tolist()
            positions = []
            for position, (key, page_id) in enumerate(
                zip(transfer.keys, page_ids, strict=True)
            ):
                receipts = self._page_receipts.get(key)
                if key in registrations:
                    receipt = next(iter(registrations[key].values()))
                elif receipts:
                    receipt = next(iter(receipts.values()))
                else:
                    receipt = completion
                    new_pages.add(page_id)
                    positions.append(position)
                registrations.setdefault(key, {})[page_id] = receipt
            if positions and self._save_owner:
                selected = replace(
                    transfer,
                    keys=[transfer.keys[i] for i in positions],
                    device_indices=slots[positions].reshape(-1),
                )
                for item in self._expand([selected]):
                    by_pool.setdefault(item.name, []).append(item)

        # PD tail pages (pd_tmp_{room}_tail) are pinned for source protection
        # and written layer-wise, but never enter PC _page_receipts.
        for transfer in pd_tail_transfers or ():
            slots = transfer.device_indices.reshape(-1, self.page_size)
            page_ids = (slots[:, 0] // self.page_size).tolist()
            new_pages.update(page_ids)
            if self._save_owner:
                for item in self._expand([transfer]):
                    by_pool.setdefault(item.name, []).append(item)

        expanded = []
        merged_indices = {}
        for items in by_pool.values():
            if len(items) == 1:
                expanded.append(items[0])
                continue
            # DSA KV and Indexer often refer to the same request slot tensors.
            sources = tuple(id(item.host_indices) for item in items)
            if sources not in merged_indices:
                merged_indices[sources] = torch.cat(
                    [item.host_indices for item in items]
                )
            expanded.append(
                replace(
                    items[0],
                    keys=[key for item in items for key in item.keys],
                    host_indices=merged_indices[sources],
                )
            )
        for key, receipts in registrations.items():
            self._page_receipts.setdefault(key, {}).update(receipts)
            self._saved_page_keys.update((page_id, key) for page_id in receipts)
        if not new_pages:
            return -1

        bindings = list(pd_bindings) if pd_bindings else []
        for binding in bindings:
            binding.completion = completion
        self._pinned_pages.update(new_pages)
        self.saver.producer_index += 1
        index = self.saver.producer_index
        with self._save_lock:
            if timing is not None:
                timing.plan_s = time.perf_counter() - timing.started_at
            self.save_plans[index] = _SavePlan(
                expanded,
                new_pages,
                completion,
                timing=timing,
                pd_bindings=bindings,
                on_layers_ready=on_layers_ready,
            )
        return index

    def get_layerwise_receipts(self, page_keys) -> set[Future[bool]]:
        return {
            receipt
            for key in page_keys
            for receipt in self._page_receipts.get(key, {}).values()
        }

    def _collect_pc_waiters(
        self, page_hashes: list[str]
    ) -> tuple[set[Future[bool]], list[str]]:
        if getattr(self, "_owned_layers", None) == ():
            return set(), []
        pending, remaining = super()._collect_pc_waiters(page_hashes)
        committed: list[str] = []
        for key in remaining:
            receipts = self._page_receipts.get(key)
            if receipts:
                pending.update(receipts.values())
            else:
                committed.append(key)
        return pending, committed

    def _enqueue_save_layer(self, index: int, layer_id: int) -> None:
        if index < 0 or layer_id not in self._save_layers:
            return
        plan = self.save_plans[index]
        # The forward thread is the sole producer of layer callbacks.
        if layer_id in plan.queued_layers:
            return
        event = None
        if self._save_owner:
            event = device_module.Event()
            event.record()
        with self._save_lock:
            plan.queued_layers.add(layer_id)
            plan.outstanding += 1
        enqueued_at = time.perf_counter() if plan.timing is not None else None
        self._offload_queue.put(_LayerPut(index, layer_id, event, enqueued_at))

    def finish_forward(self, save_index: int, success: bool) -> None:
        callbacks: list[tuple[_PdChunkBinding, list[int], bool, BaseException | None]] = (
            []
        )
        with self._save_lock:
            plan = self.save_plans[save_index]
            plan.forward_success = success
            if (
                not success
                and self._save_owner
                and plan.pd_bindings
                and plan.on_layers_ready is not None
                and not plan.pd_failure_notified
            ):
                plan.pd_failure_notified = True
                err = RuntimeError("UCM layerwise prefill forward failed")
                for binding in plan.pd_bindings:
                    callbacks.append((binding, [], False, err))
            result = self._save_result(plan)
            on_layers_ready = plan.on_layers_ready
        for binding, layers, ok, err in callbacks:
            try:
                on_layers_ready(binding, layers, ok, err)
            except Exception:
                logger.exception(
                    "UCM PD layerwise failure callback failed room=%s chunk=%s",
                    binding.room,
                    binding.chunk_id,
                )
        if result is not None:
            self._publish_save_result(save_index, plan, result)

    def _save_result(self, plan: _SavePlan) -> bool | None:
        # Called with the state lock held. Future callbacks run outside it.
        if plan.settled or plan.forward_success is None or plan.outstanding:
            return None
        plan.settled = True
        return (
            plan.forward_success
            and not plan.failed
            and plan.queued_layers == self._save_layers
        )

    def _finish_save_layer(
        self,
        index: int,
        success: bool,
        error: UnquiescedTransferError | None = None,
        *,
        layer_id: int | None = None,
    ) -> None:
        callbacks: list[tuple[_PdChunkBinding, list[int], bool, BaseException | None]] = (
            []
        )
        with self._save_lock:
            plan = self.save_plans[index]
            plan.failed |= not success
            if error is not None and plan.error is None:
                plan.error = error
            plan.outstanding -= 1
            if (
                self._save_owner
                and plan.pd_bindings
                and plan.on_layers_ready is not None
            ):
                if success and not plan.failed and layer_id is not None:
                    total_owned = len(self._save_layers)
                    for binding in plan.pd_bindings:
                        if layer_id in binding.published_layers:
                            continue
                        binding.ready_buffer.append(layer_id)
                        total_ready = len(binding.published_layers) + len(
                            binding.ready_buffer
                        )
                        if (
                            len(binding.ready_buffer) >= binding.layer_group_size
                            or total_ready >= total_owned
                        ):
                            flushed = list(binding.ready_buffer)
                            binding.ready_buffer.clear()
                            binding.published_layers.update(flushed)
                            callbacks.append((binding, flushed, True, None))
                elif not success and not plan.pd_failure_notified:
                    plan.pd_failure_notified = True
                    cb_err = error or RuntimeError(
                        f"UCM layerwise PUT failed batch={index} layer={layer_id}"
                    )
                    for binding in plan.pd_bindings:
                        callbacks.append((binding, [], False, cb_err))
            result = self._save_result(plan)
            on_layers_ready = plan.on_layers_ready
        for binding, layers, ok, err in callbacks:
            try:
                on_layers_ready(binding, layers, ok, err)
            except Exception:
                logger.exception(
                    "UCM PD layerwise callback failed room=%s chunk=%s layers=%s",
                    binding.room,
                    binding.chunk_id,
                    layers,
                )
        if result is not None:
            self._publish_save_result(index, plan, result)

    def _publish_save_result(self, index: int, plan: _SavePlan, result: bool) -> None:
        timing = plan.timing
        finished_at = time.perf_counter() if timing is not None else 0.0
        _complete_transfer_future(plan.completion, result, plan.error)
        if timing is not None:
            logger.info(
                "[LayerwisePutTiming] cp_rank=%d tp_rank=%d batch=%d pages=%d "
                "queued_layers=%d submitted_layers=%d success=%s "
                "plan_ms=%.3f linker_prepare_ms=%.3f adapter_prepare_ms=%.3f "
                "address_build_ms_sum=%.3f adapter_submit_ms_sum=%.3f "
                "enqueue_to_submit_ms_max=%.3f store_wait_ms_sum=%.3f batch_ms=%.3f",
                self._attn_cp_rank,
                self._tp_rank,
                index,
                len(plan.page_ids),
                len(plan.queued_layers),
                timing.submitted_layers,
                result,
                timing.plan_s * 1000,
                timing.linker_prepare_s * 1000,
                timing.adapter_prepare_s * 1000,
                timing.address_build_s * 1000,
                timing.submit_s * 1000,
                timing.enqueue_to_submit_max_s * 1000,
                timing.store_wait_s * 1000,
                (finished_at - timing.started_at) * 1000,
            )

    def _try_submit_layer(self, work: _LayerPut) -> bool:
        if not self._save_owner:
            self._finish_save_layer(work.save_index, True, layer_id=work.layer_id)
            return True
        plan = self.save_plans[work.save_index]
        event = work.ready_event
        timing = plan.timing
        if plan.prepared is None:
            try:
                started_at = time.perf_counter() if timing is not None else 0.0
                transfers = self._page_transfers(
                    plan.transfers, for_io=True, lazy_addresses=True, put_timing=timing
                )
                if timing is not None:
                    prepared_at = time.perf_counter()
                    timing.linker_prepare_s = prepared_at - started_at
                plan.prepared = self.adapter.prepare_offload(transfers)
                if timing is not None:
                    timing.adapter_prepare_s = time.perf_counter() - prepared_at
            except Exception:
                logger.exception(
                    "UCM layerwise address preparation failed batch=%d", work.save_index
                )
                plan.prepared = {}
        if work.layer_id not in plan.prepared:
            self._finish_save_layer(work.save_index, False, layer_id=work.layer_id)
            return True
        try:
            handle = 0
            if self.adapter.supports_transfer_prerequisite:
                handle = int(getattr(event, "cuda_event", 0) or 0)
            if not handle and not event.query():
                return False
            if timing is not None:
                submit_at = time.perf_counter()
                address_before = timing.address_build_s
                if work.enqueued_at is not None:
                    timing.enqueue_to_submit_max_s = max(
                        timing.enqueue_to_submit_max_s, submit_at - work.enqueued_at
                    )
            tasks, error = self.adapter.submit_prepared_offload_layer(
                plan.prepared, work.layer_id, prerequisite_handle=handle
            )
            if timing is not None:
                address_s = timing.address_build_s - address_before
                timing.submit_s += time.perf_counter() - submit_at - address_s
                timing.submitted_layers += bool(tasks)
        except Exception:
            logger.exception(
                "UCM layerwise PUT failed batch=%d layer=%d",
                work.save_index,
                work.layer_id,
            )
            self._finish_save_layer(work.save_index, False, layer_id=work.layer_id)
            return True
        if error is not None:
            logger.error(
                "UCM layerwise PUT submit failed batch=%d layer=%d",
                work.save_index,
                work.layer_id,
                exc_info=error,
            )
        if tasks:
            self.put_wait_queue.put((work, tasks, error is None))
            if (
                error is None
                and self._logged_layer_put_count < _LAYERWISE_PUT_LOG_LIMIT
            ):
                logger.info(
                    "UCM layerwise saver submitted%s PUT: tp_rank=%d batch=%d layer=%d pages=%d",
                    " first" if self._logged_layer_put_count == 0 else "",
                    self._tp_rank,
                    work.save_index,
                    work.layer_id,
                    len(plan.page_ids),
                )
                self._logged_layer_put_count += 1
        else:
            self._finish_save_layer(work.save_index, False, layer_id=work.layer_id)
        return True

    def _put_wait_worker(self) -> None:
        logged_store_wait = False
        while (item := self.put_wait_queue.get()) is not None:
            work, tasks, success = item
            timing = self.save_plans[work.save_index].timing
            wait_at = time.perf_counter() if timing is not None else 0.0
            wait_error: UnquiescedTransferError | None = None
            try:
                if not logged_store_wait:
                    logger.info(
                        "[CacheIO] op=layerwise_put completion=direct_wait "
                        "cp_rank=%d tp_rank=%d batch=%d layer=%d",
                        self._attn_cp_rank,
                        self._tp_rank,
                        work.save_index,
                        work.layer_id,
                    )
                    logged_store_wait = True
                if getattr(self, "_protect_pc_write_sources", False):
                    self.adapter.wait_until_quiescent(tasks)
                else:
                    self.adapter.wait(tasks)
            except UnquiescedTransferError as error:
                logger.exception(
                    "UCM layerwise PUT wait unquiesced batch=%d layer=%d",
                    work.save_index,
                    work.layer_id,
                )
                success = False
                wait_error = error
            except Exception:
                logger.exception(
                    "UCM layerwise PUT wait failed batch=%d layer=%d",
                    work.save_index,
                    work.layer_id,
                )
                success = False
            if timing is not None:
                timing.store_wait_s += time.perf_counter() - wait_at
            self._finish_save_layer(
                work.save_index, success, error=wait_error, layer_id=work.layer_id
            )
            self.put_wait_queue.task_done()
            del item, work, tasks
        self.put_wait_queue.task_done()

    def offload(
        self, transfers: list[PoolTransfer], session_id: str | None = None
    ) -> bool:
        if not self._accept_saves:
            return False
        kv = next(
            (transfer for transfer in transfers if transfer.name == PoolName.KV), None
        )
        if (
            kv is None
            or not kv.keys
            or not any(key in self._page_receipts for key in kv.keys)
        ):
            return super().offload(transfers, session_id)
        slots = kv.device_indices.reshape(-1, self.page_size)
        page_ids = (slots[:, 0] // self.page_size).tolist()
        receipts = [
            self._page_receipts[key][page_id]
            for key, page_id in zip(kv.keys, page_ids, strict=True)
            if self._saved_page_keys.get(page_id) == key
        ]
        if not receipts:
            return super().offload(transfers, session_id)
        if len(receipts) != len(kv.keys):
            return False
        self._freeze_gc_once()
        self._offload_queue.put(_NodeAck(set(receipts)))
        return True

    def filter_free_pages(self, page_ids: list[int]) -> list[int]:
        released = []
        for page_id in page_ids:
            if page_id in self._pinned_pages:
                self._deferred_free.add(page_id)
                continue
            if (key := self._saved_page_keys.pop(page_id, None)) is not None:
                receipts = self._page_receipts[key]
                del receipts[page_id]
                if not receipts:
                    del self._page_receipts[key]
            released.append(page_id)
        return released

    def has_saved_pages(self) -> bool:
        return bool(self._saved_page_keys)

    def deferred_source_tokens(self) -> int:
        return len(self._deferred_free) * self.page_size

    def num_completed_saves(self) -> int:
        count = 0
        for plan in self.save_plans.values():
            if not plan.completion.done():
                break
            count += 1
        return count

    def take_completed_saves(self, count: int) -> list[bool]:
        return [
            plan.completion.result() for plan in list(self.save_plans.values())[:count]
        ]

    def commit_completed_saves(self, count: int) -> None:
        released = set()
        with self._save_lock:
            for index in list(self.save_plans)[:count]:
                plan = self.save_plans.pop(index)
                self._pinned_pages.difference_update(plan.page_ids)
                released.update(plan.page_ids & self._deferred_free)
        if released:
            self._deferred_free.difference_update(released)
            self.release_source_pages(self.filter_free_pages(sorted(released)))

    def reset(self) -> None:
        self._accept_saves = False
        for index, plan in self.save_plans.items():
            if plan.forward_success is None:
                self.finish_forward(index, False)
        super().reset()
        self.put_wait_queue.join()
        self.commit_completed_saves(len(self.save_plans))
        self._page_receipts.clear()
        self._saved_page_keys.clear()
        self._accept_saves = not self._closed

    def _stop_workers(self) -> None:
        super()._stop_workers()
        self.put_wait_queue.put(None)
        self.put_wait_thread.join()
