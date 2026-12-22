# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Shared-store PD transport for SGLang 0.5.21."""

from __future__ import annotations

import ctypes
import json
import logging
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass, field

import numpy as np
import torch
import zmq
from sglang.srt.disaggregation.base import KVArgs, KVPoll
from sglang.srt.disaggregation.base.conn import KVTransferDestination
from sglang.srt.disaggregation.common.conn import (
    CommonKVBootstrapServer,
    CommonKVManager,
    CommonKVReceiver,
    CommonKVSender,
    KVTransferError,
)
from sglang.srt.disaggregation.utils import DisaggregationMode
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.utils import get_storage_hash_str
from sglang.srt.utils.network import NetworkAddress

from ucm.integration.sglang.layerwise_load_session import (
    LayerwiseLoadSessionManager,
    parse_pd_layerwise_config,
)
from ucm.integration.sglang.offload_write_tracker import OffloadWriteTracker
from ucm.integration.sglang.ucm_direct_linker import _PdChunkBinding

logger = logging.getLogger(__name__)


class UcmKVArgs(KVArgs):
    def bind_scheduler(self, scheduler, metadata_buffers):
        self.tree_cache = scheduler.tree_cache
        wrapper = getattr(self.tree_cache, "linker", None)
        self.linker_wrapper = wrapper
        self.shared_linker = getattr(wrapper, "cache_linker", None)
        if not (
            callable(getattr(self.shared_linker, "prefetch", None))
            and callable(getattr(self.shared_linker, "offload", None))
        ):
            raise TypeError("UCM PD requires the shared UcmDirectLinker on P and D")
        self.bootstrap_room_pointer = metadata_buffers.bootstrap_room.data_ptr()
        if metadata_buffers.bootstrap_room.device.type != "cpu":
            raise ValueError("UCM PD requires host metadata buffers")
        self.schedule_stream = scheduler.schedule_stream
        self.forward_stream = scheduler.forward_stream
        self.device = self.tree_cache.token_to_kv_pool_allocator.device
        if torch.device(self.device).type != "cuda":
            raise ValueError("UCM PD requires CUDA KV pools")
        if len(self.tree_cache.components) != 1 or self.tree_cache.tree_core.is_eagle:
            raise ValueError("UCM PD requires an unsharded full-attention radix tree")


@dataclass
class _PrefillRoom:
    created: float = field(default_factory=time.monotonic)
    controls: set[tuple[str, int]] = field(default_factory=set)
    subscribers: set[tuple[str, int]] = field(default_factory=set)
    chunks: list[_OffloadChunk] = field(default_factory=list)
    prefix: int | None = None
    required_controls: int = 0
    required_subscribers: int = 0
    published: int = 0
    aborted: bool = False
    layerwise_mode: str = "none"
    layer_granularity: int = 1
    planned_pages: int = 0
    layer_failures: list[tuple[int, str]] = field(default_factory=list)

    def cancel_handoff(self):
        self.aborted = True
        for chunk in self.chunks:
            if not chunk.layerwise:
                # The linker still owns the PC writes, which can serve other rooms.
                chunk.full = None
            if chunk.tail is not None:
                chunk.tail.cancel()


@dataclass
class _OffloadChunk:
    start: int
    keys: list[str]
    full: Future | None
    tail: Future | None
    last: bool
    aux_index: int | None
    chunk_id: int | None = None
    layerwise: bool = False
    save_index: int = -1
    send_bound: bool = True


@dataclass
class _DecodeChunkSession:
    chunk_id: int
    session_id: str
    start: int
    end: int
    keys: tuple[str, ...]
    expected_layers: frozenset[int]
    layer_futures: dict[int, Future] = field(default_factory=dict)
    closed: bool = False

    def unique_futures(self) -> list[Future]:
        seen: set[int] = set()
        result: list[Future] = []
        for future in self.layer_futures.values():
            fid = id(future)
            if fid not in seen:
                seen.add(fid)
                result.append(future)
        return result


@dataclass
class _DecodeRoom:
    slots: torch.Tensor
    events: list
    aux_index: int
    expected_senders: int = 1
    chunks: dict[int, Future] = field(default_factory=dict)
    chunk_acks: dict[int, set[int]] = field(default_factory=dict)
    chunk_meta: dict[int, tuple[int, tuple[str, ...]]] = field(default_factory=dict)
    ranges: dict[int, tuple[int, int]] = field(default_factory=dict)
    total_chunks: int | None = None
    aux_written: bool = False
    aborted: bool = False
    layerwise_mode: str = "none"
    chunk_sessions: dict[int, _DecodeChunkSession] = field(default_factory=dict)


class UcmKVManager(CommonKVManager):
    supports_deferred_decode_kv_release = True

    def __init__(self, args, disaggregation_mode, server_args, is_mla_backend=False):
        self.linker = args.shared_linker
        self.is_dsa_layer_split = (
            getattr(self.linker, "_owned_layers", None) is not None
        )
        config = self.linker.adapter._store_config
        if str(config.get("store_pipeline", "")).strip().upper() != "ASU":
            raise ValueError("UCM PD requires store_pipeline=ASU")
        wait_timeout_ms = int(config.get("asu_wait_timeout_ms", 0) or 0)
        if wait_timeout_ms < 5000:
            logger.warning(
                "UCM PD with ASU recommends asu_wait_timeout_ms >= 5000 (got %s); "
                "short wait timeouts may release KV buffers while native I/O is still active.",
                config.get("asu_wait_timeout_ms", "default"),
            )
        if args.num_draft_entries:
            raise ValueError("UCM PD cannot hand off separately allocated draft KV")
        if disaggregation_mode == DisaggregationMode.PREFILL:
            self.write_tracker: OffloadWriteTracker | None = OffloadWriteTracker(
                args.linker_wrapper
            ).attach()
            self.layerwise_loader: LayerwiseLoadSessionManager | None = None
        else:
            self.write_tracker = None
            self.layerwise_loader = LayerwiseLoadSessionManager(self.linker).attach()
        self.pd_layerwise_mode, self.pd_layerwise_granularity = (
            parse_pd_layerwise_config(config)
        )
        if disaggregation_mode == DisaggregationMode.PREFILL:
            self.supports_pd_layerwise = self.pd_layerwise_mode == "pipeline" and (
                callable(getattr(self.linker, "begin_layerwise_save", None))
            )
        else:
            self.supports_pd_layerwise = self.pd_layerwise_mode == "pipeline"
        args.tree_cache._ucm_pd_manager = self
        super().__init__(args, disaggregation_mode, server_args, is_mla_backend)
        layer_split_prefill = (
            disaggregation_mode == DisaggregationMode.PREFILL
            and self.is_mla_backend
            and self.is_dsa_layer_split
            and self.attn_tp_size == 1
        )
        if (
            self.pp_size != 1
            or self.dcp_size != 1
            or (
                self.attn_cp_size > 1
                and self.enable_all_cp_ranks_for_transfer
                and not layer_split_prefill
            )
        ):
            raise ValueError(
                "UCM PD requires PP=1, DCP=1 and either a single authoritative CP rank "
                "or MLA DSA layer-split Prefill with attn_tp_size=1"
            )
        if (
            disaggregation_mode == DisaggregationMode.DECODE
            and not self.enable_deferred_decode_kv_release
        ):
            raise ValueError("UCM PD requires deferred Decode KV release")
        self._kv_replica_factor = 1
        self._room_lock = threading.Lock()
        self.prefill_rooms: dict[int, _PrefillRoom] = {}
        self.decode_rooms: dict[int, _DecodeRoom] = {}
        self.room_pointer_index = args.aux_data_ptrs.index(args.bootstrap_room_pointer)
        self._closed = False
        self._prune_after = time.monotonic()

    def is_layerwise_prefill_writer(self) -> bool:
        return (
            getattr(self, "supports_pd_layerwise", False)
            and (not self.is_mla_backend or self.attn_tp_rank == 0)
            and getattr(self.linker, "_owned_layers", None) != ()
        )

    def enqueue_hit_prefix_chunk(
        self, room: int, *, start: int, keys: list[str]
    ) -> None:
        state = self.prefill_rooms.get(room)
        if state is None or state.aborted or not keys:
            return
        chunk_id = len(state.chunks)
        full = self.write_tracker.wait_keys(keys)
        state.chunks.append(
            _OffloadChunk(
                start,
                list(keys),
                full,
                None,
                False,
                None,
                chunk_id=chunk_id,
                layerwise=False,
                send_bound=True,
            )
        )
        state.planned_pages += len(keys)
        self.update_status(room, KVPoll.Transferring)
        # Immediately publish KV_CHUNK_READY if lookup already confirmed ASU hit.
        self.poll_prefill(room, state)

    def prebind_prefill_chunk(
        self,
        room: int,
        *,
        start: int,
        keys: list[str],
        has_tail: bool,
        is_last: bool,
    ) -> _PdChunkBinding:
        state = self.prefill_rooms[room]
        chunk_id = len(state.chunks)
        chunk = _OffloadChunk(
            start,
            list(keys),
            None,
            None,
            is_last,
            None,
            chunk_id=chunk_id,
            layerwise=True,
            send_bound=False,
        )
        state.chunks.append(chunk)
        state.planned_pages += len(keys)
        return _PdChunkBinding(
            room=room,
            chunk_id=chunk_id,
            start_page=start,
            keys=list(keys),
            has_tail=has_tail,
            is_last=is_last,
            layer_group_size=state.layer_granularity,
        )

    def attach_save_index(
        self, bindings: list[_PdChunkBinding], save_index: int
    ) -> None:
        for binding in bindings:
            state = self.prefill_rooms.get(binding.room)
            if state is None or binding.chunk_id >= len(state.chunks):
                continue
            chunk = state.chunks[binding.chunk_id]
            chunk.save_index = save_index
            chunk.full = binding.completion
            self.update_status(binding.room, KVPoll.Transferring)

    def rollback_prebound_chunks(self, bindings: list[_PdChunkBinding]) -> None:
        for binding in reversed(bindings):
            state = self.prefill_rooms.get(binding.room)
            if state is None or binding.chunk_id >= len(state.chunks):
                continue
            chunk = state.chunks[binding.chunk_id]
            if chunk.layerwise and not chunk.send_bound:
                state.chunks.pop(binding.chunk_id)
                state.planned_pages = max(0, state.planned_pages - len(binding.keys))

    def publish_layer_ready(
        self,
        binding: _PdChunkBinding,
        layer_ids: list[int],
        ok: bool,
        error: BaseException | None,
    ) -> None:
        lock = getattr(self, "_room_lock", None)
        if lock is not None:
            lock.acquire()
        try:
            state = self.prefill_rooms.get(binding.room)
            if state is None or state.aborted:
                return
            peers = set(state.subscribers)
            if not ok:
                reason = (
                    f"UCM PD Prefill layerwise PUT failed "
                    f"room={binding.room} chunk={binding.chunk_id}: {error}"
                )
                state.layer_failures.append((binding.chunk_id, reason))
                state.aborted = True
            else:
                reason = ""
        finally:
            if lock is not None:
                lock.release()

        if not ok:
            self.record_failure(binding.room, reason)
            for peer in peers:
                try:
                    self._send(peer, b"ABORT", binding.room, {"reason": reason})
                except zmq.ZMQError:
                    logger.warning(
                        "Could not notify Decode of UCM PD layerwise abort: %s", peer
                    )
            return

        payload = {
            "chunk": binding.chunk_id,
            "start": binding.start_page,
            "keys": binding.keys,
            "layers": list(layer_ids),
            "cp_rank": int(getattr(self, "attn_cp_rank", 0)),
        }
        for peer in peers:
            try:
                self._send(peer, b"KV_LAYER_READY", binding.room, payload)
            except zmq.ZMQError as send_error:
                reason = (
                    f"UCM PD Prefill KV_LAYER_READY send failed "
                    f"room={binding.room} chunk={binding.chunk_id}: {send_error}"
                )
                logger.warning("%s", reason)
                if lock is not None:
                    with lock:
                        st = self.prefill_rooms.get(binding.room)
                        if st is not None:
                            st.layer_failures.append((binding.chunk_id, reason))
                self.record_failure(binding.room, reason)
                return

    def _send(self, peer, kind, room, payload, aux=()):
        addr = NetworkAddress(*peer)
        self._send_multipart_locked(
            addr.to_tcp(),
            [
                kind,
                str(room).encode("ascii"),
                json.dumps(payload).encode("utf-8"),
                *aux,
            ],
            is_ipv6=addr.is_ipv6,
        )

    def pump_control(self):
        # Both sockets and request tables are scheduler-thread owned. The
        # linker workers handle native I/O while the scheduler polls control.
        if self._closed:
            return
        now = time.monotonic()
        if (
            self.disaggregation_mode == DisaggregationMode.PREFILL
            and now >= self._prune_after
        ):
            self._prune_after = now + self.bootstrap_timeout
            self.prefill_rooms = {
                room: state
                for room, state in self.prefill_rooms.items()
                if room in self.request_status
                or now - state.created < self.bootstrap_timeout
            }
        for _ in range(256):
            try:
                kind, room, data, *aux = self.server_socket.recv_multipart(zmq.NOBLOCK)
            except zmq.Again:
                break
            except ValueError:
                logger.warning("Ignoring malformed UCM PD control message")
                continue
            room_id = None
            try:
                room_id = int(room)
                payload = json.loads(data)
                if self.disaggregation_mode == DisaggregationMode.PREFILL:
                    self._handle_prefill(kind, room_id, payload)
                else:
                    self._handle_decode(kind, room_id, payload, aux)
            except Exception:
                logger.exception("UCM PD control message failed for room %s", room_id)
                if self.disaggregation_mode == DisaggregationMode.PREFILL:
                    self.abort_prefill(room_id, "Invalid UCM PD control message")
                elif room_id in self.decode_rooms:
                    self.abort_decode(room_id, "Invalid UCM PD control message")

    def _handle_prefill(self, kind, room, message):
        if kind == b"ABORT":
            self.abort_prefill(room, message.get("reason") or "Decode aborted UCM PD")
            return
        if kind != b"HANDSHAKE":
            return
        state = self.prefill_rooms.setdefault(room, _PrefillRoom())
        if state.aborted:
            return
        peer = (message["ip"], message["port"])
        prefix = message["prefix"]
        if prefix < 0 or prefix % self.kv_args.page_size:
            raise ValueError("UCM PD prefix must be page-aligned")
        if state.prefix is not None and state.prefix != prefix:
            raise ValueError("Decode ranks reported different UCM prefix lengths")
        state.prefix = prefix
        if message["control"]:
            state.controls.add(peer)
            state.required_controls = message["controls"]
        if message["subscribe"]:
            state.subscribers.add(peer)
            state.required_subscribers = message["subscribers"]
        requested_mode = message.get("layerwise_mode", "none")
        requested_gran = max(1, int(message.get("layer_granularity", 1) or 1))
        if (
            getattr(self, "supports_pd_layerwise", False)
            and requested_mode == "pipeline"
            and (
                len(state.controls | state.subscribers) == 1
                or state.layerwise_mode == "pipeline"
            )
        ):
            state.layerwise_mode = "pipeline"
            state.layer_granularity = max(
                getattr(self, "pd_layerwise_granularity", 1), requested_gran
            )
        else:
            state.layerwise_mode = "none"

    def _handle_decode(self, kind, room, message, aux):
        state = self.decode_rooms.get(room)
        if state is None:
            return
        if kind == b"ABORT":
            self.abort_decode(room, message.get("reason") or "Prefill aborted UCM PD")
            return
        if state.aborted or kind not in (
            b"KV_CHUNK_READY",
            b"KV_LAYER_READY",
            b"KV_DONE",
        ):
            return
        if kind == b"KV_LAYER_READY":
            self._handle_decode_layer_ready(room, state, message)
            return
        if kind == b"KV_DONE" and message.get("layerwise"):
            self._handle_decode_layerwise_done(room, state, message, aux)
            return
        chunk, start, keys = message["chunk"], message["start"], message["keys"]
        cp_rank = int(message.get("cp_rank", 0))
        if chunk in state.chunks:
            return
        end = start + len(keys)
        if chunk < 0 or start < 0 or end > len(state.slots):
            raise ValueError("UCM PD chunk is outside its allocated page range")
        acks = state.chunk_acks.setdefault(chunk, set())
        if cp_rank in acks:
            return
        meta = (start, tuple(keys))
        existing_meta = state.chunk_meta.get(chunk)
        if existing_meta is not None and existing_meta != meta:
            raise ValueError(
                "Prefill CP ranks reported inconsistent UCM PD chunk metadata"
            )
        state.chunk_meta[chunk] = meta
        if kind == b"KV_DONE":
            total = chunk + 1
            if state.total_chunks is not None:
                if state.expected_senders == 1:
                    raise ValueError("Repeated UCM PD final chunk")
                if state.total_chunks != total:
                    raise ValueError("Inconsistent UCM PD final chunk")
            if not state.aux_written and (aux or cp_rank == 0):
                self._write_aux(state.aux_index, aux)
                state.aux_written = True
            state.total_chunks = total
        acks.add(cp_rank)
        if len(acks) < state.expected_senders:
            return
        if any(start < right and left < end for left, right in state.ranges.values()):
            raise ValueError("Overlapping UCM PD chunks")
        state.ranges[chunk] = (start, end)
        if keys:
            transfer = PoolTransfer(
                PoolName.KV,
                device_indices=state.slots[start:end].reshape(-1),
                keys=keys,
            )
            try:
                future = self.linker.prefetch([transfer], ready_events=state.events)
                if future is None:
                    raise RuntimeError("read was not queued")
            except Exception as error:
                reason = (
                    f"UCM PD Decode shared-store read submission failed "
                    f"room={room} chunk={chunk}: {error}"
                )
                logger.exception("%s", reason)
                self.abort_decode(room, reason)
                return
        else:
            future = Future()
            future.set_result(True)
        state.chunks[chunk] = future

    def _handle_decode_layer_ready(self, room, state: _DecodeRoom, message):
        chunk = int(message["chunk"])
        start = int(message["start"])
        keys = tuple(message["keys"])
        layers = [int(layer) for layer in message.get("layers", ())]
        if not layers:
            return
        end = start + len(keys)
        if chunk < 0 or start < 0 or end > len(state.slots):
            raise ValueError(
                "UCM PD layerwise chunk is outside its allocated page range"
            )
        if chunk in state.chunks:
            raise ValueError(
                "UCM PD chunk received both whole-chunk and layerwise messages"
            )

        loader = getattr(self, "layerwise_loader", None)
        session = state.chunk_sessions.get(chunk)
        if session is None:
            if any(
                start < right and left < end for left, right in state.ranges.values()
            ):
                raise ValueError("Overlapping UCM PD layerwise chunks")
            session_id = f"pd_{room}_{chunk}"
            if keys:
                transfer = PoolTransfer(
                    PoolName.KV,
                    device_indices=state.slots[start:end].reshape(-1),
                    keys=list(keys),
                )
                try:
                    opened = (
                        loader.open(session_id, [transfer], ready_events=state.events)
                        if loader is not None
                        else False
                    )
                    if not opened:
                        raise RuntimeError("layerwise load session was not opened")
                except Exception as error:
                    reason = (
                        f"UCM PD Decode layerwise session open failed "
                        f"room={room} chunk={chunk}: {error}"
                    )
                    logger.exception("%s", reason)
                    self.abort_decode(room, reason)
                    return
            expected_layers = frozenset(range(self.linker.num_layers))
            session = _DecodeChunkSession(
                chunk_id=chunk,
                session_id=session_id,
                start=start,
                end=end,
                keys=keys,
                expected_layers=expected_layers,
            )
            state.chunk_sessions[chunk] = session
            state.ranges[chunk] = (start, end)
        elif session.start != start or session.keys != keys:
            raise ValueError(
                "Prefill ranks reported inconsistent UCM PD layerwise chunk metadata"
            )

        new_layers = [layer for layer in layers if layer not in session.layer_futures]
        if not new_layers:
            return
        if not keys:
            done = Future()
            done.set_result(True)
            for layer in new_layers:
                session.layer_futures[layer] = done
            return
        try:
            future = (
                loader.submit(session.session_id, new_layers)
                if loader is not None
                else None
            )
            if future is None:
                raise RuntimeError("layerwise load was not queued")
        except Exception as error:
            reason = (
                f"UCM PD Decode layerwise read submission failed "
                f"room={room} chunk={chunk} layers={new_layers}: {error}"
            )
            logger.exception("%s", reason)
            self.abort_decode(room, reason)
            return
        for layer in new_layers:
            session.layer_futures[layer] = future

    def _handle_decode_layerwise_done(self, room, state: _DecodeRoom, message, aux):
        chunk = int(message["chunk"])
        start = int(message["start"])
        keys = tuple(message["keys"])
        cp_rank = int(message.get("cp_rank", 0))
        total = int(message.get("total_chunks", chunk + 1))
        if state.total_chunks is not None:
            if state.expected_senders == 1:
                raise ValueError("Repeated UCM PD final chunk")
            if state.total_chunks != total:
                raise ValueError("Inconsistent UCM PD final chunk")
        if not state.aux_written and (aux or cp_rank == 0):
            self._write_aux(state.aux_index, aux)
            state.aux_written = True
        state.total_chunks = total
        if chunk in state.chunk_sessions:
            session = state.chunk_sessions[chunk]
            if session.start != start or session.keys != keys:
                raise ValueError("Inconsistent UCM PD layerwise final chunk metadata")
        elif not keys and chunk not in state.chunks:
            end = start
            if chunk < 0 or start < 0 or end > len(state.slots):
                raise ValueError("UCM PD empty final chunk out of range")
            state.ranges[chunk] = (start, end)
            done = Future()
            done.set_result(True)
            state.chunks[chunk] = done

    def _aux_rows(self, index):
        for ptr, size, row_size in zip(
            self.kv_args.aux_data_ptrs,
            self.kv_args.aux_data_lens,
            self.kv_args.aux_item_lens,
            strict=True,
        ):
            if index < 0 or (index + 1) * row_size > size:
                raise ValueError("UCM PD metadata row is out of bounds")
            yield ptr + index * row_size, row_size

    def _write_aux(self, index, aux):
        rows = list(self._aux_rows(index))
        if [size for _, size in rows] != [len(item) for item in aux]:
            raise ValueError("Incompatible UCM PD metadata layouts")
        order = [i for i in range(len(rows)) if i != self.room_pointer_index]
        order.append(self.room_pointer_index)
        for i in order:
            pointer, size = rows[i]
            ctypes.memmove(pointer, aux[i], size)

    def accept_prefill(self, room):
        state = self.prefill_rooms.setdefault(room, _PrefillRoom())
        if (
            self.check_status(room) == KVPoll.Bootstrapping
            and not state.aborted
            and state.required_controls > 0
            and len(state.controls) >= state.required_controls
            and (
                not self.is_mla_backend
                or self.attn_tp_rank != 0
                or (
                    state.required_subscribers > 0
                    and len(state.subscribers) >= state.required_subscribers
                )
            )
        ):
            self.req_to_decode_prefix_len[room] = state.prefix
            self.update_status(room, KVPoll.WaitingForInput)
        return state

    def record_failure(self, bootstrap_room: int, failure_reason: str) -> str:
        with self.failure_lock:
            return self.failure_records.setdefault(bootstrap_room, failure_reason)

    def abort_prefill(self, room, reason):
        state = self.prefill_rooms.get(room)
        if state is None or state.aborted:
            return
        if reason is not None:
            reason = self.record_failure(room, reason)
        else:
            with self.failure_lock:
                reason = self.failure_records.get(room)
        state.cancel_handoff()
        if reason is None:
            # The failing rank sends its own reason; a peer only drains its room.
            return
        for peer in state.controls | state.subscribers:
            try:
                self._send(peer, b"ABORT", room, {"reason": reason})
            except zmq.ZMQError:
                logger.warning("Could not notify Decode of UCM PD abort: %s", peer)

    def poll_prefill(self, room, state):
        if state.layer_failures and not state.aborted:
            _, reason = state.layer_failures[0]
            self.abort_prefill(room, reason)
        if state.aborted:
            for chunk in state.chunks:
                for guarded in ((chunk.full,) if chunk.layerwise else ()) + (
                    (chunk.tail,) if chunk.tail is not None else ()
                ):
                    if guarded is not None and not guarded.done():
                        return KVPoll.Transferring
            self.update_status(room, KVPoll.Failed)
            return KVPoll.Failed

        while state.published < len(state.chunks):
            chunk = state.chunks[state.published]
            if chunk.layerwise:
                if chunk.last and not chunk.send_bound:
                    break
                if chunk.full is None or not chunk.full.done():
                    break
                try:
                    if not chunk.full.result():
                        raise RuntimeError("layerwise PUT returned failure")
                    if chunk.last:
                        layer_split = getattr(self, "is_dsa_layer_split", False)
                        cp_rank = int(getattr(self, "attn_cp_rank", 0))
                        send_aux = bool(state.subscribers) and (
                            not layer_split or cp_rank == 0
                        )
                        aux = (
                            [
                                ctypes.string_at(ptr, size)
                                for ptr, size in self._aux_rows(chunk.aux_index)
                            ]
                            if send_aux
                            else []
                        )
                        payload = {
                            "chunk": state.published,
                            "start": chunk.start,
                            "keys": chunk.keys,
                            "layerwise": True,
                            "total_chunks": state.published + 1,
                            "expected_layers": getattr(self.linker, "num_layers", 0),
                            "cp_rank": cp_rank,
                        }
                        for peer in state.subscribers:
                            self._send(peer, b"KV_DONE", room, payload, aux)
                except Exception as error:
                    reason = (
                        f"UCM PD Prefill layerwise publication failed "
                        f"room={room} chunk={state.published}: {error}"
                    )
                    logger.exception("%s", reason)
                    self.abort_prefill(room, reason)
                    return self.poll_prefill(room, state)
                state.published += 1
                if chunk.last:
                    self.update_status(room, KVPoll.Success)
                continue

            pending = False
            try:
                for phase, future, failure in (
                    (
                        "PC full-page confirmation",
                        chunk.full,
                        "PC offload failed or a required page lookup missed",
                    ),
                    ("tail write", chunk.tail, "offload returned failure"),
                ):
                    if future is None:
                        continue
                    if not future.done():
                        pending = True
                    elif not future.result():
                        raise RuntimeError(failure)
                if pending:
                    break
                phase = "chunk publication"
                layer_split = getattr(self, "is_dsa_layer_split", False)
                cp_rank = int(getattr(self, "attn_cp_rank", 0))
                send_aux = (
                    bool(state.subscribers)
                    and chunk.last
                    and (not layer_split or cp_rank == 0)
                )
                aux = (
                    [
                        ctypes.string_at(ptr, size)
                        for ptr, size in self._aux_rows(chunk.aux_index)
                    ]
                    if send_aux
                    else []
                )
                payload = {
                    "chunk": state.published,
                    "start": chunk.start,
                    "keys": chunk.keys,
                }
                if layer_split:
                    payload["cp_rank"] = cp_rank
                for peer in state.subscribers:
                    self._send(
                        peer,
                        b"KV_DONE" if chunk.last else b"KV_CHUNK_READY",
                        room,
                        payload,
                        aux,
                    )
            except Exception as error:
                reason = (
                    f"UCM PD Prefill {phase} failed "
                    f"room={room} chunk={state.published}: {error}"
                )
                logger.exception("%s", reason)
                self.abort_prefill(room, reason)
                return self.poll_prefill(room, state)
            state.published += 1
            if chunk.last:
                self.update_status(room, KVPoll.Success)
        return self.check_status(room)

    def _close_decode_sessions(
        self, state: _DecodeRoom, *, cancel_pending: bool
    ) -> None:
        loader = getattr(self, "layerwise_loader", None)
        for session in state.chunk_sessions.values():
            if not session.closed:
                session.closed = True
                if loader is not None:
                    loader.close_session(
                        session.session_id, cancel_pending=cancel_pending
                    )
            elif cancel_pending:
                for future in session.unique_futures():
                    future.cancel()

    def abort_decode(self, room, reason):
        state = self.decode_rooms.get(room)
        if state is not None and not state.aborted:
            state.aborted = True
            for future in state.chunks.values():
                future.cancel()
            self._close_decode_sessions(state, cancel_pending=True)
        self.record_failure(room, reason)
        self.update_status(room, KVPoll.Failed)

    def poll_decode(self, room):
        state = self.decode_rooms.get(room)
        status = self.check_status(room)
        if state is None or state.aborted or status == KVPoll.Failed:
            return status
        for chunk, future in state.chunks.items():
            if not future.done():
                continue
            try:
                if not future.result():
                    raise RuntimeError("prefetch returned failure")
            except Exception as error:
                reason = f"UCM PD Decode shared-store read failed room={room} chunk={chunk}: {error}"
                logger.exception("%s", reason)
                self.abort_decode(room, reason)
                return KVPoll.Failed
        for chunk, session in state.chunk_sessions.items():
            for future in session.unique_futures():
                if not future.done():
                    continue
                try:
                    if not future.result():
                        raise RuntimeError("layerwise load returned failure")
                except Exception as error:
                    reason = (
                        f"UCM PD Decode layerwise read failed "
                        f"room={room} chunk={chunk}: {error}"
                    )
                    logger.exception("%s", reason)
                    self.abort_decode(room, reason)
                    return KVPoll.Failed

        total = state.total_chunks
        all_chunk_ids = set(state.chunks) | set(state.chunk_sessions)
        all_whole_done = all(future.done() for future in state.chunks.values())
        all_sessions_done = all(
            set(session.layer_futures) == session.expected_layers
            and all(future.done() for future in session.unique_futures())
            for session in state.chunk_sessions.values()
        )
        if (
            total is not None
            and len(all_chunk_ids) == total
            and all_whole_done
            and all_sessions_done
        ):
            if (
                all_chunk_ids != set(range(total))
                or sum(end - start for start, end in state.ranges.values())
                != len(state.slots)
                or (state.chunk_sessions and not state.aux_written)
            ):
                self.abort_decode(room, "Incomplete UCM PD page coverage")
            else:
                self._close_decode_sessions(state, cancel_pending=False)
                self.update_status(room, KVPoll.Success)
        return self.check_status(room)

    def is_abort_release_safe(self, bootstrap_room, required_acks):
        state = self.decode_rooms.get(bootstrap_room)
        if state is None:
            return True
        all_futures = list(state.chunks.values())
        for session in state.chunk_sessions.values():
            all_futures.extend(session.unique_futures())
        return all(future.done() for future in all_futures)

    def prepare_reset(self):
        if self.request_status or self.decode_rooms:
            raise RuntimeError("Cannot reset UCM PD with live requests")
        self.prefill_rooms.clear()

    def teardown(self):
        if self._closed:
            return
        self._closed = True
        for state in self.decode_rooms.values():
            state.aborted = True
            for future in state.chunks.values():
                future.cancel()
            self._close_decode_sessions(state, cancel_pending=True)
        for state in self.prefill_rooms.values():
            state.cancel_handoff()
        self._zmq_ctx.destroy(linger=0)


class _UcmRequest:
    _ucm_failure_reason: str | None = None

    def failure_exception(self):
        manager = self.kv_mgr
        self.conclude_state = KVPoll.Failed
        with manager.failure_lock:
            reason = manager.failure_records.pop(self.bootstrap_room, None)
        if self._ucm_failure_reason is None:
            self._ucm_failure_reason = reason
        reason = self._ucm_failure_reason
        raise KVTransferError(
            self.bootstrap_room,
            reason or "UCM PD failed on another rank",
            is_from_another_rank=reason is None,
        )


class UcmKVSender(_UcmRequest, CommonKVSender):
    def failure_exception(self):
        self.clear()
        super().failure_exception()

    def set_request(self, req):
        cache = self.kv_mgr.kv_args.tree_cache
        key = RadixKey(req.origin_input_ids, req.extra_key, cache_salt=req.cache_salt)
        key, _ = key.maybe_to_bigram_view(cache.tree_core.is_eagle)
        self.page_hashes = get_storage_hash_str(
            key.page_aligned(cache.page_size), None, page_size=cache.page_size
        )

    def pop_decode_prefix_len(self):
        self.prefix_len = super().pop_decode_prefix_len()
        return self.prefix_len

    def send(self, kv_indices, state_indices=None, num_kv_tokens=None):
        mgr, room = self.kv_mgr, self.bootstrap_room
        state = mgr.prefill_rooms.get(room)
        kv_indices, indices, last, skip = self._prepare_send_indices(kv_indices)
        self._early_send_wait_event = None
        page = mgr.kv_args.page_size
        has_tail = bool(last and num_kv_tokens and num_kv_tokens % page)

        def enqueue_tail():
            tail_key = f"pd_tmp_{room}_tail"
            start = int(kv_indices[-1]) * page
            slots = torch.arange(start, start + page, device=mgr.kv_args.device)
            tail_future = mgr.write_tracker.submit_offload(
                [PoolTransfer(PoolName.KV, device_indices=slots, keys=[tail_key])]
            )
            if tail_future is None:
                raise RuntimeError("offload was not queued")
            return tail_key, tail_future

        if skip:
            # Dummy CP ranks return skip=True on the last chunk in SGLang, but
            # check_hicache_events() still all-reduces pending_offloads across
            # attn_cp_cpu_group. Enqueue the tail in lockstep so CP0 can settle.
            if (
                has_tail
                and len(kv_indices)
                and getattr(mgr, "is_dummy_cp_rank", False)
                and getattr(state, "layerwise_mode", "none") != "pipeline"
            ):
                dummy_state = mgr.prefill_rooms.setdefault(room, _PrefillRoom())
                try:
                    tail_key, tail = enqueue_tail()
                    dummy_state.chunks.append(
                        _OffloadChunk(indices.start, [tail_key], None, tail, last, None)
                    )
                    if not dummy_state.aborted:
                        mgr.update_status(room, KVPoll.Transferring)
                except Exception as error:
                    reason = (
                        f"UCM PD Prefill dummy-CP tail alignment failed "
                        f"room={room}: {error}"
                    )
                    logger.exception("%s", reason)
                    mgr.abort_prefill(room, reason)
            return

        if state is not None and state.aborted:
            # Keep wrapper.pending_offloads aligned across TP ranks even when an
            # asynchronous ABORT arrived locally before this send().
            if has_tail and state.layerwise_mode != "pipeline":
                try:
                    tail_key, tail = enqueue_tail()
                    state.chunks.append(
                        _OffloadChunk(indices.start, [tail_key], None, tail, last, None)
                    )
                except Exception:
                    logger.exception(
                        "UCM PD aborted-room tail alignment enqueue failed room=%s",
                        room,
                    )
            return
        if state is None:
            raise RuntimeError("UCM PD send started before its handshake")
        if mgr.is_mla_backend and mgr.attn_tp_rank != 0:
            if has_tail and state.layerwise_mode != "pipeline":
                try:
                    tail_key, tail = enqueue_tail()
                    state.chunks.append(
                        _OffloadChunk(indices.start, [tail_key], None, tail, last, None)
                    )
                    mgr.update_status(room, KVPoll.Transferring)
                except Exception as error:
                    reason = (
                        f"UCM PD Prefill tail write submission failed "
                        f"room={room}: {error}"
                    )
                    logger.exception("%s", reason)
                    mgr.abort_prefill(room, reason)
                return
            mgr.update_status(room, KVPoll.Success if last else KVPoll.Transferring)
            return

        offset = self.prefix_len // page + indices.start
        keys = self.page_hashes[offset : offset + len(kv_indices) - int(has_tail)]
        if state.layerwise_mode == "pipeline":
            if len(keys) != len(kv_indices) - int(has_tail):
                mgr.abort_prefill(room, "Missing UCM PD content hashes")
                return
            expected_end = indices.start + len(kv_indices)
            if state.planned_pages == expected_end and state.chunks:
                target = state.chunks[-1]
                expected_keys = list(keys)
                if has_tail:
                    expected_keys.append(f"pd_tmp_{room}_tail")
                covered_keys = [
                    key
                    for c in state.chunks
                    if c.start >= indices.start
                    for key in c.keys
                ]
                if covered_keys == expected_keys:
                    target.last = last
                    target.aux_index = self.aux_index
                    target.send_bound = True
                    mgr.update_status(room, KVPoll.Transferring)
                    return
            elif state.planned_pages > indices.start:
                # A leading hit-prefix chunk was already enqueued during prepare();
                # slice off the already-planned leading pages before fallback send.
                already = state.planned_pages - indices.start
                kv_indices = kv_indices[already:]
                indices = slice(state.planned_pages, indices.stop)
                keys = keys[already:]
        phase = "tail write" if has_tail else "PC full-page confirmation"
        chunk = len(state.chunks)
        tail = None
        tail_key = None
        tail_recorded = False
        try:
            # Enqueue tail before validating hashes or calling wait_keys() so
            # cross-rank pending_offloads stays aligned even if lookup fails.
            if has_tail:
                tail_key, tail = enqueue_tail()
            if len(keys) != len(kv_indices) - int(has_tail):
                if tail is not None:
                    state.chunks.append(
                        _OffloadChunk(indices.start, [tail_key], None, tail, last, None)
                    )
                    tail_recorded = True
                mgr.abort_prefill(room, "Missing UCM PD content hashes")
                return
            phase = "PC full-page confirmation"
            full = mgr.write_tracker.wait_keys(keys)
            if tail_key is not None:
                keys = [*keys, tail_key]
            state.chunks.append(
                _OffloadChunk(indices.start, keys, full, tail, last, self.aux_index)
            )
            tail_recorded = True
            mgr.update_status(room, KVPoll.Transferring)
        except Exception as error:
            if tail is not None and not tail_recorded:
                state.chunks.append(
                    _OffloadChunk(indices.start, [tail_key], None, tail, last, None)
                )
            reason = f"UCM PD Prefill {phase} submission failed room={room} chunk={chunk}: {error}"
            logger.exception("%s", reason)
            mgr.abort_prefill(room, reason)

    def poll(self):
        if self.conclude_state is not None:
            return self.conclude_state
        mgr, room = self.kv_mgr, self.bootstrap_room
        mgr.pump_control()
        status = mgr.check_status(room)
        if status == KVPoll.Bootstrapping:
            state = mgr.accept_prefill(room)
            if state.aborted:
                return mgr.poll_prefill(room, state)
            timeout = self._check_bootstrap_timeout()
            return mgr.check_status(room) if timeout is None else timeout
        state = mgr.prefill_rooms.get(room)
        return mgr.poll_prefill(room, state) if state is not None else status

    def abort(self):
        mgr, room = self.kv_mgr, self.bootstrap_room
        mgr.prefill_rooms.setdefault(room, _PrefillRoom())
        mgr.abort_prefill(room, "Prefill aborted UCM PD")

    def clear(self):
        self.kv_mgr.prefill_rooms.pop(self.bootstrap_room, None)
        super().clear()


class UcmKVReceiver(_UcmRequest, CommonKVReceiver):
    def _register_kv_args(self):
        return True

    def init(self, prefill_dp_rank):
        super().init(prefill_dp_rank)
        if self.conclude_state == KVPoll.Failed:
            return
        info = self.prefill_info
        self.prefill_layer_split = bool(
            getattr(info, "enable_dsa_cache_layer_split", False)
        )
        if (
            info.pp_size != 1
            or (
                self.prefill_layer_split
                and (
                    not self.kv_mgr.is_mla_backend
                    or info.attn_tp_size != 1
                    or not self.target_cp_ranks
                )
            )
            or (not self.prefill_layer_split and len(self.target_cp_ranks) != 1)
            or (
                not self.kv_mgr.is_mla_backend
                and info.attn_tp_size != self.kv_mgr.attn_tp_size
            )
        ):
            self.kv_mgr.abort_decode(
                self.bootstrap_room, "Unsupported UCM PD rank mapping"
            )

    def send_metadata(
        self,
        kv_indices,
        aux_index=None,
        state_indices=None,
        decode_prefix_len=None,
        destination=KVTransferDestination.DEVICE,
    ):
        mgr, room = self.kv_mgr, self.bootstrap_room
        if destination != KVTransferDestination.DEVICE or aux_index is None:
            mgr.abort_decode(room, "UCM PD requires device KV and host metadata")
            return
        page = mgr.kv_args.page_size
        device = mgr.kv_args.device
        schedule = mgr.kv_args.schedule_stream
        forward = mgr.kv_args.forward_stream
        with torch.cuda.stream(schedule):
            schedule.wait_stream(forward)
            pages = torch.as_tensor(
                np.asarray(kv_indices), device=device, dtype=torch.int64
            )
            slots = pages[:, None] * page + torch.arange(page, device=device)
            ready = torch.cuda.Event()
            ready.record(schedule)
        layer_split = bool(getattr(self, "prefill_layer_split", False))
        expected_senders = len(self.target_cp_ranks) if layer_split else 1
        layerwise_mode = (
            "pipeline" if getattr(mgr, "supports_pd_layerwise", False) else "none"
        )
        mgr.decode_rooms[room] = _DecodeRoom(
            slots,
            [ready],
            aux_index,
            expected_senders=expected_senders,
            layerwise_mode=layerwise_mode,
        )
        self.init_time = time.time()
        self._ucm_peers = set()
        try:
            controls = [
                (info["rank_ip"], info["rank_port"]) for info in self.bootstrap_infos
            ]
            subscribers = set(controls)
            if mgr.is_mla_backend:
                if layer_split:
                    subscribers = set()
                    for cp_rank in self.target_cp_ranks:
                        owner = self._get_bootstrap_info_from_server(
                            self.prefill_dp_rank, cp_rank, 0, 0
                        )
                        if owner is None:
                            raise RuntimeError(
                                f"UCM PD layer-split write owner cp_rank={cp_rank} "
                                "could not be located"
                            )
                        subscribers.add((owner["rank_ip"], owner["rank_port"]))
                else:
                    owner = self._get_bootstrap_info_from_server(
                        self.prefill_dp_rank, self.target_cp_ranks[0], 0, 0
                    )
                    if owner is None:
                        raise RuntimeError("UCM PD write owner could not be located")
                    subscribers = {(owner["rank_ip"], owner["rank_port"])}
            for peer in set(controls) | subscribers:
                self._ucm_peers.add(peer)
                mgr._send(
                    peer,
                    b"HANDSHAKE",
                    room,
                    {
                        "ip": mgr.local_ip,
                        "port": mgr.rank_port,
                        "prefix": decode_prefix_len or 0,
                        "control": peer in controls,
                        "controls": self.required_dst_info_num,
                        "subscribe": peer in subscribers,
                        "subscribers": mgr.attn_tp_size if mgr.is_mla_backend else 1,
                        "layerwise_mode": layerwise_mode,
                        "layer_granularity": getattr(
                            mgr, "pd_layerwise_granularity", 1
                        ),
                    },
                )
        except Exception as error:
            logger.exception("UCM PD handshake failed for room %s", room)
            mgr.abort_decode(room, str(error))

    def poll(self):
        if self.conclude_state is not None:
            return self.conclude_state
        mgr, room = self.kv_mgr, self.bootstrap_room
        mgr.pump_control()
        status = mgr.poll_decode(room)
        if status not in (KVPoll.Success, KVPoll.Failed) and self.init_time is not None:
            timeout = self._check_waiting_timeout()
            return KVPoll.Transferring if timeout is None else timeout
        return status

    def _send_abort_notification(self, *, force_arm=False):
        mgr, room = self.kv_mgr, self.bootstrap_room
        with mgr.failure_lock:
            reason = mgr.failure_records.get(room)
        reason = self._ucm_failure_reason or reason or "Decode aborted UCM PD"
        state = mgr.decode_rooms.get(room)
        if state is not None:
            state.aborted = True
            for future in state.chunks.values():
                future.cancel()
            mgr._close_decode_sessions(state, cancel_pending=True)
        for peer in getattr(self, "_ucm_peers", ()):
            try:
                mgr._send(peer, b"ABORT", room, {"reason": reason})
            except zmq.ZMQError:
                logger.warning("Could not notify Prefill of UCM PD abort: %s", peer)

    def clear(self):
        state = self.kv_mgr.decode_rooms.pop(self.bootstrap_room, None)
        if state is not None:
            self.kv_mgr._close_decode_sessions(state, cancel_pending=state.aborted)
        super().clear()


class UcmKVBootstrapServer(CommonKVBootstrapServer):
    pass
