# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Standalone D-side layer-wise load session manager for UcmDirectLinker.

This module sits outside ``UcmDirectLinker`` so PD layer-wise pipeline loads
can reuse ``prepare_load()`` and ``ready_events`` across per-layer
``KV_LAYER_READY`` arrivals without coupling PD session state or extra worker
threads into ``ucm_direct_linker.py``.
"""

from __future__ import annotations

import logging
import os
import threading
from concurrent.futures import Future
from dataclasses import dataclass, field
from functools import wraps
from queue import Queue
from typing import Any

from sglang.srt.mem_cache.hicache_storage import PoolTransfer

logger = logging.getLogger(__name__)


def parse_pd_layerwise_config(
    extra_config: dict[str, Any] | None = None,
) -> tuple[str, int]:
    """Parse ``pd_layerwise_mode`` and ``pd_layerwise_granularity`` from config or env."""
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
            "UCM pd_layerwise_granularity must be a positive int, "
            f"got {raw_granularity!r}"
        )
    return mode, raw_granularity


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


class LayerwiseLoadSessionManager:
    """Manage persistent per-chunk layer-wise loads on top of a UcmDirectLinker.

    Each open session runs ``_wait_transfer_events()`` and
    ``adapter.prepare_load()`` once on the first submitted layer batch, then
    overlaps subsequent layer submissions with ``adapter.wait()`` across two
    lazily started daemon workers.
    """

    def __init__(self, linker: Any) -> None:
        self._linker = linker
        self._lock = threading.Lock()
        self._sessions: dict[str, _LayerwiseLoadSession] = {}
        self._submit_queue: Queue[_LayerLoadWork | None] | None = None
        self._submit_thread: threading.Thread | None = None
        self._wait_queue: (
            Queue[tuple[_LayerLoadWork, list[Any], bool] | None] | None
        ) = None
        self._wait_thread: threading.Thread | None = None
        self._attached = False
        self._closed = False

    def attach(self) -> LayerwiseLoadSessionManager:
        """Bind reset/close lifecycle cleanup onto the underlying linker (idempotent)."""
        if self._attached:
            return self
        linker = self._linker
        original_reset = linker.reset
        original_close = linker.close

        @wraps(original_reset)
        def tracked_reset() -> None:
            self.reset()
            original_reset()

        @wraps(original_close)
        def tracked_close() -> None:
            try:
                self.close()
            finally:
                original_close()

        linker.reset = tracked_reset
        linker.close = tracked_close
        self._attached = True
        return self

    def _ensure_workers(
        self,
    ) -> tuple[
        Queue[_LayerLoadWork | None],
        Queue[tuple[_LayerLoadWork, list[Any], bool] | None],
    ]:
        with self._lock:
            tp_rank = getattr(self._linker, "_tp_rank", 0)
            if self._wait_queue is None:
                self._wait_queue = Queue()
                self._wait_thread = threading.Thread(
                    target=self._wait_worker,
                    daemon=True,
                    name=f"ucm-lw-load-wait-tp{tp_rank}",
                )
                self._wait_thread.start()
            if self._submit_queue is None:
                self._submit_queue = Queue()
                self._submit_thread = threading.Thread(
                    target=self._submit_worker,
                    daemon=True,
                    name=f"ucm-lw-load-submit-tp{tp_rank}",
                )
                self._submit_thread.start()
            return self._submit_queue, self._wait_queue

    def open(
        self,
        session_id: str,
        transfers: list[PoolTransfer],
        *,
        ready_events: list[object] | None = None,
    ) -> bool:
        """Open a persistent per-chunk load session to reuse prepare_load across layers."""
        linker = self._linker
        if self._closed or getattr(linker, "_closed", False):
            return False
        expanded = linker._expand(transfers, allow_partial=True, allow_missing_kv=True)
        if not expanded:
            return False
        linker._freeze_gc_once()
        if ready_events is None:
            ready_events = linker._record_transfer_events()
        self._ensure_workers()
        with self._lock:
            existing = self._sessions.get(session_id)
            if existing is not None and not existing.closed:
                raise ValueError(
                    f"UCM layerwise load session {session_id!r} is already open"
                )
            self._sessions[session_id] = _LayerwiseLoadSession(
                session_id=session_id,
                transfers=expanded,
                ready_events=list(ready_events),
            )
        return True

    def submit(
        self, session_id: str, layer_ids: list[int] | tuple[int, ...]
    ) -> Future[bool] | None:
        """Queue layer-granularity reads against an open session."""
        linker = self._linker
        if self._closed or getattr(linker, "_closed", False):
            return None
        num_layers = linker.num_layers
        layers = tuple(dict.fromkeys(int(layer) for layer in layer_ids))
        for layer in layers:
            if not 0 <= layer < num_layers:
                raise ValueError(
                    f"UCM layerwise load layer {layer} out of range [0, {num_layers})"
                )
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None or session.closed or session.aborted:
                return None
            if not layers:
                done: Future[bool] = Future()
                done.set_result(True)
                return done
            future: Future[bool] = Future()
            session.futures.append(future)
            submit_queue = self._submit_queue
        if submit_queue is None:
            return None
        submit_queue.put(_LayerLoadWork(session_id, layers, future))
        return future

    def close_session(self, session_id: str, *, cancel_pending: bool = False) -> None:
        """Close a session and optionally cancel unstarted layer tasks."""
        with self._lock:
            session = self._sessions.pop(session_id, None)
            if session is None:
                return
            session.closed = True
            if cancel_pending:
                session.aborted = True
                for future in session.futures:
                    future.cancel()
            session.futures.clear()

    def _submit_worker(self) -> None:
        submit_queue = self._submit_queue
        assert submit_queue is not None
        while (work := submit_queue.get()) is not None:
            try:
                self._handle_work(work)
            finally:
                submit_queue.task_done()
        submit_queue.task_done()

    def _handle_work(self, work: _LayerLoadWork) -> None:
        if not work.future.set_running_or_notify_cancel():
            return
        with self._lock:
            session = self._sessions.get(work.session_id)
        if session is None or session.aborted:
            work.future.set_result(False)
            return

        linker = self._linker
        submitted_tasks: list[Any] = []
        active_layer = -1
        try:
            if not session.events_waited:
                session.prerequisite_handle = linker._wait_transfer_events(
                    session.ready_events
                )
                session.events_waited = True
                if not session.prerequisite_handle:
                    session.ready_events = []
            if session.prepared is None:
                page_transfers = linker._page_transfers(
                    session.transfers, for_io=True, lazy_addresses=True
                )
                session.prepared = linker.adapter.prepare_load(page_transfers)
            for layer in work.layer_ids:
                active_layer = layer
                layer_tasks = linker.adapter.submit_prepared_load_layer(
                    session.prepared,
                    layer,
                    prerequisite_handle=session.prerequisite_handle,
                )
                submitted_tasks.extend(layer_tasks)
        except BaseException:
            logger.exception(
                "[dp_rank=%d attn_dp_rank=%d tp_rank=%d] "
                "[CacheLoad] layerwise_load_submit_failed session=%s layer=%d",
                getattr(linker, "_dp_rank", 0),
                getattr(linker, "_attn_dp_rank", 0),
                getattr(linker, "_tp_rank", 0),
                work.session_id,
                active_layer,
            )
            if submitted_tasks:
                _, wait_queue = self._ensure_workers()
                wait_queue.put((work, submitted_tasks, False))
            else:
                work.future.set_result(False)
            return

        if not submitted_tasks:
            work.future.set_result(True)
            return
        _, wait_queue = self._ensure_workers()
        wait_queue.put((work, submitted_tasks, True))

    def _wait_worker(self) -> None:
        wait_queue = self._wait_queue
        assert wait_queue is not None
        linker = self._linker
        while (item := wait_queue.get()) is not None:
            work, tasks, submit_ok = item
            landed = submit_ok
            try:
                linker.adapter.wait(tasks)
            except BaseException:
                landed = False
                logger.exception(
                    "[dp_rank=%d attn_dp_rank=%d tp_rank=%d] "
                    "[CacheLoad] layerwise_load_wait_failed session=%s layers=%s",
                    getattr(linker, "_dp_rank", 0),
                    getattr(linker, "_attn_dp_rank", 0),
                    getattr(linker, "_tp_rank", 0),
                    work.session_id,
                    work.layer_ids,
                )
            finally:
                if not work.future.done():
                    work.future.set_result(landed)
                wait_queue.task_done()
            del item, work, tasks
        wait_queue.task_done()

    def reset(self) -> None:
        """Abort all open sessions and drain any in-flight submit/wait work."""
        with self._lock:
            for session in self._sessions.values():
                session.closed = True
                session.aborted = True
                for future in session.futures:
                    future.cancel()
            self._sessions.clear()
            submit_queue = self._submit_queue
            wait_queue = self._wait_queue
        if submit_queue is not None:
            submit_queue.join()
        if wait_queue is not None:
            wait_queue.join()

    def close(self) -> None:
        """Drain and shut down the lazy submit and wait worker threads."""
        if self._closed:
            return
        self._closed = True
        self.reset()
        with self._lock:
            submit_queue = self._submit_queue
            submit_thread = self._submit_thread
            wait_queue = self._wait_queue
            wait_thread = self._wait_thread
        if submit_queue is not None:
            submit_queue.put(None)
            if submit_thread is not None:
                submit_thread.join()
        if wait_queue is not None:
            wait_queue.put(None)
            if wait_thread is not None:
                wait_thread.join()
