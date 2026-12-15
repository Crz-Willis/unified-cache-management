"""Track in-flight UcmDirectLinker offload writes and run async offloads."""

from __future__ import annotations

import logging
import threading
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from functools import wraps
from typing import Any

from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer

logger = logging.getLogger(__name__)


class OffloadWriteTracker:
    """Wrap a UcmDirectLinker's offload FIFO to track KV keys and run async offloads."""

    def __init__(self, linker: Any) -> None:
        self._linker = linker
        self._lock = threading.Lock()
        self._fifo: deque[tuple[tuple[str, ...], Future[bool] | None]] = deque()
        self._inflight_keys: dict[str, set[Future[bool]]] = {}
        self._inflight_async: set[Future[bool]] = set()
        self._executor: ThreadPoolExecutor | None = None
        self._attached = False
        self._closed = False

    def attach(self) -> OffloadWriteTracker:
        """Hook linker.offload / pop_completed_offload / reset / close via FIFO contract."""
        if self._attached:
            return self
        linker = self._linker
        original_offload = linker.offload
        original_pop = linker.pop_completed_offload
        original_reset = linker.reset
        original_close = linker.close

        @wraps(original_offload)
        def tracked_offload(transfers: list[PoolTransfer], *args, **kwargs) -> bool:
            queued = original_offload(transfers, *args, **kwargs)
            if queued:
                self._record_enqueued(transfers)
            return queued

        @wraps(original_pop)
        def tracked_pop() -> bool:
            result = original_pop()
            self._settle_next(bool(result))
            return result

        @wraps(original_reset)
        def tracked_reset() -> None:
            try:
                original_reset()
            finally:
                self._drain_inflight_async()
                self._fail_remaining()

        @wraps(original_close)
        def tracked_close() -> None:
            try:
                original_close()
            finally:
                self.close()

        linker.offload = tracked_offload
        linker.pop_completed_offload = tracked_pop
        linker.reset = tracked_reset
        linker.close = tracked_close
        self._attached = True
        return self

    @staticmethod
    def _extract_kv_keys(transfers: list[PoolTransfer]) -> tuple[str, ...]:
        return tuple(
            key
            for transfer in transfers
            if transfer.name == PoolName.KV
            for key in transfer.keys
        )

    def _remove_inflight_keys(
        self, keys: tuple[str, ...], receipt: Future[bool]
    ) -> None:
        for key in keys:
            bucket = self._inflight_keys.get(key)
            if bucket is not None:
                bucket.discard(receipt)
                if not bucket:
                    self._inflight_keys.pop(key, None)

    def _record_enqueued(self, transfers: list[PoolTransfer]) -> None:
        keys = self._extract_kv_keys(transfers)
        receipt: Future[bool] | None = Future() if keys else None
        with self._lock:
            self._fifo.append((keys, receipt))
            if receipt is not None:
                for key in keys:
                    self._inflight_keys.setdefault(key, set()).add(receipt)

    def _settle_next(self, success: bool) -> None:
        with self._lock:
            if not self._fifo:
                return
            keys, receipt = self._fifo.popleft()
            if receipt is not None:
                self._remove_inflight_keys(keys, receipt)
        if receipt is not None and not receipt.done():
            receipt.set_result(success)

    def _fail_remaining(self) -> None:
        with self._lock:
            remaining = [
                (keys, receipt) for keys, receipt in self._fifo if receipt is not None
            ]
            self._fifo.clear()
            for keys, receipt in remaining:
                self._remove_inflight_keys(keys, receipt)
        for _, receipt in remaining:
            if not receipt.done():
                receipt.set_result(False)

    def _drain_inflight_async(self) -> None:
        with self._lock:
            pending = tuple(self._inflight_async)
        for future in pending:
            if not future.done():
                try:
                    future.result()
                except Exception:
                    pass

    def close(self) -> None:
        self._closed = True
        executor = self._executor
        self._executor = None
        if executor is not None:
            executor.shutdown(wait=True)
        self._fail_remaining()

    def submit_offload(self, transfers: list[PoolTransfer]) -> Future[bool] | None:
        """Submit a detached offload on a dedicated worker without touching PC FIFO."""
        if self._closed:
            return None
        linker = self._linker
        if getattr(linker, "_owned_layers", None) == ():
            future: Future[bool] = Future()
            future.set_result(True)
            return future
        expanded = linker._expand(transfers, allow_partial=True)
        if not expanded:
            return None
        linker._freeze_gc_once()
        ready_events = linker._record_transfer_events()
        if self._executor is None:
            tp_rank = getattr(linker, "_tp_rank", 0)
            self._executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix=f"ucm-async-offload-tp{tp_rank}"
            )

        def run() -> bool:
            try:
                prerequisite_handle = linker._wait_transfer_events(ready_events)
                page_transfers = linker._page_transfers(expanded, for_io=True)
                tasks = linker.adapter.submit_offload(
                    page_transfers, prerequisite_handle=prerequisite_handle
                )
                linker.adapter.wait(tasks)
                return True
            except BaseException:
                logger.exception(
                    "UCM async offload failed tp_rank=%s",
                    getattr(linker, "_tp_rank", 0),
                )
                return False

        keys = self._extract_kv_keys(transfers)
        future: Future[bool] = self._executor.submit(run)
        with self._lock:
            self._inflight_async.add(future)
            for key in keys:
                self._inflight_keys.setdefault(key, set()).add(future)

        def cleanup(done: Future[bool]) -> None:
            with self._lock:
                self._inflight_async.discard(done)
                if keys:
                    self._remove_inflight_keys(keys, done)

        future.add_done_callback(cleanup)
        return future

    def _layerwise_receipts(self, key: str) -> list[Future[bool]]:
        get_layerwise = getattr(self._linker, "get_layerwise_receipts", None)
        if callable(get_layerwise):
            return list(get_layerwise([key]))
        page_receipts = getattr(self._linker, "_page_receipts", None)
        if not isinstance(page_receipts, dict):
            return []
        receipts: list[Future[bool]] = []
        for entry in page_receipts.values():
            if isinstance(entry, tuple) and len(entry) == 2 and entry[0] == key:
                receipts.append(entry[1])
        return receipts

    def wait_keys(self, page_hashes: list[str]) -> Future[bool]:
        """Wait for in-flight writes and verify keys that have no local receipt."""
        result: Future[bool] = Future()
        if getattr(self._linker, "_owned_layers", None) == ():
            result.set_result(True)
            return result
        pending: set[Future[bool]] = set()
        remaining: list[str] = []
        with self._lock:
            for key in page_hashes:
                receipts = self._inflight_keys.get(key)
                if receipts:
                    pending.update(receipts)
                else:
                    remaining.append(key)
        committed: list[str] = []
        for key in remaining:
            lw_receipts = self._layerwise_receipts(key)
            if lw_receipts:
                pending.update(lw_receipts)
            else:
                committed.append(key)
        committed_ok = True
        if committed:
            transfers = self._linker._expand(
                [PoolTransfer(PoolName.KV, keys=committed)]
            )
            probes = self._linker._page_transfers(transfers, for_io=False)
            hits = self._linker.adapter.lookup(probes, committed) if probes else []
            if not hits or hits[-1] != len(committed):
                committed_ok = False

        lock = threading.Lock()

        def complete(_=None) -> None:
            with lock:
                if not result.done() and all(future.done() for future in pending):
                    result.set_result(
                        committed_ok
                        and all(
                            not future.cancelled() and future.result()
                            for future in pending
                        )
                    )

        for future in pending:
            future.add_done_callback(complete)
        complete()
        return result
