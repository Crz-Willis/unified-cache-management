"""Track in-flight UcmDirectLinker offload writes by page key."""

from __future__ import annotations

import threading
from concurrent.futures import Future
from typing import Any

from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer


class OffloadWriteTracker:
    """Observe a linker's offload queue and wait for specific KV page keys."""

    def __init__(self, linker: Any) -> None:
        self._linker = linker
        self._lock = threading.Lock()
        self._inflight_keys: dict[str, set[Future[bool]]] = {}

    def on_enqueue(
        self, transfers: list[PoolTransfer]
    ) -> tuple[tuple[str, ...], Future[bool]] | None:
        keys = tuple(
            key
            for transfer in transfers
            if transfer.name == PoolName.KV
            for key in transfer.keys
        )
        if not keys:
            return None
        receipt: Future[bool] = Future()
        with self._lock:
            for key in keys:
                self._inflight_keys.setdefault(key, set()).add(receipt)
        return keys, receipt

    def on_done(
        self, token: tuple[tuple[str, ...], Future[bool]], success: bool
    ) -> None:
        keys, receipt = token
        with self._lock:
            for key in keys:
                bucket = self._inflight_keys.get(key)
                if bucket is not None:
                    bucket.discard(receipt)
                    if not bucket:
                        self._inflight_keys.pop(key, None)
        if not receipt.done():
            receipt.set_result(success)

    def on_worker_exit(self) -> None:
        with self._lock:
            remaining = [
                receipt for bucket in self._inflight_keys.values() for receipt in bucket
            ]
            self._inflight_keys.clear()
        for receipt in remaining:
            if not receipt.done():
                receipt.set_result(False)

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
        get_layerwise = getattr(self._linker, "get_layerwise_receipts", None)
        for key in remaining:
            lw_receipts = get_layerwise([key]) if callable(get_layerwise) else ()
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
                        committed_ok and all(future.result() for future in pending)
                    )

        for future in pending:
            future.add_done_callback(complete)
        complete()
        return result
