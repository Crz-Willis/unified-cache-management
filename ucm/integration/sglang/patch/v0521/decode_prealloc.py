# SPDX-License-Identifier: Apache-2.0
"""SGLang v0.5.21 DecodePreallocQueue.pop_preallocated for the #47919 backport.

Source: https://github.com/sgl-project/sglang/blob/v0.5.21/python/sglang/srt/disaggregation/decode.py#L1231-L1721
The function runs with the original decode module globals.
"""

from __future__ import annotations


# Preserve the upstream layout so the scheduling diff stays reviewable.
# fmt: off
def pop_preallocated(
    self,
    rids_to_check: Optional[List[str]] = None,
    pp_good_rids: Optional[List[str]] = None,
    pp_bad_rids: Optional[List[str]] = None,
) -> Tuple[List[DecodeRequest], List[DecodeRequest]]:
    """Pop the preallocated requests from the pending queue (FIFO)."""
    is_pp_mode = self.pp_size > 1
    if is_pp_mode and (pp_good_rids is None or pp_bad_rids is None):
        raise ValueError("PP consensus is required when pp_size > 1")
    if is_pp_mode and rids_to_check is not None:
        raise ValueError("rids_to_check cannot be used in PP mode")

    self._resolve_pending_reqs()
    self._update_handshake_waiters(rids_to_check, pp_good_rids, pp_bad_rids)
    if is_pp_mode:
        rids_to_check = set(pp_good_rids) | set(pp_bad_rids)

    failed_reqs = []
    preallocated_reqs = []
    num_device_preallocated = 0
    indices_to_remove = set()

    # We need to make sure that the sum of inflight tokens and allocatable tokens is greater than maximum input+output length of each inflight request
    # Otherwise it is possible for one request running decode out of memory, while all other requests are in the transfer queue that cannot be retracted.
    retractable_tokens = sum(
        len(r.origin_input_ids) + len(r.output_ids)
        for r in self.scheduler.running_batch.reqs
    )

    uses_swa_tail_prealloc = self._uses_swa_tail_prealloc()
    swa_allocatable_tokens = None
    if self._uses_swa_reservation():
        retractable_swa_tokens = sum(
            self._swa_retractable_len(r) for r in self.scheduler.running_batch.reqs
        )
        full_allocatable_tokens, swa_allocatable_tokens = (
            self._swa_aware_allocatable_token_budgets(
                retractable_tokens=retractable_tokens,
                retractable_swa_tokens=retractable_swa_tokens,
                count_retracted=True,
            )
        )
    else:
        retractable_swa_tokens = 0
        full_allocatable_tokens = self._allocatable_token_budgets(
            retractable_tokens=retractable_tokens, count_retracted=True
        )
    reserved_restore_tokens = self._hicache_pending_restore_tokens()
    full_allocatable_tokens -= reserved_restore_tokens
    # Sort by priority before any index-based bookkeeping so that both the
    # abort-scan loop and the preallocation loop operate on the same order.
    if self.scheduler.enable_priority_scheduling:
        priority_sign = (
            1 if self.scheduler.schedule_low_priority_values_first else -1
        )
        self.queue.sort(key=lambda r: r.req.priority * priority_sign)

    # First, remove all failed requests from the queue
    for i, decode_req in enumerate(self.queue):
        if rids_to_check is not None and decode_req.req.rid not in rids_to_check:
            continue
        if isinstance(decode_req.req.finished_reason, FINISH_ABORT):
            if not getattr(decode_req.req, "finished_output", False):
                self.scheduler.output_streamer.stream_output(
                    [decode_req.req],
                    decode_req.req.return_logprob,
                )
            decode_req.kv_receiver.clear()
            decode_req.kv_receiver = None
            failed_reqs.append(decode_req)
            indices_to_remove.add(i)

    # DecodeRequest is shared between self.queue and self.pending_reqs;
    # drop failed reqs from both
    if failed_reqs:
        failed_ids = {id(r) for r in failed_reqs}
        self.pending_reqs = [
            r for r in self.pending_reqs if id(r) not in failed_ids
        ]

    # HiSparse physical constraint: max requests by device buffer capacity.
    # Each admitted req needs padded_buffer_size from hisparse device pool.
    # waiting_queue reqs already have device buffers (allocated in admit_request_direct),
    # only transfer_queue reqs are pending device buffer allocation.
    hisparse_req_budget = float("inf")
    if self.scheduler.enable_hisparse:
        hisparse_avail = (
            self.token_to_kv_pool_allocator.hisparse_attn_allocator.available_size()
        )
        hisparse_req_budget = max(
            0,
            hisparse_avail // self.scheduler.hisparse_coordinator.padded_buffer_size
            - len(self.transfer_queue.queue),
        )

    if self.scheduler.enable_lora:
        running_batches = (
            self.scheduler.running_mbs
            if is_pp_mode
            else (self.scheduler.running_batch,)
        )
        # Include finished requests; GPU work may still use their adapters.
        running_loras = {
            req.lora_id for batch in running_batches for req in batch.reqs
        }
        running_loras.update(r.req.lora_id for r in self.transfer_queue.queue)
        running_loras.update(req.lora_id for req in self.scheduler.waiting_queue)

    # Then, preallocate the remaining requests if possible
    for i, decode_req in enumerate(self.queue):
        if rids_to_check is not None and decode_req.req.rid not in rids_to_check:
            continue

        if i in indices_to_remove:
            continue

        if not decode_req.waiting_for_input:
            continue

        fallback = getattr(decode_req, "_ucm_prefetch_rejected", False)
        if fallback and not self.tree_cache.check_prefetch_progress(
            decode_req.req.cache_request_handle
        ):
            break

        if self.req_to_metadata_buffer_idx_allocator.available_size() <= 0:
            break

        if self.scheduler.enable_lora and not self.scheduler.can_schedule_lora_req(
            decode_req.req, running_loras
        ):
            continue

        if (
            get_disagg().disaggregation_decode_host_receive_threshold > 0
            and not decode_req.is_rebootstrap
            and not _is_fake_transfer(decode_req.req)
            and decode_req.kv_receiver.supports_host_destination
            and self.scheduler.pool_stats_observer.get_pool_stats().full_token_usage
            >= get_disagg().disaggregation_decode_host_receive_threshold
        ):
            if not self._pre_alloc_host(decode_req):
                break
            preallocated_reqs.append(decode_req)
            indices_to_remove.add(i)
            if self.scheduler.enable_lora:
                running_loras.add(decode_req.req.lora_id)
            continue

        if self.req_to_token_pool.available_size() <= 0:
            break

        # Hybrid models (e.g. K3 with KDA): guard against prealloc
        # draining the mamba pool before the KV pool (would assert "Not
        # enough space for mamba cache"). Evict a cached mamba slot from
        # the radix tree first (only if it manages mamba states;
        # ChunkCache.evict is a no-op), else stop.
        mamba_allocator = getattr(self.req_to_token_pool, "mamba_allocator", None)
        if mamba_allocator is not None and mamba_allocator.available_size() <= 0:
            supports_mamba = self.tree_cache.supports_mamba()
            if supports_mamba and hasattr(self.tree_cache, "evict"):
                self.tree_cache.evict(EvictParams(num_tokens=0, mamba_num=1))
            if mamba_allocator.available_size() <= 0:
                break

        if hisparse_req_budget <= 0:
            break

        # Memory estimation: don't add if the projected memory cannot be met
        # TODO: add new_token ratio
        origin_input_len = self._rebootstrap_prefill_len(decode_req.req)
        prefix_match: Optional[DecodePrefixMatch] = None
        use_decode_radix_cache = (
            get_disagg().disaggregation_decode_enable_radix_cache
            and not decode_req.is_rebootstrap
        )
        if use_decode_radix_cache:
            # SGLang #47919 caps both device and storage hits before locking.
            fill_len = self._pre_alloc_fill_len(decode_req.req)
            if uses_swa_tail_prealloc:
                req = decode_req.req
                cap = fill_len - self._swa_tail_len(fill_len)
                result = match_prefix_for_req(
                    self.tree_cache,
                    req,
                    req.origin_input_ids[:cap],
                    cow_mamba=self.tree_cache.supports_mamba(),
                    include_req=True,
                )
                req.lock_receipt = self.tree_cache.inc_lock_ref(
                    result.last_device_node
                ).to_dec_params()
                prefix_match = self._build_decode_prefix_match(
                    req, result, max_prefix_len=cap
                )
            else:
                prefix_match = self._match_prefix_and_lock(decode_req.req)
            prefix_indices = prefix_match.prefix_indices
            # prefix_len: tokens already on device (L1 hit).
            # total_prefix_len: full prefix promised to prefill
            # (L1 + L2 host hit + L3 storage hit), sent as PD
            # protocol's `decode_prefix_len`. The [prefix_len, total)
            # gap is filled by HiCache loadback later.
            prefix_len = prefix_match.l1_prefix_len
            total_prefix_len = prefix_match.decode_prefix_len

            # Decode transfers the SWA tail fresh, so retain only the
            # full-attention prefix lock needed for reuse.
            if (
                uses_swa_tail_prealloc
                and prefix_match.l1_prefix_len > 0
                and hasattr(self.tree_cache, "dec_swa_lock_only")
            ):
                self.tree_cache.dec_swa_lock_only(
                    decode_req.req.last_node, decode_req.req.lock_receipt
                )
                decode_req.req.swa_prefix_lock_released = True

            required_alloc_tokens = self._required_alloc_tokens(
                fill_len=fill_len, prefix_len=prefix_len
            )
            # Matching may lock previously-evictable radix pages, so refresh
            # the admission budget against the post-lock pool state before we
            # decide whether this request still fits.
            full_allocatable_tokens = self._allocatable_token_budgets(
                retractable_tokens=retractable_tokens,
                count_retracted=True,
                extra_reserved_reqs=num_device_preallocated,
                hicache_reserved_tokens=reserved_restore_tokens,
            )
            if uses_swa_tail_prealloc:
                swa_allocatable_tokens = self._swa_tail_allocatable_token_budget(
                    retractable_tokens=retractable_tokens,
                    retractable_swa_tokens=retractable_swa_tokens,
                    count_retracted=True,
                    extra_reserved_reqs=num_device_preallocated,
                )
        else:
            prefix_indices = None
            prefix_len = 0
            total_prefix_len = 0
            required_alloc_tokens = self._pre_alloc_fill_len(decode_req.req)

        full_required_for_admission = self._required_admission_tokens(
            decode_req.req, required_alloc_tokens, prefix_len, retractable_tokens
        )
        swa_required_for_admission = 0
        swa_len = required_alloc_tokens
        if uses_swa_tail_prealloc:
            _, swa_required = self._prealloc_required_tokens(decode_req.req)
            _, swa_len = self._prealloc_kv_lens(decode_req.req)
            max_new_tokens = min(
                decode_req.req.sampling_params.max_new_tokens,
                CLIP_MAX_NEW_TOKEN,
            )
            swa_required_for_admission = max(
                swa_required,
                swa_len + max_new_tokens - retractable_swa_tokens,
            )
        elif swa_allocatable_tokens is not None:
            swa_required_for_admission = full_required_for_admission

        if not self._prealloc_reservation_fits(
            full_required_for_admission,
            swa_required_for_admission,
            full_allocatable_tokens=full_allocatable_tokens,
            swa_allocatable_tokens=swa_allocatable_tokens,
        ):
            if prefix_match is not None and prefix_match.l1_prefix_len > 0:
                self._release_matched_prefix_lock(decode_req.req)
            break

        if swa_allocatable_tokens is not None:
            reclaim_error = self._reclaim_swa_tail_capacity(
                swa_len,
                decode_req.req.rid,
                full_len=required_alloc_tokens,
            )
            if reclaim_error is not None:
                if prefix_match is not None and prefix_match.l1_prefix_len > 0:
                    self._release_matched_prefix_lock(decode_req.req)
                logger.error(reclaim_error)
                prepare_abort(
                    decode_req.req,
                    reclaim_error,
                    status_code=HTTPStatus.SERVICE_UNAVAILABLE,
                )
                self.scheduler.output_streamer.stream_output(
                    [decode_req.req], decode_req.req.return_logprob
                )
                decode_req.kv_receiver.clear()
                decode_req.kv_receiver = None
                failed_reqs.append(decode_req)
                indices_to_remove.add(i)
                continue
        # SGLang #47919: advertise only the prefix accepted by the linker.
        if prefix_match is not None and not fallback:
            self._start_hicache_prefetch(decode_req.req, prefix_match)
            total_prefix_len = prefix_match.decode_prefix_len
            # A rejected peer may still own slots in the admission budget.
            if (
                not prefix_match.prefetch_registered
                and not self.tree_cache.check_prefetch_progress(
                    decode_req.req.cache_request_handle
                )
            ):
                decode_req._ucm_prefetch_rejected = True
                if prefix_len:
                    self._release_matched_prefix_lock(decode_req.req)
                break
        dst_kv_indices = self._pre_alloc(
            decode_req.req,
            prefix_indices,
            prefix_len,
            total_prefix_len,
        )
        decode_req.prefix_match = prefix_match
        hisparse_req_budget -= 1
        # Recompute from actual pool state for the next queue entry.
        # This accounts for page rounding and newly locked evictable cache.
        if (
            prefix_match is not None
            and not self.scheduler.enable_decode_linker_prefetch
        ):
            reserved_restore_tokens += prefix_match.restore_token_count
        full_allocatable_tokens = self._allocatable_token_budgets(
            retractable_tokens=retractable_tokens,
            count_retracted=True,
            extra_reserved_reqs=num_device_preallocated + 1,
            hicache_reserved_tokens=reserved_restore_tokens,
        )
        if swa_allocatable_tokens is not None:
            swa_allocatable_tokens = self._swa_tail_allocatable_token_budget(
                retractable_tokens=retractable_tokens,
                retractable_swa_tokens=retractable_swa_tokens,
                count_retracted=True,
                extra_reserved_reqs=num_device_preallocated + 1,
            )
        decode_req.req.kv.cache_protected_len = total_prefix_len

        page_size = self.token_to_kv_pool_allocator.page_size
        kv_transfer_page_size = page_size
        raw_kv_indices = self.req_to_token_pool.req_to_token[
            decode_req.req.kv.req_pool_idx
        ][total_prefix_len:origin_input_len]
        if self.scheduler.enable_hisparse:
            # Direct-to-host sends host/C4 rows; keep allocator.page_size
            # logical and use the compressed page size only for these indices.
            kv_transfer_page_size = getattr(
                self.token_to_kv_pool_allocator,
                "hisparse_page_size",
                page_size,
            )
            kv_indices = dst_kv_indices[: origin_input_len - prefix_len]
        else:
            # Only send delta indices (beyond prefix) to prefill.
            kv_indices = (
                self.token_to_kv_pool_allocator.translate_kv_indices_for_transfer(
                    raw_kv_indices
                )
            )

        seq_len = origin_input_len

        def _mamba_payload():
            return [
                self.req_to_token_pool.translate_mamba_indices(
                    self.req_to_token_pool.req_index_to_mamba_index_mapping[
                        decode_req.req.kv.req_pool_idx
                    ]
                )
                .cpu()
                .numpy()
            ]

        def _swa_payload():
            window_size = self.scheduler.sliding_window_size
            window_start = max(total_prefix_len, seq_len - window_size)
            window_start = page_align_floor(window_start, page_size)
            window_kv_indices_full = self.req_to_token_pool.req_to_token[
                decode_req.req.kv.req_pool_idx, window_start:seq_len
            ]
            window_kv_indices_swa = (
                self.token_to_kv_pool_allocator.translate_swa_indices_for_transfer(
                    window_kv_indices_full
                )
            )
            return kv_to_page_indices(window_kv_indices_swa, page_size)

        def _full_kv_pages_payload():
            kv_indices_full = self.req_to_token_pool.req_to_token[
                decode_req.req.kv.req_pool_idx, :seq_len
            ]
            # Indexer lives on device pool; always use device page_size
            device_page_size = self.token_to_kv_pool.page_size
            return kv_to_page_indices(kv_indices_full, device_page_size)

        def _dsa_tail_payload():
            return get_dsa_tail_state_indices(
                self.token_to_kv_pool,
                decode_req.req.kv.req_pool_idx,
                seq_len,
            )

        def _qsa_pending_payload():
            # Match the prefill request-pool row positionally; the two
            # req_pool_idx values need not be equal.
            return get_qsa_pending_state_indices(decode_req.req)

        def _swa_ring_payload():
            # Mirror of prefill _swa_ring_payload using this side's req_pool_idx.
            # Same window positions and order -> positional match with prefill.
            ring_stride = self.token_to_kv_pool.unified_swa_ring_size
            window_size = self.token_to_kv_pool.unified_swa_window
            window_start = max(0, seq_len - window_size)
            positions = np.arange(window_start, seq_len, dtype=np.int64)
            state_slot = int(decode_req.req.kv.req_pool_idx)
            ring_rows = state_slot * ring_stride + (positions % ring_stride)
            return ring_rows.astype(np.int32)

        def _request_state_payload():
            return self.token_to_kv_pool.request_state_transfer_indices(
                int(decode_req.req.kv.req_pool_idx), seq_len
            )

        state_types = self.kv_manager.kv_args.state_types
        if StateType.DSV4_REQUEST_STATE in state_types:
            clear_request_state = getattr(
                self.token_to_kv_pool, "clear_request_scoped_state", None
            )
            if clear_request_state is not None:
                clear_request_state(int(decode_req.req.kv.req_pool_idx))
        payloads = {
            StateType.MAMBA: _mamba_payload,
            StateType.QSA_PENDING: _qsa_pending_payload,
            StateType.QSA_COMPRESSED: _full_kv_pages_payload,
            StateType.SWA: _swa_payload,
            # The storage prefix is still private. Only the delta has valid row slots.
            StateType.DSA: lambda: kv_to_page_indices(
                raw_kv_indices, self.token_to_kv_pool.page_size
            ),
            StateType.DSA_TAIL: _dsa_tail_payload,
            StateType.MINIMAX_INDEX_K: _full_kv_pages_payload,
            StateType.MINIMAX_DENSE_KV: _full_kv_pages_payload,
            StateType.SWA_RING: _swa_ring_payload,
            StateType.DSV4_REQUEST_STATE: _request_state_payload,
            StateType.BLOCK_SCALE: _full_kv_pages_payload,
            StateType.BLOCK_SCALE_SWA: _swa_payload,
        }
        if _is_npu and isinstance(self.token_to_kv_pool, DeepSeekV4TokenToKVPool):
            from sglang.srt.hardware_backend.npu.dsv4.dsv4_common_hooks import (
                dsv4_state_payloads,
            )

            payloads.update(
                dsv4_state_payloads(
                    self.req_to_token_pool,
                    decode_req.req.kv.req_pool_idx,
                    seq_len,
                    self.token_to_kv_pool_allocator.page_size,
                    prefix_len=total_prefix_len,
                )
            )
        state_indices: Optional[List] = [
            payloads[st]() if st in payloads else None for st in state_types
        ]

        device_page_indices = None
        if (
            self.scheduler.enable_hisparse
            and isinstance(self.token_to_kv_pool, DeepSeekV4TokenToKVPool)
            and not _is_fake_transfer(decode_req.req)
        ):
            # alloc_logical_only() already allocated the shared logical pages
            # used by C4 indexer and C128 KV. These device buffers do not use
            # the C4 sparse physical-slot mapping; carry their logical page IDs
            # alongside the independently allocated C4 host page IDs.
            full_kv_indices = self.req_to_token_pool.req_to_token[
                decode_req.req.kv.req_pool_idx,
                prefix_len:origin_input_len,
            ]
            device_page_indices = kv_to_page_indices(
                full_kv_indices,
                page_size,
            ).astype(np.int32)
            if self.transfer_backend != TransferBackend.MOONCAKE:
                raise NotImplementedError(
                    "DSV4 HiSparse direct PD transfer currently requires "
                    "the Mooncake backend"
                )
        metadata_kwargs = {"decode_prefix_len": total_prefix_len}
        if device_page_indices is not None:
            metadata_kwargs["device_kv_indices"] = device_page_indices
        self._send_kv_metadata(
            decode_req,
            kv_indices,
            kv_transfer_page_size,
            state_indices,
            **metadata_kwargs,
        )
        num_device_preallocated += 1
        preallocated_reqs.append(decode_req)
        indices_to_remove.add(i)
        if self.scheduler.enable_lora:
            running_loras.add(decode_req.req.lora_id)

    if failed_reqs:
        failed_ids = {id(r) for r in failed_reqs}
        self.pending_reqs = [
            r for r in self.pending_reqs if id(r) not in failed_ids
        ]

    self.queue = [
        entry for i, entry in enumerate(self.queue) if i not in indices_to_remove
    ]

    return preallocated_reqs, failed_reqs
# fmt: on
