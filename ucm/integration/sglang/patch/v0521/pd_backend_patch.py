# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Wire the shared-store backend into the SGLang 0.5.21 PD entry points."""

from contextvars import ContextVar
from functools import wraps


def _resolve_ucm_releases(queue, original_resolve, torch):
    held = queue._deferred_releases
    # Failed transfers enter the queue in the same reduced poll order.
    # Never let a local timeout recycle pages still owned by a running read.
    ready = torch.tensor(
        [
            req.kv_receiver.kv_mgr.is_abort_release_safe(req.req.bootstrap_room, acks)
            for req, _, _, acks in held
        ],
        dtype=torch.int32,
        device="cpu",
    )
    if torch.distributed.get_world_size(queue.gloo_group) > 1:
        torch.distributed.all_reduce(
            ready, op=torch.distributed.ReduceOp.MIN, group=queue.gloo_group
        )
    release, waiting = [], []
    for entry, done in zip(held, ready.tolist(), strict=True):
        (release if done else waiting).append(entry)
    if not release:
        return
    queue._deferred_releases = release
    try:
        return original_resolve(queue)
    finally:
        queue._deferred_releases.extend(waiting)


def _patch_cache_lifecycle(scheduler_cls, UnifiedCacheLinkerWrapper, UnifiedRadixCache):
    original_idle = scheduler_cls.is_fully_idle

    @wraps(original_idle)
    def is_fully_idle(scheduler, for_health_check=False, ignore_waiting=False):
        idle = original_idle(
            scheduler, for_health_check=for_health_check, ignore_waiting=ignore_waiting
        )
        if not idle or for_health_check:
            return idle
        # A failed transfer can leave the native queue before its KV is released.
        manager = getattr(scheduler.tree_cache, "_ucm_pd_manager", None)
        return manager is None or not (manager.request_status or manager.decode_rooms)

    original_reset = UnifiedCacheLinkerWrapper.reset

    @wraps(original_reset)
    def reset(wrapper):
        manager = getattr(wrapper.cache, "_ucm_pd_manager", None)
        if manager is not None:
            manager.prepare_reset()
        return original_reset(wrapper)

    original_release = UnifiedRadixCache.release_host_resources

    @wraps(original_release)
    def release_host_resources(cache):
        manager = getattr(cache, "_ucm_pd_manager", None)
        if manager is not None:
            manager.teardown()
        return original_release(cache)

    scheduler_cls.is_fully_idle = is_fully_idle
    UnifiedCacheLinkerWrapper.reset = reset
    UnifiedRadixCache.release_host_resources = release_host_resources


def apply():
    import torch
    from sglang.srt.arg_groups import choices
    from sglang.srt.disaggregation import decode, prefill, utils
    from sglang.srt.disaggregation.base import KVPoll
    from sglang.srt.disaggregation.utils import DisaggregationMode
    from sglang.srt.managers import disagg_service, scheduler
    from sglang.srt.mem_cache.unified_cache.unified_cache_linker import (
        UnifiedCacheLinkerWrapper,
    )
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
    from sglang.srt.runtime_context import get_disagg, get_memory

    from . import pd_conn, tail_offload_patch

    original_lookup = utils.get_kv_class
    if getattr(original_lookup, "_ucm_pd", False):
        return

    backend = object.__new__(utils.TransferBackend)
    backend._name_ = "UCM"
    backend._value_ = "ucm"
    original_missing = utils.TransferBackend._missing_.__func__

    def missing(cls, value):
        return backend if value == "ucm" else original_missing(cls, value)

    utils.TransferBackend._missing_ = classmethod(missing)
    choices.add_disagg_transfer_backend_choices(["ucm"])
    constructing_queue = ContextVar("ucm_pd_constructing_queue", default=None)

    def make_args():
        queue = constructing_queue.get()
        if queue is None:
            raise RuntimeError("UCM KVArgs construction requires a PD queue")
        args = pd_conn.UcmKVArgs()
        args.bind_scheduler(queue.scheduler, queue.metadata_buffers)
        return args

    classes = {
        utils.KVClassType.KVARGS: make_args,
        utils.KVClassType.MANAGER: pd_conn.UcmKVManager,
        utils.KVClassType.SENDER: pd_conn.UcmKVSender,
        utils.KVClassType.RECEIVER: pd_conn.UcmKVReceiver,
        utils.KVClassType.BOOTSTRAP_SERVER: pd_conn.UcmKVBootstrapServer,
    }

    @wraps(original_lookup)
    def get_kv_class(transfer_backend, class_type):
        if transfer_backend is backend:
            return classes[class_type]
        return original_lookup(transfer_backend, class_type)

    get_kv_class._ucm_pd = True
    for module in (utils, prefill, decode, disagg_service):
        module.get_kv_class = get_kv_class

    def wrap_init(original):
        @wraps(original)
        def init_kv_manager(queue):
            if queue.transfer_backend is not backend:
                return original(queue)
            tail_offload_patch.apply()
            memory, disagg = get_memory(), get_disagg()
            if (
                not memory.enable_unified_cache_external_linker
                or memory.disable_radix_cache
            ):
                raise ValueError("UCM PD requires the external linker and radix cache")
            is_decode = disagg.disaggregation_mode == DisaggregationMode.DECODE.value
            if is_decode and (
                not disagg.disaggregation_decode_enable_radix_cache
                or memory.enable_hierarchical_cache
                or disagg.disaggregation_decode_retraction_backup == "host_pool"
                or queue.scheduler.enable_hisparse
            ):
                raise ValueError("UCM PD Decode requires the device radix cache")
            token = constructing_queue.set(queue)
            try:
                manager = original(queue)
            finally:
                constructing_queue.reset(token)
            return manager

        return init_kv_manager

    for queue_cls in (prefill.PrefillBootstrapQueue, decode.DecodePreallocQueue):
        queue_cls._init_kv_manager = wrap_init(queue_cls._init_kv_manager)

    original_create_sender = prefill.PrefillBootstrapQueue.create_sender

    @wraps(original_create_sender)
    def create_sender(queue, req, num_kv_heads):
        created = original_create_sender(queue, req, num_kv_heads)
        if created and isinstance(req.disagg_kv_sender, pd_conn.UcmKVSender):
            req.disagg_kv_sender.set_request(req)
        return created

    prefill.PrefillBootstrapQueue.create_sender = create_sender

    mixin = prefill.SchedulerDisaggregationPrefillMixin
    original_cache_prefill = mixin.cache_unfinished_disagg_prefill

    @wraps(original_cache_prefill)
    def cache_unfinished_disagg_prefill(scheduler, req, *, chunked=False):
        sender = req.disagg_kv_sender
        if not isinstance(sender, pd_conn.UcmKVSender):
            return original_cache_prefill(scheduler, req, chunked=chunked)

        # UCM needs radix write-through even for intermediate chunks.
        result = original_cache_prefill(scheduler, req, chunked=False)
        if not chunked and req.output_ids:
            pd_conn.maybe_offload_tail(scheduler, req)
        return result

    mixin.cache_unfinished_disagg_prefill = cache_unfinished_disagg_prefill

    def wrap_prefill_retirement(original):
        @wraps(original)
        def retire(scheduler, req):
            result = original(scheduler, req)
            sender = getattr(req, "disagg_kv_sender", None)
            if isinstance(sender, pd_conn.UcmKVSender):
                sender.clear()
            return result

        return retire

    for name in (
        "release_aborted_prefill_waiting_req",
        "_retire_aborted_prefill_result",
    ):
        setattr(mixin, name, wrap_prefill_retirement(getattr(mixin, name)))

    _patch_cache_lifecycle(
        scheduler.Scheduler, UnifiedCacheLinkerWrapper, UnifiedRadixCache
    )

    original_resolve = decode.DecodeTransferQueue.resolve_deferred_releases

    @wraps(original_resolve)
    def resolve_deferred_releases(queue):
        if (
            not queue._deferred_releases
            or get_disagg().disaggregation_transfer_backend != "ucm"
        ):
            return original_resolve(queue)

        return _resolve_ucm_releases(queue, original_resolve, torch)

    decode.DecodeTransferQueue.resolve_deferred_releases = resolve_deferred_releases

    original_poll = prefill.poll_and_all_reduce_attn_cp_tp_group

    @wraps(original_poll)
    def poll_prefill(pollers, attn_cp_cpu_group, attn_tp_cpu_group):
        polls = original_poll(pollers, attn_cp_cpu_group, attn_tp_cpu_group)
        if (
            get_disagg().disaggregation_transfer_backend != "ucm"
            or not polls
            or KVPoll.Failed not in polls
        ):
            return polls
        waiting = torch.zeros(len(polls), dtype=torch.int, device="cpu")
        for i, (poller, poll) in enumerate(zip(pollers, polls, strict=True)):
            if poll == KVPoll.Failed and isinstance(poller, pd_conn.UcmKVSender):
                waiting[i] = poller.poll_after_failure()
        for group in (attn_tp_cpu_group, attn_cp_cpu_group):
            if torch.distributed.get_world_size(group) > 1:
                torch.distributed.all_reduce(
                    waiting, torch.distributed.ReduceOp.MAX, group
                )
        return [
            held or poll for poll, held in zip(polls, waiting.tolist(), strict=True)
        ]

    prefill.poll_and_all_reduce_attn_cp_tp_group = poll_prefill
