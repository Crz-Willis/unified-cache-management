"""Add dynamic and legacy UCM selection to SGLang v0.5.20's linker factory."""

from __future__ import annotations


def apply(*, dsa_layer_split_only: bool = False) -> None:
    """Patch SGLang v0.5.20's private unified-cache factory."""
    from sglang.srt.mem_cache import registry

    original = registry._create_unified_radix_cache
    if getattr(original, "_ucm_patched", False):
        return

    def create_unified_radix_cache(ctx, server_args, params):
        # Keep the release factory's pool and counter setup for both selectors.
        from sglang.srt.hardware_backend.mlx.runtime import use_mlx
        from sglang.srt.mem_cache.unified_cache.components import ComponentType
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
        from sglang.srt.runtime_context import get_disagg, get_memory

        if dsa_layer_split_only:
            from sglang.srt.runtime_context import get_parallel

            memory = get_memory()
            if (
                not memory.enable_unified_cache_external_linker
                or memory.unified_cache_external_linker_backend != "dynamic"
            ):
                return original(ctx, server_args, params)
            if (
                not get_parallel().enable_dsa_cache_layer_split
                or get_disagg().disaggregation_mode != "prefill"
                or ctx.enable_hierarchical_cache
                or ctx.is_hybrid_swa
                or ctx.is_hybrid_ssm
                or not getattr(
                    params.token_to_kv_pool_allocator.get_kvcache(),
                    "layer_shard_enabled",
                    False,
                )
            ):
                raise ValueError(
                    "UCM DSA layer split requires a split DSA PD prefill pool."
                )

        if get_disagg().disaggregation_decode_retraction_backup == "host_pool":
            if ctx.is_hybrid_ssm:
                raise ValueError("Host-pool retraction does not support Mamba models.")
            if ctx.is_hybrid_swa and ctx.full_tokens_per_layer == 0:
                raise ValueError(
                    "Host-pool retraction does not support pure-SWA models."
                )

        tree_components = [ComponentType.FULL]
        if ctx.is_hybrid_swa:
            tree_components.append(ComponentType.SWA)
        if ctx.is_hybrid_ssm:
            tree_components.append(ComponentType.MAMBA)

        if hasattr(params.req_to_token_pool, "req_to_c128_sidecar"):
            from sglang.srt.hardware_backend.npu.dsv4.c128_sidecar_component import (
                C128SidecarComponent,
            )

            tree_components.append(ComponentType.C128)
            params.component_registry_override = {
                **(params.component_registry_override or {}),
                ComponentType.C128: C128SidecarComponent,
            }

        params.tree_components = tuple(tree_components)
        if use_mlx() and ctx.is_hybrid_ssm:
            from sglang.srt.hardware_backend.mlx.kv_cache.auxiliary_state import (
                MlxAuxiliaryStateComponent,
            )

            params.component_registry_override = {
                ComponentType.MAMBA: MlxAuxiliaryStateComponent,
            }

        cache = UnifiedRadixCache(params)
        if (
            ctx.enable_hierarchical_cache
            or get_disagg().disaggregation_decode_retraction_backup == "host_pool"
        ):
            cache.init_hicache(server_args, params)
            ctx.tp_worker.register_hicache_layer_transfer_counter(
                cache.cache_controller.layer_done_counter
            )
        elif get_memory().enable_unified_cache_external_linker:
            backend = get_memory().unified_cache_external_linker_backend
            if backend == "dynamic":
                from .linker_factory import create_dynamic_linker

                model_runner = getattr(ctx.tp_worker, "model_runner", None)
                linker = create_dynamic_linker(
                    server_args,
                    params,
                    components=set(cache.components),
                    forward_stream=getattr(model_runner, "forward_stream", None),
                )
            elif backend == "mooncake":
                from sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker import (
                    MooncakeDirectLinker,
                )

                linker_cls = MooncakeDirectLinker
            elif backend == "mori":
                from sglang.srt.mem_cache.storage.umbp.umbp_direct_linker import (
                    UMBPDirectLinker,
                )

                linker_cls = UMBPDirectLinker
            elif backend == "ucm":
                from ucm.integration.sglang.ucm_direct_linker import UcmDirectLinker

                linker_cls = UcmDirectLinker
            else:
                raise ValueError(
                    f"Unknown unified cache external linker backend: {backend!r}"
                )

            if backend != "dynamic":
                linker = linker_cls(
                    server_args, params, components=set(cache.components)
                )
            cache.init_cache_linker(linker)
            counter = cache.linker.layer_done_counter
            kvcache = params.token_to_kv_pool_allocator.get_kvcache()
            kvcache.register_layer_transfer_counter(counter)
            ctx.tp_worker.register_hicache_layer_transfer_counter(counter)
            if getattr(linker, "layerwise_save_enabled", False):
                from ucm.integration.sglang.ucm_direct_linker import UcmLayerWiseLinker

                from . import layerwise_put_patch

                if isinstance(linker, UcmLayerWiseLinker):
                    layerwise_put_patch.bind(cache, ctx.tp_worker, linker)
            if getattr(linker, "_owned_layers", None) is not None:
                from ucm.integration.sglang.dsa_layer_split import bind_worker

                # Wrap the worker forward after any layerwise PUT hooks are installed.
                bind_worker(ctx.tp_worker, counter)
        return cache

    create_unified_radix_cache._ucm_patched = True
    registry._create_unified_radix_cache = create_unified_radix_cache
