#!/usr/bin/env bash
# Launch only the prefill worker for a UCM or Mooncake PD deployment.
set -euo pipefail

# Avoid routing cluster IPs through an HTTP proxy.
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY

host=${SGLANG_HOST_IP:-141.111.65.132}
port=${PORT:-30002}
model_path=${MODEL_PATH:-/home/models/GLM-5.2-W4AFP8}
model_path=${model_path%/}
log_dir=${LOG_DIR:-/home/cwc/LOG/layer_split}
python_bin=${PYTHON_BIN:-python}
script_dir=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ucm_config_file=${UCM_CONFIG_FILE:-"$script_dir/ucm_asu.yaml"}

# The single-node / dual-node PD launcher passes GPU placement here.
tp_size=${TP_SIZE:-8}
attn_cp_size=${ATTN_CP_SIZE:-$tp_size}
mem_fraction=${MEM_FRACTION_STATIC:-0.85}
log_file=${LOG_FILE:-}  # "-" disables the tee and writes to stdout only.
transfer_backend=${DISAGGREGATION_TRANSFER_BACKEND:-ucm}
ucm_linker=${UCM_LINKER:-UcmLayerWiseLinker}

disaggregation_args=(
  --disaggregation-mode prefill
  --disaggregation-transfer-backend "$transfer_backend"
)
if [[ ${UCM_DSA_CACHE_LAYER_SPLIT:-0} == 1 ]]; then
  export UCM_DSA_CACHE_LAYER_SPLIT=1
  disaggregation_args+=(--enable-dsa-cache-layer-split --disable-prefill-cuda-graph)
fi
# UCM PD transfers KV via shared ASU and control via ZMQ TCP, so IB_DEVICE is
# only needed for RDMA backends such as Mooncake.
if [[ $transfer_backend != ucm && -n ${IB_DEVICE:-} ]]; then
  disaggregation_args+=(--disaggregation-ib-device "$IB_DEVICE")
fi
[[ -n ${BOOTSTRAP_PORT:-} ]] && disaggregation_args+=(--disaggregation-bootstrap-port "$BOOTSTRAP_PORT")

placement_args=()
[[ -n ${BASE_GPU_ID:-} ]] && placement_args+=(--base-gpu-id "$BASE_GPU_ID")
[[ -n ${DIST_INIT_ADDR:-} ]] && placement_args+=(--dist-init-addr "$DIST_INIT_ADDR")
[[ -n ${CONTEXT_LENGTH:-} ]] && placement_args+=(--context-length "$CONTEXT_LENGTH")
[[ -n ${KV_CACHE_DTYPE:-} ]] && placement_args+=(--kv-cache-dtype "$KV_CACHE_DTYPE")
[[ -n ${MODEL_LOADER_EXTRA_CONFIG:-} ]] && placement_args+=(--model-loader-extra-config "$MODEL_LOADER_EXTRA_CONFIG")
# Word-split on purpose: EXTRA_ARGS="--foo 1 --bar".
# shellcheck disable=SC2206
extra_args=(${EXTRA_ARGS:-})

if [[ ! -f "$ucm_config_file" || ! -r "$ucm_config_file" ]]; then
  printf 'Cannot read UCM config: %s\n' "$ucm_config_file" >&2
  exit 1
fi

export SGLANG_HOST_IP="$host"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export ENABLE_UCM_PATCH=1
if [[ $transfer_backend == ucm ]]; then
  export ENABLE_UCM_PD_PATCH=1 UCM_PD_SMOKE_LOG=1
else
  unset ENABLE_UCM_PD_PATCH
fi
export SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD=0
export SGLANG_HEALTH_CHECK_TIMEOUT=600
export SGLANG_TIMEOUT_KEEP_ALIVE=600

export SGLANG_DG_CACHE_DIR=${SGLANG_DG_CACHE_DIR:-/home/cache/deep_gemm}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-/home/cache/triton}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-/home/cache/inductor}
export SGLANG_JIT_DEEPGEMM_FAST_WARMUP=1
export SGL_DG_USE_NVRTC=1
export SGLANG_ENABLE_JIT_DEEPGEMM=true
export SGLANG_USE_DEEPGEMM_BMM=true

mkdir -p "$log_dir" "$SGLANG_DG_CACHE_DIR" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
linker_config=$("$python_bin" -c '
import json
import os
import sys

print(json.dumps({
    "linker_module_path": "ucm.integration.sglang.ucm_direct_linker",
    "linker": sys.argv[2],
    "load_mode": os.environ.get("P_UCM_LOAD_MODE") or "layer_wise",
    "linker_extra_config": {"UCM_CONFIG_FILE": os.path.abspath(sys.argv[1])},
}))
' "$ucm_config_file" "$ucm_linker")

launch_cmd=("$python_bin" -m sglang.launch_server \
  --model-path "$model_path" \
  --host "$host" \
  --port "$port" \
  --tool-call-parser glm47 \
  --reasoning-parser glm45 \
  --tensor-parallel-size "$tp_size" \
  --moe-dense-tp-size 1 \
  --attn-cp-size "$attn_cp_size" \
  --enable-prefill-cp \
  --cp-strategy interleave \
  --mem-fraction-static "$mem_fraction" \
  --moe-a2a-backend none \
  --deepep-mode normal \
  --enable-metrics-for-all-schedulers \
  --enable-metrics \
  --enable-cache-report \
  --trust-remote-code \
  --log-level info \
  --watchdog-timeout 3600 \
  --page-size 64 \
  --chunked-prefill-size 16384 \
  "${disaggregation_args[@]}" \
  ${placement_args[@]+"${placement_args[@]}"} \
  --enable-unified-cache-external-linker \
  --unified-cache-external-linker-backend dynamic \
  --unified-cache-external-linker-config "$linker_config" \
  ${extra_args[@]+"${extra_args[@]}"})

if [[ $log_file == - ]]; then
  exec "${launch_cmd[@]}"
fi
# Keep the default log filename used by standalone prefill before the split.
"${launch_cmd[@]}" 2>&1 | tee -i "${log_file:-$log_dir/mix_asu_$(date +%Y%m%d_%H%M%S).log}"
