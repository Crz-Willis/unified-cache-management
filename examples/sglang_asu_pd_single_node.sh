#!/usr/bin/env bash
# Single-node PD test for UCM + DSA cache layer split with a fake ASU.
#
#   prefill  GPU [P_BASE_GPU, P_BASE_GPU+P_TP)  sglang_asu_pd_prefill.sh, UCM linker, layer split
#   decode   GPU [D_BASE_GPU, D_BASE_GPU+D_TP)  UCM PD decode (full-replica UCM linker) or Mooncake decode
#   router   sglang_router PD mode
#
# Both workers load the full model, so on one 8 x H20-3e node (about 140 GiB
# HBM per card) the default is GLM-5.2-W4AFP8 with TP4 + TP4. GLM-5-FP8
# (about 705G) needs TP8 and cannot fit two copies on one node.
#
# Usage:
#   bash examples/sglang_asu_pd_single_node.sh start    # preflight, P + D, router
#   bash examples/sglang_asu_pd_single_node.sh smoke    # request, flush cache, request again
#   bash examples/sglang_asu_pd_single_node.sh status
#   bash examples/sglang_asu_pd_single_node.sh stop
#
# Common overrides (environment):
#   MODEL_PATH, SGLANG_HOST_IP, PYTHON_BIN, LOG_DIR, UCM_CONFIG_FILE
#   DISAGGREGATION_TRANSFER_BACKEND=ucm (or mooncake)
#   P_UCM_LINKER=UcmLayerWiseLinker D_UCM_LINKER=UcmDirectLinker
#   P_TP=4 D_TP=4 P_BASE_GPU=0 D_BASE_GPU=$P_TP D_DP=1 (D_DP>1 enables DP attention)
#   P_PORT=31002 D_PORT=31001 ROUTER_PORT=31345 BOOTSTRAP_PORT=31145
#   P_IB_DEVICE / D_IB_DEVICE (only used when DISAGGREGATION_TRANSFER_BACKEND!=ucm)
#   UCM_DSA_CACHE_LAYER_SPLIT=1 (0 = full-replica UCM prefill, for comparison)
#   KV_CACHE_DTYPE, CONTEXT_LENGTH  (applied to both workers; must match)
#   P_EXTRA_ARGS, D_EXTRA_ARGS
set -euo pipefail

script_dir=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
action=${1:-start}

host=${SGLANG_HOST_IP:-141.111.65.134}
model_path=${MODEL_PATH:-/home/models/GLM-5.2-W4AFP8}
python_bin=${PYTHON_BIN:-python}
log_dir=${LOG_DIR:-/home/cwc/LOG/layer_split}
state_dir=${STATE_DIR:-$log_dir/current}
ucm_config_file=${UCM_CONFIG_FILE:-"$script_dir/ucm_asu.yaml"}
transfer_backend=${DISAGGREGATION_TRANSFER_BACKEND:-ucm}
p_ucm_linker=${P_UCM_LINKER:-UcmLayerWiseLinker}
d_ucm_linker=${D_UCM_LINKER:-UcmDirectLinker}

p_tp=${P_TP:-4}
d_tp=${D_TP:-4}
p_base_gpu=${P_BASE_GPU:-0}
d_base_gpu=${D_BASE_GPU:-$p_tp}
d_dp=${D_DP:-1}
gpu_count=${GPU_COUNT:-8}

p_port=${P_PORT:-31002}
d_port=${D_PORT:-31001}
router_port=${ROUTER_PORT:-31345}
bootstrap_port=${BOOTSTRAP_PORT:-31145}
p_dist_port=${P_DIST_PORT:-31500}
d_dist_port=${D_DIST_PORT:-31501}
prefill_bootstrap_url="http://$host:$bootstrap_port/route?prefill_dp_rank=-1&prefill_cp_rank=-1&target_tp_rank=-1&target_pp_rank=-1"

# Optional IB devices; unused by UCM PD and auto-detected by Mooncake when unset.
p_ib_device=${P_IB_DEVICE:-}
d_ib_device=${D_IB_DEVICE:-}

layer_split=${UCM_DSA_CACHE_LAYER_SPLIT:-1}
ready_timeout=${READY_TIMEOUT:-1800}
mem_fraction=${MEM_FRACTION_STATIC:-0.85}
d_max_running=${D_MAX_RUNNING_REQUESTS:-32}
d_cuda_graph_bs=${D_CUDA_GRAPH_MAX_BS:-32}

log() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

pid_alive() { [[ -f $1 ]] && kill -0 "$(cat "$1")" 2>/dev/null; }

http_ok() { curl -sf -m 3 -o /dev/null "$1"; }

# Each role is started with setsid, so its pid is also its process group id.
stop_role() {
  local role=$1 pid_file=$state_dir/$1.pid pid
  [[ -f $pid_file ]] || return 0
  pid=$(cat "$pid_file")
  if kill -0 "$pid" 2>/dev/null; then
    log "stopping $role (pgid $pid)"
    kill -TERM -- "-$pid" 2>/dev/null || true
    for _ in $(seq 1 30); do
      kill -0 "$pid" 2>/dev/null || break
      sleep 1
    done
    kill -KILL -- "-$pid" 2>/dev/null || true
  fi
  rm -f "$pid_file"
}

stop_all() {
  stop_role router
  stop_role decode
  stop_role prefill
}

wait_ready() {
  local role=$1 url=$2 log_file=$3 pid_role=${4:-$1} waited=0
  until http_ok "$url"; do
    if ! pid_alive "$state_dir/$pid_role.pid"; then
      printf '%s exited before it became ready; tail of %s:\n' "$role" "$log_file" >&2
      tail -n 40 "$log_file" >&2 || true
      return 1
    fi
    if (( waited >= ready_timeout )); then
      printf '%s not ready after %ss; see %s\n' "$role" "$ready_timeout" "$log_file" >&2
      return 1
    fi
    sleep 10
    waited=$((waited + 10))
  done
  log "$role ready: $url"
}

port_in_use() {
  ss -ltn 2>/dev/null | awk '{print $4}' | grep -Eq "[:.]$1\$"
}

preflight() {
  command -v curl >/dev/null || die "curl not found"
  command -v setsid >/dev/null || die "setsid not found"
  [[ -r $ucm_config_file ]] || die "cannot read UCM config: $ucm_config_file"
  [[ -d $model_path ]] || die "model path not found: $model_path"

  (( p_base_gpu + p_tp <= d_base_gpu || d_base_gpu + d_tp <= p_base_gpu )) \
    || die "prefill GPUs [$p_base_gpu,+$p_tp) overlap decode GPUs [$d_base_gpu,+$d_tp)"
  (( p_base_gpu + p_tp <= gpu_count && d_base_gpu + d_tp <= gpu_count )) \
    || die "GPU range exceeds GPU_COUNT=$gpu_count"
  (( d_dp >= 1 && d_tp % d_dp == 0 )) || die "D_TP=$d_tp must be divisible by D_DP=$d_dp"

  local port
  for port in "$p_port" "$d_port" "$router_port" "$bootstrap_port" "$p_dist_port" "$d_dist_port"; do
    if port_in_use "$port"; then
      die "port $port is already listening; stop the owner or override the *_PORT variables"
    fi
  done

  # Each worker holds a full model copy (about 93 GB per card for W4AFP8 TP4),
  # so the selected GPUs must be essentially empty.
  if [[ ${SKIP_GPU_CHECK:-0} != 1 ]] && command -v nvidia-smi >/dev/null; then
    local busy
    busy=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits |
      awk -F', ' -v lo1="$p_base_gpu" -v n1="$p_tp" -v lo2="$d_base_gpu" -v n2="$d_tp" \
        '(($1>=lo1 && $1<lo1+n1) || ($1>=lo2 && $1<lo2+n2)) && $2>2048 {printf "GPU%s=%sMiB ", $1, $2}')
    [[ -z $busy ]] || die "GPUs already in use: ${busy}(set SKIP_GPU_CHECK=1 to ignore)"
  fi

  "$python_bin" -c 'import sglang, sglang_router, ucm' 2>/dev/null \
    || die "$python_bin cannot import sglang, sglang_router and ucm"

  # The fake ASU writes under these directories; create them if possible.
  local dir
  for dir in $(awk -F'"' '/storage_backends:|asu_fake_backend_path:/ {print $2}' "$ucm_config_file"); do
    mkdir -p "$dir" 2>/dev/null || true
    [[ -w $dir ]] || die "fake ASU directory is not writable: $dir"
  done
}

common_env() {
  export SGLANG_HOST_IP=$host
  export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((gpu_count - 1)))}
  export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=${SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT:-600}
  export SGLANG_DISAGGREGATION_WAITING_TIMEOUT=${SGLANG_DISAGGREGATION_WAITING_TIMEOUT:-600}
  export SGLANG_DISAGGREGATION_HEARTBEAT_MAX_FAILURE=${SGLANG_DISAGGREGATION_HEARTBEAT_MAX_FAILURE:-6}
  export SGLANG_HEALTH_CHECK_TIMEOUT=600
  export SGLANG_TIMEOUT_KEEP_ALIVE=600
  export SGLANG_DG_CACHE_DIR=${SGLANG_DG_CACHE_DIR:-/home/cache/deep_gemm}
  export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-/home/cache/triton}
  export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-/home/cache/inductor}
  export SGLANG_JIT_DEEPGEMM_FAST_WARMUP=1
  export SGL_DG_USE_NVRTC=1
  export SGLANG_ENABLE_JIT_DEEPGEMM=true
  export SGLANG_USE_DEEPGEMM_BMM=true
}

start_prefill() {
  local log_file=$state_dir/prefill.log
  log "starting prefill: GPU $p_base_gpu..$((p_base_gpu + p_tp - 1)), TP/CP $p_tp, backend=$transfer_backend, linker=$p_ucm_linker, layer split=$layer_split"
  (
    export PORT=$p_port TP_SIZE=$p_tp ATTN_CP_SIZE=$p_tp BASE_GPU_ID=$p_base_gpu
    # SGLang also uses the dist-init host to register prefill ranks.
    export DIST_INIT_ADDR="$host:$p_dist_port" BOOTSTRAP_PORT=$bootstrap_port
    export DISAGGREGATION_MODE=prefill DISAGGREGATION_TRANSFER_BACKEND=$transfer_backend
    export UCM_DSA_CACHE_LAYER_SPLIT=$layer_split UCM_LINKER=$p_ucm_linker
    if [[ $transfer_backend != ucm && -n $p_ib_device ]]; then
      export IB_DEVICE=$p_ib_device
    else
      unset IB_DEVICE
    fi
    export MODEL_PATH=$model_path PYTHON_BIN=$python_bin UCM_CONFIG_FILE=$ucm_config_file
    export LOG_DIR=$state_dir LOG_FILE=- EXTRA_ARGS=${P_EXTRA_ARGS:-}
    exec setsid bash "$script_dir/sglang_asu_pd_prefill.sh" >"$log_file" 2>&1 </dev/null
  ) &
  echo $! >"$state_dir/prefill.pid"
}

start_decode() {
  local log_file=$state_dir/decode.log
  local args=(
    --model-path "$model_path"
    --host "$host"
    --port "$d_port"
    --trust-remote-code
    --tool-call-parser glm47
    --reasoning-parser glm45
    --tensor-parallel-size "$d_tp"
    --base-gpu-id "$d_base_gpu"
    --dist-init-addr "127.0.0.1:$d_dist_port"
    --moe-dense-tp-size 1
    --moe-a2a-backend none
    --mem-fraction-static "$mem_fraction"
    --max-running-requests "$d_max_running"
    --cuda-graph-max-bs-decode "$d_cuda_graph_bs"
    --page-size 64
    --enable-metrics
    --enable-cache-report
    --log-level info
    --watchdog-timeout 3600
    --disaggregation-mode decode
    --disaggregation-transfer-backend "$transfer_backend"
  )
  if [[ $transfer_backend == ucm ]]; then
    local decode_linker_config
    decode_linker_config=$("$python_bin" -c '
import json
import os
import sys

print(json.dumps({
    "linker_module_path": "ucm.integration.sglang.ucm_direct_linker",
    "linker": sys.argv[2],
    "linker_extra_config": {"UCM_CONFIG_FILE": os.path.abspath(sys.argv[1])},
}))
' "$ucm_config_file" "$d_ucm_linker")
    args+=(
      --disaggregation-decode-enable-radix-cache
      --enable-unified-cache-external-linker
      --unified-cache-external-linker-backend dynamic
      --unified-cache-external-linker-config "$decode_linker_config"
    )
  elif [[ -n $d_ib_device ]]; then
    args+=(--disaggregation-ib-device "$d_ib_device")
  fi
  # No --disaggregation-bootstrap-port here: the bootstrap server lives on the
  # prefill side, and D learns its address from the router.
  if (( d_dp > 1 )); then
    args+=(--enable-dp-attention --data-parallel-size "$d_dp" --enable-dp-lm-head)
  fi
  [[ -n ${CONTEXT_LENGTH:-} ]] && args+=(--context-length "$CONTEXT_LENGTH")
  [[ -n ${KV_CACHE_DTYPE:-} ]] && args+=(--kv-cache-dtype "$KV_CACHE_DTYPE")
  # shellcheck disable=SC2206
  local extra=(${D_EXTRA_ARGS:-})

  if [[ $transfer_backend == ucm ]]; then
    log "starting decode: GPU $d_base_gpu..$((d_base_gpu + d_tp - 1)), TP $d_tp, DP $d_dp, backend=ucm, linker=$d_ucm_linker"
  else
    log "starting decode: GPU $d_base_gpu..$((d_base_gpu + d_tp - 1)), TP $d_tp, DP $d_dp, backend=$transfer_backend, no UCM linker"
  fi
  (
    unset UCM_DSA_CACHE_LAYER_SPLIT
    if [[ $transfer_backend == ucm ]]; then
      export ENABLE_UCM_PATCH=1
    else
      # Non-UCM decode does not use UCM; keep the patch hooks out of this process.
      unset ENABLE_UCM_PATCH
    fi
    export SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD=${D_DENSE_ATTN_KV_LEN_THRESHOLD:-20}
    exec setsid "$python_bin" -m sglang.launch_server "${args[@]}" ${extra[@]+"${extra[@]}"} \
      >"$log_file" 2>&1 </dev/null
  ) &
  echo $! >"$state_dir/decode.pid"
}

start_router() {
  local log_file=$state_dir/router.log
  log "starting router on port $router_port"
  (
    exec setsid "$python_bin" -m sglang_router.launch_router \
      --pd-disaggregation \
      --prefill "http://$host:$p_port" "$bootstrap_port" \
      --decode "http://$host:$d_port" \
      --host 0.0.0.0 \
      --port "$router_port" \
      --health-check-timeout-secs 1000 \
      >"$log_file" 2>&1 </dev/null
  ) &
  echo $! >"$state_dir/router.pid"
}

do_start() {
  local role
  for role in prefill decode router; do
    pid_alive "$state_dir/$role.pid" && die "$role is already running; run '$0 stop' first"
  done

  preflight

  local run_dir
  run_dir=$log_dir/$(date +%Y%m%d_%H%M%S)
  mkdir -p "$run_dir"
  ln -sfn "$run_dir" "$state_dir"
  log "logs: $run_dir"

  common_env
  mkdir -p "$SGLANG_DG_CACHE_DIR" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"

  # P and D use disjoint GPUs, so they can load weights at the same time.
  start_prefill
  start_decode
  if ! wait_ready prefill "http://$host:$p_port/health" "$state_dir/prefill.log" ||
    ! wait_ready prefill-bootstrap "$prefill_bootstrap_url" "$state_dir/prefill.log" prefill ||
    ! wait_ready decode "http://$host:$d_port/health" "$state_dir/decode.log"; then
    stop_all
    exit 1
  fi

  start_router
  if ! wait_ready router "http://127.0.0.1:$router_port/readiness" "$state_dir/router.log"; then
    stop_all
    exit 1
  fi
  log "PD ready: http://$host:$router_port  (stop with: bash $0 stop)"
}

do_status() {
  local role port path
  for role in prefill decode router; do
    case $role in
      prefill) port=$p_port path=health ;;
      decode) port=$d_port path=health ;;
      router) port=$router_port path=readiness ;;
    esac
    if pid_alive "$state_dir/$role.pid"; then
      if http_ok "http://$host:$port/$path" || http_ok "http://127.0.0.1:$port/$path"; then
        if [[ $role == prefill ]] && ! http_ok "$prefill_bootstrap_url"; then
          printf '%-8s running, bootstrap not ready (port %s)\n' "$role" "$bootstrap_port"
        else
          printf '%-8s running, ready   (port %s)\n' "$role" "$port"
        fi
      else
        printf '%-8s running, not ready (port %s)\n' "$role" "$port"
      fi
    else
      printf '%-8s stopped\n' "$role"
    fi
  done
  [[ -L $state_dir ]] && printf 'logs: %s\n' "$(readlink "$state_dir")"
  return 0
}

# Request 1 writes the prefix to ASU, flushing P's HBM radix cache forces
# request 2 to restore the prefix through the UCM GET path.
do_smoke() {
  local router=http://127.0.0.1:$router_port items=${SMOKE_ITEMS:-2000} body
  http_ok "$router/readiness" || die "router is not ready on port $router_port"
  http_ok "$prefill_bootstrap_url" || die "prefill bootstrap is not ready; see $state_dir/prefill.log"
  body=$("$python_bin" -c '
import json, sys
n = int(sys.argv[1])
text = "下面是一份编号清单，请记住它。\n" + " ".join(f"条目{i}" for i in range(n)) + "\n请用一句话说明这份清单的规律。"
print(json.dumps({"text": text, "sampling_params": {"temperature": 0, "max_new_tokens": 32}}))
' "$items")

  local round reply
  for round in 1 2; do
    if (( round == 2 )); then
      log "flushing prefill radix cache"
      curl -sf -m 60 -X POST "http://$host:$p_port/flush_cache" >/dev/null || die "flush_cache failed"
      if [[ $transfer_backend == ucm ]]; then
        log "flushing decode radix cache"
        curl -sf -m 60 -X POST "http://$host:$d_port/flush_cache" >/dev/null || die "decode flush_cache failed"
      fi
      sleep "${SMOKE_FLUSH_WAIT:-5}"
    fi
    reply=$(curl -s -m 1800 "$router/generate" -H 'Content-Type: application/json' -d "$body")
    printf '%s' "$reply" | "$python_bin" -c '
import json, sys
round_no = sys.argv[1]
raw = sys.stdin.read()
try:
    r = json.loads(raw)
except ValueError:
    sys.exit(f"round {round_no}: non-JSON reply: {raw[:300]}")
m = r.get("meta_info", {}) if isinstance(r, dict) else {}
text = str(r.get("text", r))[:80] if isinstance(r, dict) else str(r)[:80]
print("round %s: prompt_tokens=%s cached_tokens=%s e2e=%s text=%r" % (
    round_no, m.get("prompt_tokens"), m.get("cached_tokens"), m.get("e2e_latency"), text))
' "$round"
  done
  log "round 2 should show cached_tokens close to prompt_tokens (restored from ASU)."
  log "The fake ASU keeps data across runs; clear its directory for a cold round 1."
  log "P-side evidence: grep -E '#cached-token|UCM|layer split' $state_dir/prefill.log | tail"
}

case $action in
  start) do_start ;;
  stop) stop_all ;;
  status) do_status ;;
  smoke) do_smoke ;;
  *) die "usage: $0 {start|stop|status|smoke}" ;;
esac
