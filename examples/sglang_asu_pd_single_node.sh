#!/usr/bin/env bash
# Single-node or dual-node 1P1D test for UCM shared-store PD with a fake ASU.
#
# Single-node (PD_ROLE=all, default):
#   prefill  GPU [0, 4)  sglang_asu_pd_prefill.sh, UCM linker, optional prefetch
#   decode   GPU [4, 8)  UCM PD decode (full-replica UCM linker) or Mooncake decode
#   router   sglang_router PD mode
#
# Dual-node 1P1D with sshfs-backed shared fake ASU (e.g. 132=P, 134=D+Router):
#   On 132: PD_ROLE=prefill bash examples/sglang_asu_pd_single_node.sh start
#   On 134: PD_ROLE=decode_router bash examples/sglang_asu_pd_single_node.sh start
#   On 134: PD_ROLE=decode_router bash examples/sglang_asu_pd_single_node.sh smoke
#
# Usage:
#   bash examples/sglang_asu_pd_single_node.sh start        # preflight, start enabled role(s)
#   bash examples/sglang_asu_pd_single_node.sh smoke        # request, flush cache, request again
#   bash examples/sglang_asu_pd_single_node.sh status
#   bash examples/sglang_asu_pd_single_node.sh stop
#   bash examples/sglang_asu_pd_single_node.sh mount-sshfs  # mount P's fake ASU dir on D via sshfs
#   bash examples/sglang_asu_pd_single_node.sh umount-sshfs # unmount sshfs mount dir
#
# Common overrides (environment):
#   PD_ROLE=all|prefill|decode|router|decode_router (default: all)
#   P_HOST=141.111.65.132 D_HOST=141.111.65.134 (single-node defaults both to SGLANG_HOST_IP)
#   MODEL_PATH=/home/models/GLM-5.2-W4AFP8 PYTHON_BIN=python LOG_DIR=/home/cwc/LOG/layer_split
#   UCM_CONFIG_FILE=examples/ucm_asu.yaml
#   DISAGGREGATION_TRANSFER_BACKEND=ucm (or mooncake)
#   P_UCM_LINKER=UcmLayerWiseLinker D_UCM_LINKER=UcmDirectLinker
#   P_TP, D_TP, P_BASE_GPU, D_BASE_GPU, D_DP=1 (D_DP>1 enables DP attention)
#   P_PORT=31002 D_PORT=31001 ROUTER_PORT=31345 BOOTSTRAP_PORT=31145
#   P_IB_DEVICE / D_IB_DEVICE (only used when DISAGGREGATION_TRANSFER_BACKEND!=ucm)
#   P_UCM_LOAD_MODE=layer_wise D_UCM_LOAD_MODE=prefetch (each: layer_wise or prefetch)
#   UCM_DSA_CACHE_LAYER_SPLIT=0 (required for the ucm transfer backend)
#   SSHFS_ENABLE (default: 0 for all/prefill/router, 1 for dual-node decode/decode_router)
#   SSHFS_REMOTE=root@141.111.65.132:/home/cwc/data SSHFS_MOUNT_DIR=/home/cwc/data
#   SSHFS_PORT (optional custom ssh port), SSHFS_OPTS, SSHFS_EXTRA_OPTS
#   KV_CACHE_DTYPE, CONTEXT_LENGTH, MODEL_LOADER_EXTRA_CONFIG (applied to both workers)
#   P_EXTRA_ARGS, D_EXTRA_ARGS
set -euo pipefail

# Avoid routing cluster IPs through an HTTP proxy.
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY

script_dir=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
action=${1:-start}

log() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

pd_role=${PD_ROLE:-all}
case $pd_role in
  all|prefill|decode|router|decode_router) ;;
  *) die "invalid PD_ROLE=$pd_role (expected: all|prefill|decode|router|decode_router)" ;;
esac

has_prefill=0
has_decode=0
has_router=0
case $pd_role in
  all) has_prefill=1; has_decode=1; has_router=1 ;;
  prefill) has_prefill=1 ;;
  decode) has_decode=1 ;;
  router) has_router=1 ;;
  decode_router) has_decode=1; has_router=1 ;;
esac

if [[ $pd_role == all ]]; then
  p_host=${P_HOST:-${SGLANG_HOST_IP:-141.111.65.134}}
  d_host=${D_HOST:-${SGLANG_HOST_IP:-141.111.65.134}}
  p_tp=${P_TP:-4}
  d_tp=${D_TP:-4}
  p_base_gpu=${P_BASE_GPU:-0}
  d_base_gpu=${D_BASE_GPU:-$p_tp}
  sshfs_enable=${SSHFS_ENABLE:-0}
else
  p_host=${P_HOST:-141.111.65.132}
  d_host=${D_HOST:-141.111.65.134}
  p_tp=${P_TP:-8}
  d_tp=${D_TP:-8}
  p_base_gpu=${P_BASE_GPU:-0}
  d_base_gpu=${D_BASE_GPU:-0}
  if (( has_decode )); then
    sshfs_enable=${SSHFS_ENABLE:-1}
  else
    sshfs_enable=${SSHFS_ENABLE:-0}
  fi
fi

# Strip trailing slash so P and D hash the exact same model_path for UCM keys.
model_path=${MODEL_PATH:-/home/models/GLM-5.2-W4AFP8}
model_path=${model_path%/}
python_bin=${PYTHON_BIN:-python}
log_dir=${LOG_DIR:-/home/cwc/LOG/layer_split}
state_dir=${STATE_DIR:-$log_dir/current}
ucm_config_file=${UCM_CONFIG_FILE:-"$script_dir/ucm_asu.yaml"}
transfer_backend=${DISAGGREGATION_TRANSFER_BACKEND:-ucm}
p_ucm_linker=${P_UCM_LINKER:-UcmLayerWiseLinker}
d_ucm_linker=${D_UCM_LINKER:-UcmDirectLinker}

d_dp=${D_DP:-1}
gpu_count=${GPU_COUNT:-8}

p_port=${P_PORT:-31002}
d_port=${D_PORT:-31001}
router_port=${ROUTER_PORT:-31345}
bootstrap_port=${BOOTSTRAP_PORT:-31145}
p_dist_port=${P_DIST_PORT:-31500}
d_dist_port=${D_DIST_PORT:-31501}
prefill_bootstrap_url="http://$p_host:$bootstrap_port/route?prefill_dp_rank=-1&prefill_cp_rank=-1&target_tp_rank=-1&target_pp_rank=-1"

# Optional IB devices; unused by UCM PD and auto-detected by Mooncake when unset.
p_ib_device=${P_IB_DEVICE:-}
d_ib_device=${D_IB_DEVICE:-}

# sshfs settings for dual-node fake ASU sharing (134 mounts 132's local dir).
sshfs_user=${SSHFS_USER:-root}
sshfs_mount_dir=${SSHFS_MOUNT_DIR:-/home/cwc/data}
sshfs_remote=${SSHFS_REMOTE:-"${sshfs_user}@${p_host}:${sshfs_mount_dir}"}
sshfs_port=${SSHFS_PORT:-}
sshfs_opts=${SSHFS_OPTS:-cache=no,direct_io,reconnect,ServerAliveInterval=15,ServerAliveCountMax=3,StrictHostKeyChecking=accept-new}
sshfs_extra_opts=${SSHFS_EXTRA_OPTS:-}

layer_split=${UCM_DSA_CACHE_LAYER_SPLIT:-0}
ready_timeout=${READY_TIMEOUT:-1800}
mem_fraction=${MEM_FRACTION_STATIC:-0.85}
d_max_running=${D_MAX_RUNNING_REQUESTS:-32}
d_cuda_graph_bs=${D_CUDA_GRAPH_MAX_BS:-32}

pid_alive() { [[ -f $1 ]] && kill -0 "$(cat "$1")" 2>/dev/null; }

http_ok() { curl --noproxy '*' -sf -m 3 -o /dev/null "$1"; }

is_mounted() {
  if command -v mountpoint >/dev/null 2>&1; then
    mountpoint -q "$1"
  else
    awk -v m="$1" '$2 == m {found=1} END {exit !found}' /proc/mounts
  fi
}

mount_sshfs() {
  mkdir -p "$sshfs_mount_dir"
  if is_mounted "$sshfs_mount_dir"; then
    log "sshfs already mounted: $sshfs_mount_dir"
    return 0
  fi
  command -v sshfs >/dev/null 2>&1 \
    || die "sshfs not found; install sshfs or mount $sshfs_remote on host into $sshfs_mount_dir"
  if [[ ! -e /dev/fuse ]]; then
    die "/dev/fuse is not available inside this container; either mount $sshfs_remote on host with '-o cache=no,direct_io,allow_other' (with :rslave bind mount) or start the container with '--device /dev/fuse --cap-add SYS_ADMIN'"
  fi
  local opts=$sshfs_opts
  [[ -n $sshfs_extra_opts ]] && opts="$opts,$sshfs_extra_opts"
  local args=()
  [[ -n $sshfs_port ]] && args+=(-p "$sshfs_port")
  log "mounting sshfs: $sshfs_remote -> $sshfs_mount_dir (opts: $opts)"
  sshfs ${args[@]+"${args[@]}"} "$sshfs_remote" "$sshfs_mount_dir" -o "$opts" \
    || die "sshfs mount failed; verify passwordless SSH to $sshfs_user@$p_host and container FUSE capability"
  is_mounted "$sshfs_mount_dir" || die "sshfs mount check failed for $sshfs_mount_dir"
  log "sshfs ready: $sshfs_mount_dir"
}

umount_sshfs() {
  if ! is_mounted "$sshfs_mount_dir"; then
    log "sshfs is not mounted: $sshfs_mount_dir"
    return 0
  fi
  log "unmounting sshfs: $sshfs_mount_dir"
  if command -v fusermount3 >/dev/null 2>&1; then
    fusermount3 -u "$sshfs_mount_dir"
  elif command -v fusermount >/dev/null 2>&1; then
    fusermount -u "$sshfs_mount_dir"
  else
    umount "$sshfs_mount_dir"
  fi
}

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

stop_enabled() {
  (( has_router )) && stop_role router
  (( has_decode )) && stop_role decode
  (( has_prefill )) && stop_role prefill
  return 0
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

wait_remote_ready() {
  local role=$1 url=$2 waited=0
  until http_ok "$url"; do
    if (( waited == 0 )); then
      log "waiting for remote $role: $url"
    fi
    if (( waited >= ready_timeout )); then
      printf 'remote %s not ready after %ss: %s\n' "$role" "$ready_timeout" "$url" >&2
      return 1
    fi
    sleep 5
    waited=$((waited + 5))
  done
  log "remote $role ready: $url"
}

port_in_use() {
  ss -ltn 2>/dev/null | awk '{print $4}' | grep -Eq "[:.]$1\$"
}

preflight() {
  command -v curl >/dev/null || die "curl not found"
  command -v setsid >/dev/null || die "setsid not found"

  if (( has_prefill || has_decode )); then
    [[ -r $ucm_config_file ]] || die "cannot read UCM config: $ucm_config_file"
    [[ -d $model_path ]] || die "model path not found: $model_path"
  fi

  if (( has_prefill && has_decode )); then
    (( p_base_gpu + p_tp <= d_base_gpu || d_base_gpu + d_tp <= p_base_gpu )) \
      || die "prefill GPUs [$p_base_gpu,+$p_tp) overlap decode GPUs [$d_base_gpu,+$d_tp)"
  fi
  if (( has_prefill )); then
    (( p_base_gpu + p_tp <= gpu_count )) \
      || die "prefill GPU range [$p_base_gpu,+$p_tp) exceeds GPU_COUNT=$gpu_count"
  fi
  if (( has_decode )); then
    (( d_base_gpu + d_tp <= gpu_count )) \
      || die "decode GPU range [$d_base_gpu,+$d_tp) exceeds GPU_COUNT=$gpu_count"
    (( d_dp >= 1 && d_tp % d_dp == 0 )) || die "D_TP=$d_tp must be divisible by D_DP=$d_dp"
  fi

  local ports=()
  (( has_prefill )) && ports+=("$p_port" "$bootstrap_port" "$p_dist_port")
  (( has_decode )) && ports+=("$d_port" "$d_dist_port")
  (( has_router )) && ports+=("$router_port")
  local port
  for port in "${ports[@]}"; do
    if port_in_use "$port"; then
      die "port $port is already listening; stop the owner or override the *_PORT variables"
    fi
  done

  if (( has_prefill || has_decode )) && [[ ${SKIP_GPU_CHECK:-0} != 1 ]] && command -v nvidia-smi >/dev/null; then
    local busy
    busy=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits |
      awk -F', ' -v hp="$has_prefill" -v lo1="$p_base_gpu" -v n1="$p_tp" \
        -v hd="$has_decode" -v lo2="$d_base_gpu" -v n2="$d_tp" \
        '((hp==1 && $1>=lo1 && $1<lo1+n1) || (hd==1 && $1>=lo2 && $1<lo2+n2)) && $2>2048 {printf "GPU%s=%sMiB ", $1, $2}')
    [[ -z $busy ]] || die "GPUs already in use: ${busy}(set SKIP_GPU_CHECK=1 to ignore)"
  fi

  if (( has_prefill || has_decode )); then
    "$python_bin" -c 'import sglang, ucm' 2>/dev/null \
      || die "$python_bin cannot import sglang and ucm"
  fi
  if (( has_router )); then
    "$python_bin" -c 'import sglang_router' 2>/dev/null \
      || die "$python_bin cannot import sglang_router"
  fi

  if (( has_decode )) && [[ $sshfs_enable == 1 ]]; then
    mount_sshfs
  fi

  if (( has_prefill || has_decode )); then
    # The fake ASU writes/reads under these directories; create them if possible.
    local dir
    for dir in $(awk -F'"' '/storage_backends:|asu_fake_backend_path:/ {print $2}' "$ucm_config_file"); do
      mkdir -p "$dir" 2>/dev/null || true
      [[ -w $dir ]] || die "fake ASU directory is not writable: $dir"
    done
  fi
}

common_env() {
  unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
  export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((gpu_count - 1)))}
  export CUDA_DEVICE_ORDER=PCI_BUS_ID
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
  log "starting prefill on $p_host: GPU $p_base_gpu..$((p_base_gpu + p_tp - 1)), TP/CP $p_tp, backend=$transfer_backend, linker=$p_ucm_linker, mode=${P_UCM_LOAD_MODE:-layer_wise}, layer split=$layer_split"
  (
    export SGLANG_HOST_IP=$p_host
    export PORT=$p_port TP_SIZE=$p_tp ATTN_CP_SIZE=$p_tp BASE_GPU_ID=$p_base_gpu
    export MEM_FRACTION_STATIC=$mem_fraction
    # SGLang also uses the dist-init host to register prefill ranks.
    export DIST_INIT_ADDR="$p_host:$p_dist_port" BOOTSTRAP_PORT=$bootstrap_port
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
    --host "$d_host"
    --port "$d_port"
    --trust-remote-code
    --tool-call-parser glm47
    --reasoning-parser glm45
    --tensor-parallel-size "$d_tp"
    --base-gpu-id "$d_base_gpu"
    --dist-init-addr "$d_host:$d_dist_port"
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

mode = os.environ.get("D_UCM_LOAD_MODE") or "prefetch"
print(json.dumps({
    "load_mode": mode,
    "decode_prefetch": mode == "prefetch",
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
    args+=(
      --enable-dp-attention
      --data-parallel-size "$d_dp"
      --enable-dp-lm-head
      --load-balance-method round_robin
    )
  fi
  [[ -n ${CONTEXT_LENGTH:-} ]] && args+=(--context-length "$CONTEXT_LENGTH")
  [[ -n ${KV_CACHE_DTYPE:-} ]] && args+=(--kv-cache-dtype "$KV_CACHE_DTYPE")
  [[ -n ${MODEL_LOADER_EXTRA_CONFIG:-} ]] && args+=(--model-loader-extra-config "$MODEL_LOADER_EXTRA_CONFIG")
  # shellcheck disable=SC2206
  local extra=(${D_EXTRA_ARGS:-})

  if [[ $transfer_backend == ucm ]]; then
    log "starting decode on $d_host: GPU $d_base_gpu..$((d_base_gpu + d_tp - 1)), TP $d_tp, DP $d_dp, backend=ucm, linker=$d_ucm_linker, mode=${D_UCM_LOAD_MODE:-prefetch}"
  else
    log "starting decode on $d_host: GPU $d_base_gpu..$((d_base_gpu + d_tp - 1)), TP $d_tp, DP $d_dp, backend=$transfer_backend, no UCM linker"
  fi
  (
    export SGLANG_HOST_IP=$d_host
    unset UCM_DSA_CACHE_LAYER_SPLIT
    if [[ $transfer_backend == ucm ]]; then
      export ENABLE_UCM_PATCH=1 ENABLE_UCM_PD_PATCH=1 UCM_PD_SMOKE_LOG=1
    else
      # Non-UCM decode does not use UCM; keep the patch hooks out of this process.
      unset ENABLE_UCM_PATCH ENABLE_UCM_PD_PATCH
    fi
    export SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD=${D_DENSE_ATTN_KV_LEN_THRESHOLD:-20}
    exec setsid "$python_bin" -m sglang.launch_server "${args[@]}" ${extra[@]+"${extra[@]}"} \
      >"$log_file" 2>&1 </dev/null
  ) &
  echo $! >"$state_dir/decode.pid"
}

start_router() {
  local log_file=$state_dir/router.log
  log "starting router on $d_host:$router_port (P=$p_host:$p_port bootstrap=$bootstrap_port, D=$d_host:$d_port)"
  (
    exec setsid "$python_bin" -m sglang_router.launch_router \
      --pd-disaggregation \
      --prefill "http://$p_host:$p_port" "$bootstrap_port" \
      --decode "http://$d_host:$d_port" \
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
    if { [[ $role == prefill ]] && (( has_prefill )); } ||
      { [[ $role == decode ]] && (( has_decode )); } ||
      { [[ $role == router ]] && (( has_router )); }; then
      pid_alive "$state_dir/$role.pid" && die "$role is already running; run 'PD_ROLE=$pd_role bash $0 stop' first"
    fi
  done

  preflight

  local run_dir
  if [[ $pd_role == router ]] && [[ -L $state_dir ]] && [[ -d $state_dir ]]; then
    run_dir=$(readlink -f "$state_dir")
  else
    run_dir=$log_dir/$(date +%Y%m%d_%H%M%S)
    mkdir -p "$run_dir"
    ln -sfn "$run_dir" "$state_dir"
  fi
  log "logs (PD_ROLE=$pd_role): $run_dir"

  common_env
  mkdir -p "$SGLANG_DG_CACHE_DIR" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"

  (( has_prefill )) && start_prefill
  (( has_decode )) && start_decode

  if (( has_prefill )); then
    if ! wait_ready prefill "http://$p_host:$p_port/health" "$state_dir/prefill.log" ||
      ! wait_ready prefill-bootstrap "$prefill_bootstrap_url" "$state_dir/prefill.log" prefill; then
      stop_enabled
      exit 1
    fi
  fi
  if (( has_decode )); then
    if ! wait_ready decode "http://$d_host:$d_port/health" "$state_dir/decode.log"; then
      stop_enabled
      exit 1
    fi
  fi

  if (( has_router )); then
    if ! (( has_prefill )); then
      if ! wait_remote_ready prefill "http://$p_host:$p_port/health" ||
        ! wait_remote_ready prefill-bootstrap "$prefill_bootstrap_url"; then
        stop_enabled
        exit 1
      fi
    fi
    if ! (( has_decode )); then
      if ! wait_remote_ready decode "http://$d_host:$d_port/health"; then
        stop_enabled
        exit 1
      fi
    fi
    start_router
    if ! wait_ready router "http://127.0.0.1:$router_port/readiness" "$state_dir/router.log"; then
      stop_enabled
      exit 1
    fi
    log "PD ready: http://$d_host:$router_port  (stop with: PD_ROLE=$pd_role bash $0 stop)"
  else
    log "PD_ROLE=$pd_role ready  (stop with: PD_ROLE=$pd_role bash $0 stop)"
  fi
}

do_status() {
  local role role_host port path is_local
  for role in prefill decode router; do
    case $role in
      prefill) role_host=$p_host port=$p_port path=health is_local=$has_prefill ;;
      decode) role_host=$d_host port=$d_port path=health is_local=$has_decode ;;
      router) role_host=$d_host port=$router_port path=readiness is_local=$has_router ;;
    esac
    if (( is_local )); then
      if pid_alive "$state_dir/$role.pid"; then
        if http_ok "http://$role_host:$port/$path" || http_ok "http://127.0.0.1:$port/$path"; then
          if [[ $role == prefill ]] && ! http_ok "$prefill_bootstrap_url"; then
            printf '%-8s running, bootstrap not ready (%s:%s)\n' "$role" "$role_host" "$bootstrap_port"
          else
            printf '%-8s running, ready   (%s:%s)\n' "$role" "$role_host" "$port"
          fi
        else
          printf '%-8s running, not ready (%s:%s)\n' "$role" "$role_host" "$port"
        fi
      else
        printf '%-8s stopped\n' "$role"
      fi
    else
      if http_ok "http://$role_host:$port/$path"; then
        printf '%-8s remote,  ready   (%s:%s)\n' "$role" "$role_host" "$port"
      else
        printf '%-8s remote,  offline (%s:%s)\n' "$role" "$role_host" "$port"
      fi
    fi
  done
  if [[ $sshfs_enable == 1 ]] || is_mounted "$sshfs_mount_dir"; then
    if is_mounted "$sshfs_mount_dir"; then
      printf '%-8s mounted          (%s -> %s)\n' "sshfs" "$sshfs_remote" "$sshfs_mount_dir"
    else
      printf '%-8s not mounted      (%s)\n' "sshfs" "$sshfs_mount_dir"
    fi
  fi
  [[ -L $state_dir ]] && printf 'logs: %s\n' "$(readlink "$state_dir")"
  return 0
}

# Request 1 writes the prefix to ASU, flushing HBM radix cache forces
# request 2 to restore the prefix through the UCM GET path.
do_smoke() {
  local router=http://127.0.0.1:$router_port items=${SMOKE_ITEMS:-2000} body
  http_ok "$router/readiness" || die "router is not ready on port $router_port"
  http_ok "$prefill_bootstrap_url" || die "prefill bootstrap is not ready at $prefill_bootstrap_url"
  body=$("$python_bin" -c '
import json, sys
n = int(sys.argv[1])
text = "下面是一份编号清单，请记住它。\n" + " ".join(f"条目{i}" for i in range(n)) + "\n请用一句话说明这份清单的规律。"
print(json.dumps({"text": text, "sampling_params": {"temperature": 0, "max_new_tokens": 32}}))
' "$items")

  local round reply file
  local -a logs=()
  local -A offsets=()
  if [[ $transfer_backend == ucm ]]; then
    if (( has_prefill )); then logs+=("$state_dir/prefill.log"); fi
    if (( has_decode )); then logs+=("$state_dir/decode.log"); fi
  fi
  for round in 1 2; do
    if (( round == 2 )); then
      log "flushing prefill radix cache on $p_host:$p_port"
      curl --noproxy '*' -sf -m 60 -X POST "http://$p_host:$p_port/flush_cache" >/dev/null || die "prefill flush_cache failed"
      if [[ $transfer_backend == ucm ]]; then
        log "flushing decode radix cache on $d_host:$d_port"
        curl --noproxy '*' -sf -m 60 -X POST "http://$d_host:$d_port/flush_cache" >/dev/null || die "decode flush_cache failed"
      fi
      sleep "${SMOKE_FLUSH_WAIT:-5}"
    fi
    for file in "${logs[@]}"; do
      offsets[$file]=$(stat -c %s "$file" 2>/dev/null || echo 0)
    done
    reply=$(curl --noproxy '*' -s -m 1800 "$router/generate" -H 'Content-Type: application/json' -d "$body")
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
    for file in "${logs[@]}"; do
      [[ -r $file ]] || continue
      tail -c "+$((offsets[$file] + 1))" "$file" |
        grep -oE '\[UCM-(PC|PD)\] .*' || true
    done
  done
  log "round 2 should show cached_tokens close to prompt_tokens (restored from ASU)."
  log "The fake ASU keeps data across runs; clear its directory on $p_host for a cold round 1."
  if [[ $pd_role == decode_router && $transfer_backend == ucm ]]; then
    log "On Prefill: grep -E '\[UCM-(PC|PD)\]' $state_dir/prefill.log | tail"
  fi
}

case $action in
  start) do_start ;;
  stop) stop_enabled ;;
  status) do_status ;;
  smoke) do_smoke ;;
  mount-sshfs) mount_sshfs ;;
  umount-sshfs) umount_sshfs ;;
  *) die "usage: $0 {start|stop|status|smoke|mount-sshfs|umount-sshfs}" ;;
esac
