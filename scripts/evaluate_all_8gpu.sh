#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "Usage: $0 CHECKPOINT OUTPUT_ROOT [BASE_PORT]" >&2
  exit 2
fi

CHECKPOINT="$(realpath "$1")"
OUTPUT_ROOT="$(realpath -m "$2")"
BASE_PORT="${3:-12000}"
TRAIN_PYTHON="${SLIM_TRAIN_PYTHON:-python}"
LIBERO_PYTHON="${SLIM_LIBERO_PYTHON:-python}"
PLUS_PYTHON="${SLIM_PLUS_PYTHON:-python}"
CHECK_INTERVAL="${CHECK_INTERVAL:-60}"
GPU_STABLE_CHECKS="${GPU_STABLE_CHECKS:-2}"
SERVER_START_TIMEOUT="${SERVER_START_TIMEOUT:-900}"
EVAL_PHASE="${EVAL_PHASE:-all}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SLIM_LIBERO_HOME="${SLIM_LIBERO_HOME:-}"
SLIM_PLUS_HOME="${SLIM_PLUS_HOME:-}"
STANDARD_CONFIG_DIR="$OUTPUT_ROOT/.libero_standard"
PLUS_CONFIG_DIR="$OUTPUT_ROOT/.libero_plus"

cd "$REPO_ROOT"

prepare_libero_config() {
  local config_dir="$1"
  local checkout="$2"
  local benchmark_root="$checkout/libero/libero"
  mkdir -p "$config_dir"
  cat >"$config_dir/config.yaml" <<EOF
assets: "$benchmark_root/assets"
bddl_files: "$benchmark_root/bddl_files"
benchmark_root: "$benchmark_root"
datasets: "$checkout/libero/datasets"
init_states: "$benchmark_root/init_files"
EOF
}

if [[ -z "$SLIM_LIBERO_HOME" || -z "$SLIM_PLUS_HOME" ]]; then
  echo "SLIM_LIBERO_HOME and SLIM_PLUS_HOME must both be set." >&2
  exit 2
fi
prepare_libero_config "$STANDARD_CONFIG_DIR" "$SLIM_LIBERO_HOME"
prepare_libero_config "$PLUS_CONFIG_DIR" "$SLIM_PLUS_HOME"

export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export LD_PRELOAD="${LD_PRELOAD:-/usr/lib/x86_64-linux-gnu/libstdc++.so.6}"

eval_visible_devices() {
  local gpu="$1"
  if [[ "$gpu" -eq 0 ]]; then
    printf "0"
  else
    printf "%s,0" "$gpu"
  fi
}

wait_for_checkpoint() {
  local previous_size=-1
  while true; do
    if [[ -f "$CHECKPOINT" ]]; then
      local size
      size="$(stat -c %s "$CHECKPOINT")"
      if [[ "$size" -gt 0 && "$size" -eq "$previous_size" ]]; then
        return
      fi
      previous_size="$size"
    fi
    sleep "$CHECK_INTERVAL"
  done
}

wait_for_gpus() {
  local stable=0
  while [[ "$stable" -lt "$GPU_STABLE_CHECKS" ]]; do
    local processes
    processes="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | sed '/^$/d')"
    if [[ -z "$processes" ]]; then
      stable=$((stable + 1))
    else
      stable=0
    fi
    [[ "$stable" -ge "$GPU_STABLE_CHECKS" ]] || sleep "$CHECK_INTERVAL"
  done
}

wait_for_port() {
  local port="$1"
  "$LIBERO_PYTHON" - "$port" "$SERVER_START_TIMEOUT" <<'PY'
import socket
import sys
import time

port = int(sys.argv[1])
timeout = int(sys.argv[2])
for _ in range(timeout):
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", port)) == 0:
            raise SystemExit(0)
    time.sleep(1)
raise SystemExit(f"Timed out waiting for port {port}")
PY
}

assert_ports_free() {
  local port
  for port in $(seq "$BASE_PORT" "$((BASE_PORT + 7))"); do
    if timeout 2 bash -c "exec 3<>/dev/tcp/127.0.0.1/$port" \
      >/dev/null 2>&1; then
      echo "Port is already in use: $port" >&2
      return 1
    fi
  done
}

SERVER_PIDS=()
cleanup() {
  if [[ "${#SERVER_PIDS[@]}" -gt 0 ]]; then
    kill "${SERVER_PIDS[@]}" 2>/dev/null || true
    wait "${SERVER_PIDS[@]}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

start_servers() {
  local log_dir="$1"
  mkdir -p "$log_dir"
  assert_ports_free
  SERVER_PIDS=()
  for gpu in $(seq 0 7); do
    local port=$((BASE_PORT + gpu))
    CUDA_VISIBLE_DEVICES="$gpu" "$TRAIN_PYTHON" -m slim.serving.server \
      --checkpoint "$CHECKPOINT" --port "$port" --bf16 --idle-timeout -1 \
      >"$log_dir/server_gpu${gpu}.log" 2>&1 &
    SERVER_PIDS+=("$!")
  done
  for gpu in $(seq 0 7); do
    wait_for_port $((BASE_PORT + gpu))
  done
}

stop_servers() {
  cleanup
  SERVER_PIDS=()
}

run_standard() {
  local root="$OUTPUT_ROOT/libero"
  mkdir -p "$root/logs"
  start_servers "$root/logs"
  local suites=(libero_10 libero_spatial libero_object libero_goal)
  for suite in "${suites[@]}"; do
    local pids=()
    for gpu in $(seq 0 7); do
      local start=$((gpu * 50 / 8))
      local end=$(((gpu + 1) * 50 / 8 - 1))
      local visible_devices
      visible_devices="$(eval_visible_devices "$gpu")"
      CUDA_VISIBLE_DEVICES="$visible_devices" MUJOCO_EGL_DEVICE_ID=0 \
        LIBERO_CONFIG_PATH="$STANDARD_CONFIG_DIR" \
        TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
        PYTHONPATH="${REPO_ROOT}${SLIM_LIBERO_HOME:+:${SLIM_LIBERO_HOME}}" \
        "$LIBERO_PYTHON" -m slim.evaluation.libero.evaluate \
        --checkpoint "$CHECKPOINT" \
        --host 127.0.0.1 --port $((BASE_PORT + gpu)) \
        --task_suite_name "$suite" --num_trials_per_task 50 \
        --episode_start_idx "$start" --episode_end_idx "$end" \
        --action_chunk_size 8 --save_video 0 \
        --video_out_path "$root/$suite" \
        >"$root/logs/${suite}_gpu${gpu}.log" 2>&1 &
      pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
  done
  stop_servers
  PYTHONPATH="$REPO_ROOT" "$LIBERO_PYTHON" -m slim.evaluation.summarize \
    "$root" --output "$root/summary.txt"
}

run_plus() {
  local root="$OUTPUT_ROOT/libero_plus"
  mkdir -p "$root/logs"
  start_servers "$root/logs"
  local suites=(libero_10 libero_spatial libero_object libero_goal)
  local counts=(2519 2402 2518 2591)
  for index in "${!suites[@]}"; do
    local suite="${suites[$index]}"
    local count="${counts[$index]}"
    local pids=()
    for gpu in $(seq 0 7); do
      local start=$((gpu * count / 8))
      local end=$(((gpu + 1) * count / 8 - 1))
      local visible_devices
      visible_devices="$(eval_visible_devices "$gpu")"
      CUDA_VISIBLE_DEVICES="$visible_devices" MUJOCO_EGL_DEVICE_ID=0 \
        LIBERO_CONFIG_PATH="$PLUS_CONFIG_DIR" \
        TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
        PYTHONPATH="${REPO_ROOT}${SLIM_PLUS_HOME:+:${SLIM_PLUS_HOME}}" \
        "$PLUS_PYTHON" -m slim.evaluation.libero_plus.evaluate \
        --checkpoint "$CHECKPOINT" \
        --host 127.0.0.1 --port $((BASE_PORT + gpu)) \
        --task_suite_name "$suite" \
        --task_start_idx "$start" --task_end_idx "$end" \
        --num_trials_per_task 1 --action_chunk_size 8 \
        --resume 1 --save_video 0 \
        --video_out_path "$root/$suite" \
        >"$root/logs/${suite}_gpu${gpu}.log" 2>&1 &
      pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
  done
  stop_servers
  PYTHONPATH="$REPO_ROOT" "$PLUS_PYTHON" -m slim.evaluation.summarize \
    "$root" --output "$root/summary.txt"
}

wait_for_checkpoint
case "$EVAL_PHASE" in
  all)
    wait_for_gpus
    run_standard
    wait_for_gpus
    run_plus
    ;;
  standard)
    wait_for_gpus
    run_standard
    ;;
  plus)
    wait_for_gpus
    run_plus
    ;;
  *)
    echo "Unknown EVAL_PHASE=$EVAL_PHASE; expected all, standard, or plus." >&2
    exit 2
    ;;
esac
