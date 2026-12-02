#!/usr/bin/env bash
# 连接已常驻的 main WAM 服务，只启动一次 Isaac stop-and-plan episode。
set -euo pipefail

DREAMZERO_ROOT="${DREAMZERO_ROOT:-/data/yihao/codes/dreamzero-main-isaac}"
MOBILEMANIBENCH_ROOT="${MOBILEMANIBENCH_ROOT:-/data/yihao/codes/MobileManiBench}"
DATASET_ROOT="${DATASET_ROOT:-${MOBILEMANIBENCH_ROOT}/datasets/MobileManipVLA_dreamzero_g1_5tasks/g1}"
PLAN_STATS_PATH="${PLAN_STATS_PATH:-${DATASET_ROOT}/meta/plan_stats.json}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${MOBILEMANIBENCH_ROOT}/outputs/wam_g1_main_closed_loop}"
WAM_PYTHON="${WAM_PYTHON:-/data/yihao/envs/dreamzero/bin/python}"
WAM_PORT="${WAM_PORT:-8000}"
WAM_HOST="${WAM_HOST:-127.0.0.1}"
WAM_BACKEND="${WAM_BACKEND:-websocket}"
ISAAC_GPU="${ISAAC_GPU:-1}"
ISAAC_MIN_FREE_MIB="${ISAAC_MIN_FREE_MIB:-8000}"
EPISODE_INDEX="${EPISODE_INDEX:-71243}"
MAX_PLANS="${MAX_PLANS:-150}"
EXECUTE_TICKS="${EXECUTE_TICKS:-4}"
SAFETY_MODE="${SAFETY_MODE:-unrestricted}"
CONTROLLER_MODE="${CONTROLLER_MODE:-smooth}"
INITIAL_FRAME_INDEX="${INITIAL_FRAME_INDEX:-0}"
INITIAL_STATE_SOURCE="${INITIAL_STATE_SOURCE:-dataset_frame}"
INITIAL_STATE_VALIDATION="${INITIAL_STATE_VALIDATION:-strict}"
CONFIG="${CONFIG:-auto}"
RECORD_VIDEO="${RECORD_VIDEO:-1}"
CONTAINER_NAME="${CONTAINER_NAME:-lyh-wam}"
AUTO_START_CONTAINER="${AUTO_START_CONTAINER:-1}"
CONTAINER_STARTUP_WAIT_S="${CONTAINER_STARTUP_WAIT_S:-15}"
MAX_BASE_LINEAR_MPS="${MAX_BASE_LINEAR_MPS:-0.22}"
MAX_BASE_YAW_RPS="${MAX_BASE_YAW_RPS:-0.22}"
MAX_EEF_LINEAR_MPS="${MAX_EEF_LINEAR_MPS:-0.35}"
MAX_EEF_ANGULAR_RPS="${MAX_EEF_ANGULAR_RPS:-0.65}"
MAX_BASE_LINEAR_ACCEL_MPS2="${MAX_BASE_LINEAR_ACCEL_MPS2:-0.80}"
MAX_BASE_YAW_ACCEL_RPS2="${MAX_BASE_YAW_ACCEL_RPS2:-1.20}"
MAX_EEF_LINEAR_ACCEL_MPS2="${MAX_EEF_LINEAR_ACCEL_MPS2:-3.20}"
MAX_EEF_ANGULAR_ACCEL_RPS2="${MAX_EEF_ANGULAR_ACCEL_RPS2:-10.0}"
BASE_FORWARD_ACTUATOR_LEAD="${BASE_FORWARD_ACTUATOR_LEAD:-4.8}"
BASE_YAW_ACTUATOR_LEAD="${BASE_YAW_ACTUATOR_LEAD:-6.8}"
EEF_POSITION_ACTUATOR_LEAD="${EEF_POSITION_ACTUATOR_LEAD:-3.2}"
EEF_ROTATION_ACTUATOR_LEAD="${EEF_ROTATION_ACTUATOR_LEAD:-3.2}"

if [[ ! "${ISAAC_GPU}" =~ ^[0-9]+$ ]]; then
  echo "ISAAC_GPU 必须是非负整数。" >&2
  exit 2
fi
if ! docker inspect --format '{{.State.Running}}' "${CONTAINER_NAME}" \
  2>/dev/null | grep -qx true; then
  if [[ "${AUTO_START_CONTAINER}" != "1" ]]; then
    echo "Isaac 容器 ${CONTAINER_NAME} 未运行；请先执行 docker start ${CONTAINER_NAME}。" >&2
    exit 2
  fi
  echo "[Isaac main] 容器 ${CONTAINER_NAME} 未运行，正在自动启动。"
  if ! docker start "${CONTAINER_NAME}" >/dev/null; then
    echo "Isaac 容器 ${CONTAINER_NAME} 启动失败。" >&2
    exit 2
  fi
  sleep "${CONTAINER_STARTUP_WAIT_S}"
  if ! docker inspect --format '{{.State.Running}}' "${CONTAINER_NAME}" \
    2>/dev/null | grep -qx true; then
    echo "Isaac 容器 ${CONTAINER_NAME} 启动后未保持运行。" >&2
    exit 2
  fi
fi
if [[ ! -f "${PLAN_STATS_PATH}" ]]; then
  echo "缺少与 main checkpoint 匹配的计划统计：${PLAN_STATS_PATH}" >&2
  exit 2
fi
if [[ "${WAM_BACKEND}" == "websocket" ]]; then
  if ! timeout 10s "${WAM_PYTHON}" -c \
    "from websockets.sync.client import connect; s=connect('ws://${WAM_HOST}:${WAM_PORT}', compression=None, max_size=None, open_timeout=3); s.recv(timeout=3); s.close()" \
    >/dev/null 2>&1; then
    echo "${WAM_HOST}:${WAM_PORT} 没有可用的 main WAM 服务；请先运行 server 启动脚本。" >&2
    exit 2
  fi
elif [[ "${WAM_BACKEND}" != "gt" && "${WAM_BACKEND}" != "mock" ]]; then
  echo "WAM_BACKEND 必须为 websocket、gt 或 mock。" >&2
  exit 2
fi

GPU_COUNT=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
if (( ISAAC_GPU >= GPU_COUNT )); then
  echo "ISAAC_GPU=${ISAAC_GPU} 超出当前 GPU 数量 ${GPU_COUNT}。" >&2
  exit 2
fi
ISAAC_FREE_MIB=$(nvidia-smi --id="${ISAAC_GPU}" --query-gpu=memory.free \
  --format=csv,noheader,nounits | awk 'NR==1 {gsub(/ /, ""); print}')
if (( ISAAC_FREE_MIB < ISAAC_MIN_FREE_MIB )); then
  echo "ISAAC_GPU=${ISAAC_GPU} 仅剩 ${ISAAC_FREE_MIB} MiB，低于 ${ISAAC_MIN_FREE_MIB} MiB。" >&2
  exit 2
fi

mkdir -p "${OUTPUT_ROOT}"
VIDEO_ARG="--no-record-video"
if [[ "${RECORD_VIDEO}" == "1" ]]; then
  VIDEO_ARG="--record-video"
fi
echo "[Isaac main] physical GPU=${ISAAC_GPU} (${ISAAC_FREE_MIB} MiB free), episode=${EPISODE_INDEX}, backend=${WAM_BACKEND}, controller=${CONTROLLER_MODE}"
docker exec \
  --env "CUDA_VISIBLE_DEVICES=${ISAAC_GPU}" \
  --env "MOBILEMANIBENCH_ROOT=${MOBILEMANIBENCH_ROOT}" \
  -w "${DREAMZERO_ROOT}" "${CONTAINER_NAME}" \
  /root/miniconda3/bin/conda run --no-capture-output -n internutopia python \
  scripts/eval/run_mobilemanibench_g1_isaac_main.py \
  --config "${CONFIG}" \
  --wam-backend "${WAM_BACKEND}" \
  --wam-host "${WAM_HOST}" \
  --wam-port "${WAM_PORT}" \
  --dreamzero-root "${DREAMZERO_ROOT}" \
  --dataset-root "${DATASET_ROOT}" \
  --plan-stats "${PLAN_STATS_PATH}" \
  --episode-index "${EPISODE_INDEX}" \
  --initial-frame-index "${INITIAL_FRAME_INDEX}" \
  --gt-start-frame "${INITIAL_FRAME_INDEX}" \
  --initial-state-source "${INITIAL_STATE_SOURCE}" \
  --initial-state-validation "${INITIAL_STATE_VALIDATION}" \
  --max-plans "${MAX_PLANS}" \
  --execute-ticks "${EXECUTE_TICKS}" \
  --safety-mode "${SAFETY_MODE}" \
  --controller-mode "${CONTROLLER_MODE}" \
  --max-base-linear-mps "${MAX_BASE_LINEAR_MPS}" \
  --max-base-yaw-rps "${MAX_BASE_YAW_RPS}" \
  --max-eef-linear-mps "${MAX_EEF_LINEAR_MPS}" \
  --max-eef-angular-rps "${MAX_EEF_ANGULAR_RPS}" \
  --max-base-linear-accel-mps2 "${MAX_BASE_LINEAR_ACCEL_MPS2}" \
  --max-base-yaw-accel-rps2 "${MAX_BASE_YAW_ACCEL_RPS2}" \
  --max-eef-linear-accel-mps2 "${MAX_EEF_LINEAR_ACCEL_MPS2}" \
  --max-eef-angular-accel-rps2 "${MAX_EEF_ANGULAR_ACCEL_RPS2}" \
  --base-forward-actuator-lead "${BASE_FORWARD_ACTUATOR_LEAD}" \
  --base-yaw-actuator-lead "${BASE_YAW_ACTUATOR_LEAD}" \
  --eef-position-actuator-lead "${EEF_POSITION_ACTUATOR_LEAD}" \
  --eef-rotation-actuator-lead "${EEF_ROTATION_ACTUATOR_LEAD}" \
  "${VIDEO_ARG}" \
  --output-dir "${OUTPUT_ROOT}" \
  --headless \
  --renderer-gpu-index "${ISAAC_GPU}" \
  --device cuda:0

EPISODE_OUTPUT="${OUTPUT_ROOT}/episode_$(printf '%06d' "${EPISODE_INDEX}")"
echo "[Isaac main] 完成。报告：${EPISODE_OUTPUT}/minival_report.json"
if [[ "${RECORD_VIDEO}" == "1" ]]; then
  echo "[Isaac main] 视频：${EPISODE_OUTPUT}/wam_g1_main_closed_loop.mp4"
fi
