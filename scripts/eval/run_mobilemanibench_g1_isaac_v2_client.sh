#!/usr/bin/env bash
# 连接已常驻的 WAM v2 服务，只启动一次 Isaac stop-and-plan episode。
set -euo pipefail

DREAMZERO_ROOT="${DREAMZERO_ROOT:-/data/yihao/codes/dreamzero-multiblock-wamv2}"
MOBILEMANIBENCH_ROOT="${MOBILEMANIBENCH_ROOT:-/data/yihao/codes/MobileManiBench}"
DATASET_ROOT="${DATASET_ROOT:-${MOBILEMANIBENCH_ROOT}/datasets/MobileManipVLA_dreamzero_g1_5tasks/g1}"
PLAN_STATS_PATH="${PLAN_STATS_PATH:-${DATASET_ROOT}/meta/dynamic_plan_stats/block_plan_95252d8d2cd5243f.json}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${MOBILEMANIBENCH_ROOT}/outputs/wam_g1_v2_stop_and_plan}"
WAM_PYTHON="${WAM_PYTHON:-/data/yihao/envs/dreamzero/bin/python}"
WAM_PORT="${WAM_PORT:-8000}"
WAM_BACKEND="${WAM_BACKEND:-websocket}"
ISAAC_GPU="${ISAAC_GPU:-1}"
ISAAC_MIN_FREE_MIB="${ISAAC_MIN_FREE_MIB:-16384}"
EPISODE_INDEX="${EPISODE_INDEX:-71243}"
MAX_PLANS="${MAX_PLANS:-150}"
EXECUTE_TICKS=16
SAFETY_MODE="${SAFETY_MODE:-unrestricted}"
CONTROLLER_MODE="${CONTROLLER_MODE:-smooth}"
INITIAL_FRAME_INDEX="${INITIAL_FRAME_INDEX:-0}"
INITIAL_STATE_SOURCE="${INITIAL_STATE_SOURCE:-dataset_frame}"
INITIAL_STATE_VALIDATION="${INITIAL_STATE_VALIDATION:-strict}"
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
if [[ ! -f "${PLAN_STATS_PATH}" ]]; then
  echo "缺少与 checkpoint 匹配的 v2 计划统计：${PLAN_STATS_PATH}" >&2
  exit 2
fi
if [[ "${WAM_BACKEND}" == "websocket" ]]; then
  if ! timeout 10s "${WAM_PYTHON}" -c \
    "from websockets.sync.client import connect; s=connect('ws://127.0.0.1:${WAM_PORT}', compression=None, max_size=None, open_timeout=3); s.recv(timeout=3); s.close()" \
    >/dev/null 2>&1; then
    echo "127.0.0.1:${WAM_PORT} 没有可用的 WAM v2 服务；请先运行 server 启动脚本。" >&2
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
echo "[Isaac v2] physical GPU=${ISAAC_GPU} (${ISAAC_FREE_MIB} MiB free), episode=${EPISODE_INDEX}, backend=${WAM_BACKEND}, controller=${CONTROLLER_MODE}"
docker exec \
  --env "CUDA_VISIBLE_DEVICES=${ISAAC_GPU}" \
  --env "MOBILEMANIBENCH_ROOT=${MOBILEMANIBENCH_ROOT}" \
  -w "${DREAMZERO_ROOT}" lyh-wam \
  /root/miniconda3/bin/conda run --no-capture-output -n internutopia python \
  scripts/eval/run_mobilemanibench_g1_isaac_v2.py \
  --wam-backend "${WAM_BACKEND}" \
  --wam-host 127.0.0.1 \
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
  --output-dir "${OUTPUT_ROOT}" \
  --headless \
  --renderer-gpu-index "${ISAAC_GPU}" \
  --device cuda:0

EPISODE_OUTPUT="${OUTPUT_ROOT}/episode_$(printf '%06d' "${EPISODE_INDEX}")"
echo "[Isaac v2] 完成。报告：${EPISODE_OUTPUT}/minival_report.json"
echo "[Isaac v2] 视频：${EPISODE_OUTPUT}/wam_g1_v2_stop_and_plan.mp4"
