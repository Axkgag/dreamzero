#!/usr/bin/env bash
# 在 4090 主机上一键启动 main 分支 WAM 服务，并在 lyh-wam 中执行一次低风险 Isaac 最小闭环。
set -euo pipefail

DREAMZERO_ROOT="${DREAMZERO_ROOT:-/data/yihao/codes/dreamzero-main-isaac}"
MOBILEMANIBENCH_ROOT="${MOBILEMANIBENCH_ROOT:-/data/yihao/codes/MobileManiBench}"
CHECKPOINT="${CHECKPOINT:-/data/yihao/codes/dreamzero/work_dirs/mobilemanibench_g1_5tasks_wan22_5b_baseline/checkpoint-10000}"
DATASET_ROOT="${DATASET_ROOT:-${MOBILEMANIBENCH_ROOT}/datasets/MobileManipVLA_dreamzero_g1_5tasks/g1}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${MOBILEMANIBENCH_ROOT}/outputs/wam_g1_main_checkpoint10000_minival}"
WAM_PYTHON="${WAM_PYTHON:-/data/yihao/envs/dreamzero/bin/python}"
WAM_GPUS="${WAM_GPUS:-1,2}"
ISAAC_GPU="${ISAAC_GPU:-3}"
WAM_PORT="${WAM_PORT:-8000}"
WAM_INFERENCE_STEPS="${WAM_INFERENCE_STEPS:-16}"
# 模型初始化 seed 由 checkpoint 的 experiment_cfg/conf.yaml 自动读取。
# WAM_SAMPLER_SEED 只控制 Flow 推理噪声，与模型初始化 seed 相互独立。
WAM_SAMPLER_SEED="${WAM_SAMPLER_SEED:-1140}"
EPISODE_INDEX="${EPISODE_INDEX:-71243}"
MAX_PLANS="${MAX_PLANS:-150}"
EXECUTE_TICKS="${EXECUTE_TICKS:-4}"
SAFETY_MODE="${SAFETY_MODE:-unrestricted}"
WAM_STARTUP_TIMEOUT_S="${WAM_STARTUP_TIMEOUT_S:-1200}"

mkdir -p "${OUTPUT_ROOT}"
PREFLIGHT_REPORT="${OUTPUT_ROOT}/wam_preflight.json"
SERVER_LOG="${OUTPUT_ROOT}/wam_server.log"

cd "${DREAMZERO_ROOT}"
if ! "${WAM_PYTHON}" eval_utils/serve_mobilemanibench_plan_main.py \
  --checkpoint "${CHECKPOINT}" \
  --dataset-root "${DATASET_ROOT}" \
  --seed "${WAM_SAMPLER_SEED}" \
  --check-only >"${PREFLIGHT_REPORT}"; then
  cat "${PREFLIGHT_REPORT}"
  echo "WAM 预检未通过：请先补齐报告中 exists=false 的基础权重。" >&2
  exit 2
fi

if ss -ltn | grep -q ":${WAM_PORT} "; then
  echo "端口 ${WAM_PORT} 已被占用；请设置其他 WAM_PORT。" >&2
  exit 2
fi

SERVER_PID=""
cleanup() {
  if [[ -n "${SERVER_PID}" ]] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    kill "${SERVER_PID}" 2>/dev/null || true
    wait "${SERVER_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

CUDA_VISIBLE_DEVICES="${WAM_GPUS}" "${WAM_PYTHON}" -m torch.distributed.run \
  --standalone --nproc_per_node=2 \
  eval_utils/serve_mobilemanibench_plan_main.py \
  --checkpoint "${CHECKPOINT}" \
  --dataset-root "${DATASET_ROOT}" \
  --seed "${WAM_SAMPLER_SEED}" \
  --num-inference-steps "${WAM_INFERENCE_STEPS}" \
  --host 127.0.0.1 \
  --port "${WAM_PORT}" >"${SERVER_LOG}" 2>&1 &
SERVER_PID=$!

# 基础模型首次加载较慢；等待服务端口，同时监测 torchrun 是否提前失败。
SERVER_READY=0
SERVER_READY_ATTEMPTS=$(( (WAM_STARTUP_TIMEOUT_S + 1) / 2 ))
for _ in $(seq 1 "${SERVER_READY_ATTEMPTS}"); do
  if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "WAM 服务启动失败，日志如下：" >&2
    tail -n 120 "${SERVER_LOG}" >&2
    exit 1
  fi
  if "${WAM_PYTHON}" -c \
    "from websockets.sync.client import connect; s=connect('ws://127.0.0.1:${WAM_PORT}', compression=None, max_size=None, open_timeout=1); s.recv(); s.close()" \
    >/dev/null 2>&1; then
    SERVER_READY=1
    break
  fi
  sleep 2
done
if [[ "${SERVER_READY}" -ne 1 ]]; then
  echo "WAM 服务在 ${WAM_STARTUP_TIMEOUT_S} 秒内未就绪。" >&2
  tail -n 120 "${SERVER_LOG}" >&2
  exit 1
fi

cd "${MOBILEMANIBENCH_ROOT}"
docker exec -w "${MOBILEMANIBENCH_ROOT}" lyh-wam \
  /root/miniconda3/bin/conda run -n internutopia python \
  unimanip/rsl_ppo/run_wam_g1_isaac_minival.py \
  --wam-backend websocket \
  --wam-host 127.0.0.1 \
  --wam-port "${WAM_PORT}" \
  --episode-index "${EPISODE_INDEX}" \
  --max-plans "${MAX_PLANS}" \
  --execute-ticks "${EXECUTE_TICKS}" \
  --safety-mode "${SAFETY_MODE}" \
  --output-dir "${OUTPUT_ROOT}" \
  --headless \
  --device "cuda:${ISAAC_GPU}"

EPISODE_OUTPUT="${OUTPUT_ROOT}/episode_$(printf '%06d' "${EPISODE_INDEX}")"
python3 -c \
  "import json,pathlib; p=pathlib.Path('${EPISODE_OUTPUT}/minival_report.json'); r=json.loads(p.read_text()); assert r.get('status') == 'passed', r"
echo "最小闭环完成：${EPISODE_OUTPUT}"
