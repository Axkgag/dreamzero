#!/usr/bin/env bash
# 在 4090 主机启动 multiblock-wam 缓存服务，并在 lyh-wam 中执行 Isaac 闭环。
set -euo pipefail

DREAMZERO_ROOT="${DREAMZERO_ROOT:-/data/yihao/codes/dreamzero}"
MOBILEMANIBENCH_ROOT="${MOBILEMANIBENCH_ROOT:-/data/yihao/codes/MobileManiBench}"
: "${CHECKPOINT:?请设置 CHECKPOINT=/data/yihao/codes/dreamzero/work_dirs/<multiblock-run>/checkpoint-<step>}"
DATASET_ROOT="${DATASET_ROOT:-${MOBILEMANIBENCH_ROOT}/datasets/MobileManipVLA_dreamzero_g1_5tasks/g1}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${MOBILEMANIBENCH_ROOT}/outputs/wam_g1_multiblock_minival}"
WAM_PYTHON="${WAM_PYTHON:-/data/yihao/envs/dreamzero/bin/python}"
WAM_GPUS="${WAM_GPUS:-0,1}"
# 每个可见 GPU 启动一个模型并行 rank，无需调用者重复指定进程数。
WAM_NPROC=$(awk -F, '{print NF}' <<<"${WAM_GPUS}")
ISAAC_GPU="${ISAAC_GPU:-2}"
# Isaac Sim 在容器内只看到一张 CUDA 卡后，该物理卡会重映射为逻辑 cuda:0。
ISAAC_LOGICAL_GPU=0
# 低于该阈值时在加载 WAM 前直接退出，避免 Kit 原生插件以段错误结束。
ISAAC_MIN_FREE_MIB="${ISAAC_MIN_FREE_MIB:-16384}"
WAM_PORT="${WAM_PORT:-8000}"
WAM_INFERENCE_STEPS="${WAM_INFERENCE_STEPS:-16}"
# 模型初始化 seed 由 checkpoint 的 experiment_cfg/conf.yaml 自动读取。
# WAM_SAMPLER_SEED 只控制 Flow 推理噪声，与模型初始化 seed 相互独立。
WAM_SAMPLER_SEED="${WAM_SAMPLER_SEED:-1140}"
EPISODE_INDEX="${EPISODE_INDEX:-71243}"
MAX_PLANS="${MAX_PLANS:-4}"
# 训练 block stride=8；必须完整执行到下一锚点，才能采集真实的 9 帧缓存输入。
EXECUTE_TICKS="${EXECUTE_TICKS:-8}"
SAFETY_MODE="${SAFETY_MODE:-unrestricted}"
BASE_LATERAL_GAIN_RPS_PER_M="${BASE_LATERAL_GAIN_RPS_PER_M:-2.0}"
MAX_BASE_LATERAL_CORRECTION_RPS="${MAX_BASE_LATERAL_CORRECTION_RPS:-0.15}"
WAM_STARTUP_TIMEOUT_S="${WAM_STARTUP_TIMEOUT_S:-1200}"
ISAAC_STARTUP_TIMEOUT_S="${ISAAC_STARTUP_TIMEOUT_S:-300}"

if [[ ! "${ISAAC_GPU}" =~ ^[0-9]+$ ]]; then
  echo "ISAAC_GPU 必须是非负整数，实际为：${ISAAC_GPU}" >&2
  exit 2
fi
if [[ ! "${ISAAC_MIN_FREE_MIB}" =~ ^[0-9]+$ ]]; then
  echo "ISAAC_MIN_FREE_MIB 必须是非负整数，实际为：${ISAAC_MIN_FREE_MIB}" >&2
  exit 2
fi

IFS=',' read -r -a WAM_GPU_LIST <<<"${WAM_GPUS}"
for gpu in "${WAM_GPU_LIST[@]}"; do
  gpu="${gpu//[[:space:]]/}"
  if [[ ! "${gpu}" =~ ^[0-9]+$ ]]; then
    echo "WAM_GPUS 必须是逗号分隔的 GPU 编号，实际为：${WAM_GPUS}" >&2
    exit 2
  fi
  if [[ "${gpu}" == "${ISAAC_GPU}" ]]; then
    echo "WAM_GPUS=${WAM_GPUS} 与 ISAAC_GPU=${ISAAC_GPU} 重叠。" >&2
    exit 2
  fi
done

GPU_COUNT=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
if (( ISAAC_GPU >= GPU_COUNT )); then
  echo "ISAAC_GPU=${ISAAC_GPU} 超出当前 GPU 数量 ${GPU_COUNT}。" >&2
  exit 2
fi
ISAAC_FREE_MIB=$(nvidia-smi --id="${ISAAC_GPU}" --query-gpu=memory.free \
  --format=csv,noheader,nounits | awk 'NR==1 {gsub(/ /, ""); print}')
if [[ -z "${ISAAC_FREE_MIB}" ]]; then
  echo "无法读取 ISAAC_GPU=${ISAAC_GPU} 的空闲显存。" >&2
  exit 2
fi
if (( ISAAC_FREE_MIB < ISAAC_MIN_FREE_MIB )); then
  echo "ISAAC_GPU=${ISAAC_GPU} 仅剩 ${ISAAC_FREE_MIB} MiB，低于要求的 ${ISAAC_MIN_FREE_MIB} MiB。" >&2
  exit 2
fi
echo "[GPU] WAM physical=${WAM_GPUS}; Isaac physical=${ISAAC_GPU} " \
  "(${ISAAC_FREE_MIB} MiB free) -> container cuda:${ISAAC_LOGICAL_GPU}"

mkdir -p "${OUTPUT_ROOT}"
PREFLIGHT_REPORT="${OUTPUT_ROOT}/wam_preflight.json"
SERVER_LOG="${OUTPUT_ROOT}/wam_server.log"

cd "${DREAMZERO_ROOT}"
if [[ "$(git branch --show-current)" != "multiblock-wam" ]]; then
  echo "${DREAMZERO_ROOT} 当前不是 multiblock-wam 分支。" >&2
  exit 2
fi
if [[ "${EXECUTE_TICKS}" -ne 8 ]]; then
  echo "multiblock cached 闭环要求 EXECUTE_TICKS=8。" >&2
  exit 2
fi
if ! "${WAM_PYTHON}" eval_utils/serve_mobilemanibench_multiblock_wam.py \
  --checkpoint "${CHECKPOINT}" \
  --dataset-root "${DATASET_ROOT}" \
  --seed "${WAM_SAMPLER_SEED}" \
  --check-only >"${PREFLIGHT_REPORT}"; then
  cat "${PREFLIGHT_REPORT}"
  echo "WAM 预检未通过：请先补齐报告中 exists=false 的基础权重。" >&2
  exit 2
fi
# 预检已经按 checkpoint 配置和部署路径解析出唯一的动态计划统计；Isaac
# 客户端必须复用同一文件，避免报告继续读取旧单帧 meta/plan_stats.json。
PLAN_STATS_PATH=$("${WAM_PYTHON}" -c \
  "import json; print(json.load(open('${PREFLIGHT_REPORT}'))['paths']['plan_stats']['path'])")
if [[ ! -f "${PLAN_STATS_PATH}" ]]; then
  echo "预检解析的计划统计不存在：${PLAN_STATS_PATH}" >&2
  exit 2
fi

if ss -ltn | grep -q ":${WAM_PORT} "; then
    echo "端口 ${WAM_PORT} 已被占用；请设置其他 WAM_PORT。" >&2
    exit 2
fi

# 旧启动器被 Ctrl-C 中断时可能只结束 torchrun 父进程，尚未监听端口的模型
# worker 会成为 PPID=1 的孤儿，后续重复加载看起来就像推理一直卡住。
EXISTING_WAM_PIDS=$(pgrep -f \
  "[s]erve_mobilemanibench_multiblock_wam.py.*--port ${WAM_PORT}" || true)
if [[ -n "${EXISTING_WAM_PIDS}" ]]; then
  echo "发现同端口的 WAM 残留/运行进程：${EXISTING_WAM_PIDS}" >&2
  ps -o pid,ppid,stat,etimes,cmd -p "${EXISTING_WAM_PIDS//$'\n'/,}" >&2 || true
  echo "请先确认并结束上述进程，再重新运行，避免重复加载模型。" >&2
  exit 2
fi

EXISTING_ISAAC_PIDS=$(pgrep -f \
  "[r]un_wam_g1_isaac_minival.py.*--wam-port ${WAM_PORT}" || true)
if [[ -n "${EXISTING_ISAAC_PIDS}" ]]; then
  echo "发现仍连接端口 ${WAM_PORT} 的旧 Isaac 验证进程：${EXISTING_ISAAC_PIDS}" >&2
  ps -o pid,ppid,stat,etimes,cmd -p "${EXISTING_ISAAC_PIDS//$'\n'/,}" >&2 || true
  echo "请先结束旧验证，避免多个客户端抢占同一个 WAM cache session。" >&2
  exit 2
fi

SERVER_PID=""
ISAAC_DOCKER_EXEC_PID=""
cleanup() {
  if [[ -n "${ISAAC_DOCKER_EXEC_PID}" ]] \
    && kill -0 "${ISAAC_DOCKER_EXEC_PID}" 2>/dev/null; then
    # docker exec 客户端退出不保证容器内进程随之退出；按本次唯一输出目录
    # 精确终止对应的 conda/python 进程，避免残留客户端再次连接 8000。
    docker exec lyh-wam /usr/bin/pkill -TERM -f \
      "[r]un_wam_g1_isaac_minival.py.*--output-dir ${OUTPUT_ROOT}" \
      2>/dev/null || true
    kill -TERM "${ISAAC_DOCKER_EXEC_PID}" 2>/dev/null || true
    wait "${ISAAC_DOCKER_EXEC_PID}" 2>/dev/null || true
  fi
  if [[ -n "${SERVER_PID}" ]]; then
    # SERVER_PID 也是 setsid 创建的进程组 ID；结束整个组，避免模型 rank
    # 在 torchrun 父进程退出后成为孤儿。
    kill -TERM -- "-${SERVER_PID}" 2>/dev/null || true
    wait "${SERVER_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

echo "[WAM] 开始加载 checkpoint；详细日志：${SERVER_LOG}"
setsid env CUDA_VISIBLE_DEVICES="${WAM_GPUS}" PYTHONUNBUFFERED=1 \
  "${WAM_PYTHON}" -u -m torch.distributed.run \
  --standalone --nproc_per_node="${WAM_NPROC}" \
  eval_utils/serve_mobilemanibench_multiblock_wam.py \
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
for attempt in $(seq 1 "${SERVER_READY_ATTEMPTS}"); do
  if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "WAM 服务启动失败，日志如下：" >&2
    tail -n 120 "${SERVER_LOG}" >&2
    exit 1
  fi
  if timeout 6s "${WAM_PYTHON}" -c \
    "from websockets.sync.client import connect; s=connect('ws://127.0.0.1:${WAM_PORT}', compression=None, max_size=None, open_timeout=2); s.recv(timeout=2); s.close()" \
    >/dev/null 2>&1; then
    SERVER_READY=1
    break
  fi
  ATTEMPT_ELAPSED_S=$(( 2 * attempt ))
  if (( ATTEMPT_ELAPSED_S % 30 == 0 )); then
    echo "[WAM] 已等待 ${ATTEMPT_ELAPSED_S}s，模型仍在加载；最近日志："
    tail -n 3 "${SERVER_LOG}" || true
  fi
  sleep 2
done
if [[ "${SERVER_READY}" -ne 1 ]]; then
  echo "WAM 服务在 ${WAM_STARTUP_TIMEOUT_S} 秒内未就绪。" >&2
  tail -n 120 "${SERVER_LOG}" >&2
  exit 1
fi

cd "${MOBILEMANIBENCH_ROOT}"
EPISODE_OUTPUT="${OUTPUT_ROOT}/episode_$(printf '%06d' "${EPISODE_INDEX}")"
ISAAC_REPORT="${EPISODE_OUTPUT}/minival_report.json"
ISAAC_LAUNCH_MARKER="${OUTPUT_ROOT}/.isaac_launch_marker"
touch "${ISAAC_LAUNCH_MARKER}"
# CUDA_VISIBLE_DEVICES 必须在 Python/SimulationApp 导入前设置。这样 CUDA interop
# 不会为容器中 NVIDIA_VISIBLE_DEVICES=all 暴露的其它满载 GPU 创建上下文。
docker exec \
  --env "CUDA_VISIBLE_DEVICES=${ISAAC_GPU}" \
  -w "${MOBILEMANIBENCH_ROOT}" lyh-wam \
  /root/miniconda3/bin/conda run --no-capture-output -n internutopia python \
  unimanip/rsl_ppo/run_wam_g1_isaac_minival.py \
  --wam-backend websocket \
  --wam-host 127.0.0.1 \
  --wam-port "${WAM_PORT}" \
  --dreamzero-root "${DREAMZERO_ROOT}" \
  --plan-stats "${PLAN_STATS_PATH}" \
  --episode-index "${EPISODE_INDEX}" \
  --max-plans "${MAX_PLANS}" \
  --execute-ticks "${EXECUTE_TICKS}" \
  --multiblock-cached \
  --safety-mode "${SAFETY_MODE}" \
  --base-lateral-gain-rps-per-m "${BASE_LATERAL_GAIN_RPS_PER_M}" \
  --max-base-lateral-correction-rps "${MAX_BASE_LATERAL_CORRECTION_RPS}" \
  --output-dir "${OUTPUT_ROOT}" \
  --headless \
  --renderer-gpu-index "${ISAAC_GPU}" \
  --device "cuda:${ISAAC_LOGICAL_GPU}" &
ISAAC_DOCKER_EXEC_PID=$!

ISAAC_READY=0
ISAAC_READY_ATTEMPTS=$(( (ISAAC_STARTUP_TIMEOUT_S + 1) / 2 ))
for attempt in $(seq 1 "${ISAAC_READY_ATTEMPTS}"); do
  if [[ -f "${ISAAC_REPORT}" && "${ISAAC_REPORT}" -nt "${ISAAC_LAUNCH_MARKER}" ]]; then
    ISAAC_READY=1
    break
  fi
  if ! kill -0 "${ISAAC_DOCKER_EXEC_PID}" 2>/dev/null; then
    wait "${ISAAC_DOCKER_EXEC_PID}"
  fi
  ATTEMPT_ELAPSED_S=$(( 2 * attempt ))
  if (( ATTEMPT_ELAPSED_S % 30 == 0 )); then
    echo "[Isaac] 已等待 ${ATTEMPT_ELAPSED_S}s，SimulationApp/场景仍在初始化。"
  fi
  sleep 2
done
if [[ "${ISAAC_READY}" -ne 1 ]]; then
  echo "Isaac 在 ${ISAAC_STARTUP_TIMEOUT_S} 秒内未生成运行报告。" >&2
  echo "请检查容器内最新 /isaac-sim/kit/logs/Kit/Isaac-Sim/4.5/kit_*.log。" >&2
  exit 1
fi
wait "${ISAAC_DOCKER_EXEC_PID}"
ISAAC_DOCKER_EXEC_PID=""

python3 -c \
  "import json,pathlib; p=pathlib.Path('${EPISODE_OUTPUT}/minival_report.json'); r=json.loads(p.read_text()); assert r.get('status') == 'passed', r"
echo "最小闭环完成：${EPISODE_OUTPUT}"
