#!/usr/bin/env bash
# 常驻启动 multiblock-wamv2 WAM 服务；Isaac 客户端退出后模型仍保留在显存中。
set -euo pipefail

DREAMZERO_ROOT="${DREAMZERO_ROOT:-/data/yihao/codes/dreamzero-multiblock-wamv2}"
MOBILEMANIBENCH_ROOT="${MOBILEMANIBENCH_ROOT:-/data/yihao/codes/MobileManiBench}"
: "${CHECKPOINT:?请设置 CHECKPOINT=/data/yihao/codes/.../checkpoint-<step>}"
DATASET_ROOT="${DATASET_ROOT:-${MOBILEMANIBENCH_ROOT}/datasets/MobileManipVLA_dreamzero_g1_5tasks/g1}"
WAM_PYTHON="${WAM_PYTHON:-/data/yihao/envs/dreamzero/bin/python}"
WAM_GPU="${WAM_GPU:-0}"
WAM_PORT="${WAM_PORT:-8000}"
WAM_INFERENCE_STEPS="${WAM_INFERENCE_STEPS:-16}"
WAM_MIN_FREE_MIB="${WAM_MIN_FREE_MIB:-20000}"
WAM_LOW_VRAM="${WAM_LOW_VRAM:-1}"
CHECKPOINTS_ROOT="${CHECKPOINTS_ROOT:-/data/yihao/codes/checkpoints}"
PLAN_STATS_PATH="${PLAN_STATS_PATH:-${DATASET_ROOT}/meta/dynamic_plan_stats/block_plan_95252d8d2cd5243f.json}"

if [[ ! "${WAM_GPU}" =~ ^[0-9]+$ ]]; then
  echo "WAM_GPU 必须是单个非负 GPU 编号；v2 服务当前为单进程单卡。" >&2
  exit 2
fi
if [[ ! -d "${CHECKPOINT}" ]]; then
  echo "checkpoint 不存在：${CHECKPOINT}" >&2
  exit 2
fi
if [[ ! -f "${PLAN_STATS_PATH}" ]]; then
  echo "缺少 v2 动态计划统计：${PLAN_STATS_PATH}" >&2
  echo "需要先为 anchors=[0,48,96,144]、offsets=[1,2,4,8,16,32,48] 生成/同步统计。" >&2
  exit 2
fi
REQUIRED_BASE_FILES=(
  "${CHECKPOINTS_ROOT}/Wan2.2-TI2V-5B/models_t5_umt5-xxl-enc-bf16.pth"
  "${CHECKPOINTS_ROOT}/Wan2.1-I2V-14B-480P/models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth"
  "${CHECKPOINTS_ROOT}/Wan2.2-TI2V-5B/Wan2.2_VAE.pth"
  "${CHECKPOINTS_ROOT}/Wan2.2-TI2V-5B/diffusion_pytorch_model.safetensors.index.json"
  "${CHECKPOINTS_ROOT}/Wan2.2-TI2V-5B/diffusion_pytorch_model-00001-of-00003.safetensors"
  "${CHECKPOINTS_ROOT}/Wan2.2-TI2V-5B/diffusion_pytorch_model-00002-of-00003.safetensors"
  "${CHECKPOINTS_ROOT}/Wan2.2-TI2V-5B/diffusion_pytorch_model-00003-of-00003.safetensors"
  "${CHECKPOINTS_ROOT}/umt5-xxl/tokenizer.json"
)
for required_file in "${REQUIRED_BASE_FILES[@]}"; do
  if [[ ! -f "${required_file}" ]]; then
    echo "缺少基础权重文件：${required_file}" >&2
    exit 2
  fi
done
if ss -ltn | grep -q ":${WAM_PORT} "; then
  echo "端口 ${WAM_PORT} 已被占用；若 WAM 已启动，请直接运行 Isaac 客户端。" >&2
  exit 2
fi

GPU_COUNT=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
if (( WAM_GPU >= GPU_COUNT )); then
  echo "WAM_GPU=${WAM_GPU} 超出当前 GPU 数量 ${GPU_COUNT}。" >&2
  exit 2
fi
WAM_FREE_MIB=$(nvidia-smi --id="${WAM_GPU}" --query-gpu=memory.free \
  --format=csv,noheader,nounits | awk 'NR==1 {gsub(/ /, ""); print}')
if (( WAM_FREE_MIB < WAM_MIN_FREE_MIB )); then
  echo "WAM_GPU=${WAM_GPU} 仅剩 ${WAM_FREE_MIB} MiB，低于 ${WAM_MIN_FREE_MIB} MiB。" >&2
  exit 2
fi

cd "${DREAMZERO_ROOT}"
if [[ "$(git branch --show-current)" != "multiblock-wamv2" ]]; then
  echo "${DREAMZERO_ROOT} 当前不在 multiblock-wamv2 分支。" >&2
  exit 2
fi
echo "[WAM v2] GPU=${WAM_GPU} (${WAM_FREE_MIB} MiB free), port=${WAM_PORT}"
echo "[WAM v2] 服务以前台方式常驻；另开终端运行 Isaac 客户端。"
exec env CUDA_VISIBLE_DEVICES="${WAM_GPU}" PYTHONUNBUFFERED=1 \
  DREAMZERO_CHECKPOINTS_ROOT="${CHECKPOINTS_ROOT}" \
  DREAMZERO_MOBILEMANIBENCH_ROOT="${DATASET_ROOT}" \
  DREAMZERO_LOW_VRAM="${WAM_LOW_VRAM}" \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  PYTHONPATH="${DREAMZERO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
  "${WAM_PYTHON}" -u -m eval_utils.serve_mobilemanibench_wam \
  --checkpoint "${CHECKPOINT}" \
  --dataset-root "${DATASET_ROOT}" \
  --num-inference-steps "${WAM_INFERENCE_STEPS}" \
  --host 127.0.0.1 \
  --port "${WAM_PORT}"
