#!/usr/bin/env bash
# 常驻启动 main 单窗口 WAM 服务；Isaac 客户端退出后模型仍保留在显存中。
set -euo pipefail

DREAMZERO_ROOT="${DREAMZERO_ROOT:-/data/yihao/codes/dreamzero-main-isaac}"
MOBILEMANIBENCH_ROOT="${MOBILEMANIBENCH_ROOT:-/data/yihao/codes/MobileManiBench}"
CHECKPOINT="${CHECKPOINT:-${DREAMZERO_ROOT}/work_dirs/mobilemanibench_g1_5tasks_wan22_5b_baseline/checkpoint-10000}"
DATASET_ROOT="${DATASET_ROOT:-${MOBILEMANIBENCH_ROOT}/datasets/MobileManipVLA_dreamzero_g1_5tasks/g1}"
WAM_PYTHON="${WAM_PYTHON:-/data/yihao/envs/dreamzero/bin/python}"
# 单卡 low-vram 已通过真实推理验证，并可避免长时间评估中的 NCCL watchdog。
# 如确认双卡链路稳定，仍可显式设置 WAM_GPUS=1,2 覆盖。
WAM_GPUS="${WAM_GPUS:-1}"
WAM_PORT="${WAM_PORT:-8000}"
WAM_INFERENCE_STEPS="${WAM_INFERENCE_STEPS:-16}"
WAM_MIN_FREE_MIB="${WAM_MIN_FREE_MIB:-18000}"
WAM_LOW_VRAM="${WAM_LOW_VRAM:-1}"
CHECKPOINTS_ROOT="${CHECKPOINTS_ROOT:-/data/yihao/codes/checkpoints}"
WAM_SAMPLER_SEED="${WAM_SAMPLER_SEED:-1140}"

if [[ ! "${WAM_GPUS}" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
  echo "WAM_GPUS 必须是逗号分隔的非负 GPU 编号。" >&2
  exit 2
fi
if [[ ! -d "${CHECKPOINT}" ]]; then
  echo "checkpoint 不存在：${CHECKPOINT}" >&2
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
IFS=',' read -r -a WAM_GPU_ARRAY <<<"${WAM_GPUS}"
for gpu in "${WAM_GPU_ARRAY[@]}"; do
  if (( gpu >= GPU_COUNT )); then
    echo "WAM GPU ${gpu} 超出当前 GPU 数量 ${GPU_COUNT}。" >&2
    exit 2
  fi
  free_mib=$(nvidia-smi --id="${gpu}" --query-gpu=memory.free \
    --format=csv,noheader,nounits | awk 'NR==1 {gsub(/ /, ""); print}')
  if (( free_mib < WAM_MIN_FREE_MIB )); then
    echo "WAM GPU ${gpu} 仅剩 ${free_mib} MiB，低于 ${WAM_MIN_FREE_MIB} MiB。" >&2
    exit 2
  fi
done
WAM_NPROC=${#WAM_GPU_ARRAY[@]}
LOW_VRAM_ARG="--no-low-vram"
if [[ "${WAM_LOW_VRAM}" == "1" ]]; then
  LOW_VRAM_ARG="--low-vram"
fi

cd "${DREAMZERO_ROOT}"
if [[ "$(git branch --show-current)" != "wam-main-isaac-minival" ]]; then
  echo "${DREAMZERO_ROOT} 当前不在 wam-main-isaac-minival 分支。" >&2
  exit 2
fi
"${WAM_PYTHON}" eval_utils/serve_mobilemanibench_plan_main.py \
  --checkpoint "${CHECKPOINT}" --dataset-root "${DATASET_ROOT}" \
  --seed "${WAM_SAMPLER_SEED}" --check-only

echo "[WAM main] GPUs=${WAM_GPUS}, nproc=${WAM_NPROC}, port=${WAM_PORT}"
echo "[WAM main] 服务以前台方式常驻；另开终端运行 Isaac 客户端或批量评估器。"
echo "[WAM main] 正在加载模型；看到 '[WAM main] READY' 后再启动客户端。"
exec env CUDA_VISIBLE_DEVICES="${WAM_GPUS}" PYTHONUNBUFFERED=1 \
  DREAMZERO_CHECKPOINTS_ROOT="${CHECKPOINTS_ROOT}" \
  DREAMZERO_MOBILEMANIBENCH_ROOT="${DATASET_ROOT}" \
  DREAMZERO_LOW_VRAM="${WAM_LOW_VRAM}" \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  PYTHONPATH="${DREAMZERO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
  "${WAM_PYTHON}" -u -m torch.distributed.run --standalone \
  --nproc_per_node="${WAM_NPROC}" eval_utils/serve_mobilemanibench_plan_main.py \
  --checkpoint "${CHECKPOINT}" \
  --dataset-root "${DATASET_ROOT}" \
  --seed "${WAM_SAMPLER_SEED}" \
  --num-inference-steps "${WAM_INFERENCE_STEPS}" \
  "${LOW_VRAM_ARG}" \
  --host 127.0.0.1 \
  --port "${WAM_PORT}"
