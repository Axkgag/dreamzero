#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
# The shared virtualenv is editable-installed against the primary checkout.
# Put this worktree first so imports and Hydra targets resolve to this code.
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

# Full-data RGB-path + decoder diagnostic initialized from the original v4.3
# tokenizer. Every value remains overridable through the environment.
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-"4,5,6,7"}
export MOBILEMANIBENCH_DATA_ROOT=${MOBILEMANIBENCH_DATA_ROOT:-"/mnt/yihao/datasets/MobileManiBench/MobileManipVLA_dreamzero_g1_5tasks/g1"}
export INIT_CHECKPOINT=${INIT_CHECKPOINT:-"/mnt/yihao/codes/dreamzero/work_dirs/mobilemanibench_5tasks_vggt_v43/checkpoint-30000"}
export OUTPUT_DIR=${OUTPUT_DIR:-"$REPO_ROOT/work_dirs/vggt_v43_rgb_path_decoder_full_data_rgb1e6_dec5e6_bs2"}
export NUM_GPUS=${NUM_GPUS:-4}
export MAX_STEPS=${MAX_STEPS:-30000}
export SAVE_STEPS=${SAVE_STEPS:-5000}
export EVAL_STEPS=${EVAL_STEPS:-5000}
export MAX_EVAL_SAMPLES=${MAX_EVAL_SAMPLES:-256}
export VALIDATION_FRACTION=${VALIDATION_FRACTION:-0.1}
export PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-2}
export GRADIENT_ACCUMULATION_STEPS=${GRADIENT_ACCUMULATION_STEPS:-1}
export HEAD_LEARNING_RATE=${HEAD_LEARNING_RATE:-5e-6}
export TRAIN_RGB_PATH=${TRAIN_RGB_PATH:-0}
export RGB_PATH_LEARNING_RATE=${RGB_PATH_LEARNING_RATE:-1e-6}
# No backbone optimizer group exists in decoder-only mode; this value is
# accepted only to satisfy the shared launcher interface.
export BACKBONE_LEARNING_RATE=${BACKBONE_LEARNING_RATE:-1e-6}
export WARMUP_RATIO=${WARMUP_RATIO:-0.02}
export MIN_LR_RATE=${MIN_LR_RATE:-0.2}
export REPORT_TO=${REPORT_TO:-none}

if [ "$TRAIN_RGB_PATH" != "0" ] && [ "$TRAIN_RGB_PATH" != "1" ]; then
  echo "ERROR: TRAIN_RGB_PATH must be 0 or 1, got $TRAIN_RGB_PATH" >&2
  exit 1
fi
TRAIN_RGB_PATH_BOOL="$([ "$TRAIN_RGB_PATH" = "1" ] && echo true || echo false)"

echo "VGGT RGB-path + decoder diagnostic:"
echo "  fixed_encoder_checkpoint=$INIT_CHECKPOINT"
echo "  data_root=$MOBILEMANIBENCH_DATA_ROOT"
echo "  trainable=video_decoder$([ "$TRAIN_RGB_PATH" = "1" ] && echo ' + video_encoder.rgb_encoder' || true)"
echo "  rgb_path_learning_rate=$RGB_PATH_LEARNING_RATE"
echo "  latent=posterior mean; rgb_path_gradient=$TRAIN_RGB_PATH_BOOL"
echo "  objective=RGB reconstruction only; no KL or geometry gradient"
echo "  output_dir=$OUTPUT_DIR"
echo "  validation_fraction=$VALIDATION_FRACTION"

exec bash "$SCRIPT_DIR/mobilemanibench_vggt_training.sh" \
  model.config.decoder_only_diagnostic=true \
  model.config.decoder_only_train_rgb_path="$TRAIN_RGB_PATH_BOOL" \
  model.config.decoder_only_sample_posterior=false \
  model.config.lpips_loss_weight=0.15 \
  model.config.ssim_loss_weight=0.2 \
  model.config.spatial_gradient_loss_weight=0.1 \
  model.config.laplacian_loss_weight=0.075 \
  model.config.temporal_difference_loss_weight=0.1 \
  model.config.masked_view_probability=0.0 \
  validation_fraction="$VALIDATION_FRACTION" \
  validation_sample_stride=1 \
  visualization.train_interval=500 \
  visualization.val_interval=500 \
  "$@"
