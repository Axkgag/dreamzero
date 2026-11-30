#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
# The shared virtualenv is editable-installed against the primary checkout.
# Put this worktree first so imports resolve to the joint-decoder code.
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-"4,5,6,7"}
export MOBILEMANIBENCH_DATA_ROOT=${MOBILEMANIBENCH_DATA_ROOT:-"/mnt/yihao/datasets/MobileManiBench/MobileManipVLA_dreamzero_g1_5tasks/g1"}
export INIT_CHECKPOINT=${INIT_CHECKPOINT:-"/mnt/yihao/codes/dreamzero/work_dirs/mobilemanibench_5tasks_vggt_v43/checkpoint-30000"}
export OUTPUT_DIR=${OUTPUT_DIR:-"$REPO_ROOT/work_dirs/vggt_v43_joint_decoders_full_data_dec5e6_metric2e6_point5e6_bs2"}
export NUM_GPUS=${NUM_GPUS:-4}
export MAX_STEPS=${MAX_STEPS:-30000}
export SAVE_STEPS=${SAVE_STEPS:-5000}
export EVAL_STEPS=${EVAL_STEPS:-5000}
export MAX_EVAL_SAMPLES=${MAX_EVAL_SAMPLES:-256}
export VALIDATION_FRACTION=${VALIDATION_FRACTION:-0.1}
export PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-2}
export GRADIENT_ACCUMULATION_STEPS=${GRADIENT_ACCUMULATION_STEPS:-1}
export HEAD_LEARNING_RATE=${HEAD_LEARNING_RATE:-5e-6}
export METRIC_DECODER_LEARNING_RATE=${METRIC_DECODER_LEARNING_RATE:-2e-6}
export POINTMAP_DECODER_LEARNING_RATE=${POINTMAP_DECODER_LEARNING_RATE:-5e-6}
# No trainable backbone or RGB-path optimizer group exists in this mode.
export BACKBONE_LEARNING_RATE=${BACKBONE_LEARNING_RATE:-1e-6}
export RGB_PATH_LEARNING_RATE=${RGB_PATH_LEARNING_RATE:-1e-6}
export WARMUP_RATIO=${WARMUP_RATIO:-0.02}
export MIN_LR_RATE=${MIN_LR_RATE:-0.2}
export REPORT_TO=${REPORT_TO:-none}

echo "VGGT joint-decoder diagnostic:"
echo "  init_checkpoint=$INIT_CHECKPOINT"
echo "  trainable=video_decoder + metric_decoder + pointmap_decoder"
echo "  frozen=backbone + video_encoder + metric_encoder"
echo "  video_decoder_lr=$HEAD_LEARNING_RATE"
echo "  metric_decoder_lr=$METRIC_DECODER_LEARNING_RATE"
echo "  pointmap_decoder_lr=$POINTMAP_DECODER_LEARNING_RATE"
echo "  latent=deterministic frozen 2D/3D latents; KL excluded"
echo "  output_dir=$OUTPUT_DIR"

exec bash "$SCRIPT_DIR/mobilemanibench_vggt_training.sh" \
  model.config.decoder_only_diagnostic=true \
  model.config.decoder_only_train_rgb_path=false \
  model.config.decoder_only_train_geometry_decoders=true \
  model.config.decoder_only_sample_posterior=false \
  model.config.lpips_loss_weight=0.15 \
  model.config.ssim_loss_weight=0.2 \
  model.config.spatial_gradient_loss_weight=0.1 \
  model.config.laplacian_loss_weight=0.075 \
  model.config.temporal_difference_loss_weight=0.1 \
  model.config.masked_view_probability=0.0 \
  metric_decoder_learning_rate="$METRIC_DECODER_LEARNING_RATE" \
  pointmap_decoder_learning_rate="$POINTMAP_DECODER_LEARNING_RATE" \
  validation_fraction="$VALIDATION_FRACTION" \
  validation_sample_stride=1 \
  visualization.train_interval=500 \
  visualization.val_interval=500 \
  "$@"
