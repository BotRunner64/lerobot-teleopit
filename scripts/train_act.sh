#!/usr/bin/env bash
set -euo pipefail

dataset_root="${1:-data/lerobot/pick_and_place_cup}"
dataset_name="${dataset_root%/}"
dataset_name="${dataset_name##*/}"
steps="${3:-150000}"
chunk_size="${CHUNK_SIZE:-50}"
output_dir="${2:-outputs/train/act_${dataset_name}_h${chunk_size}_${steps}}"

dataset_repo_id="local/${dataset_name}"
n_action_steps="${N_ACTION_STEPS:-3}"
batch_size="${BATCH_SIZE:-8}"
save_freq="${SAVE_FREQ:-25000}"
device="${DEVICE:-cuda}"
job_name="${JOB_NAME:-act_${dataset_name}_h${chunk_size}_${steps}}"
wandb_enable="${WANDB_ENABLE:-false}"

require_positive_integer() {
  local name="$1"
  local value="$2"
  if [[ ! "${value}" =~ ^[1-9][0-9]*$ ]]; then
    echo "${name} must be a positive integer, got: ${value}" >&2
    exit 2
  fi
}

require_positive_integer "steps" "${steps}"
require_positive_integer "CHUNK_SIZE" "${chunk_size}"
require_positive_integer "N_ACTION_STEPS" "${n_action_steps}"
require_positive_integer "BATCH_SIZE" "${batch_size}"
require_positive_integer "SAVE_FREQ" "${save_freq}"

if (( chunk_size > 50 )); then
  echo "CHUNK_SIZE must be in [1, 50] for the Teleopit protocol, got: ${chunk_size}" >&2
  exit 2
fi
if (( n_action_steps > chunk_size )); then
  echo "N_ACTION_STEPS must not exceed CHUNK_SIZE" >&2
  exit 2
fi
if [[ ! -d "${dataset_root}" || ! -f "${dataset_root}/meta/info.json" ]]; then
  echo "LeRobot dataset not found at: ${dataset_root}" >&2
  exit 2
fi
if [[ -e "${output_dir}" ]]; then
  echo "Output already exists; choose a new directory: ${output_dir}" >&2
  exit 2
fi
echo "Training ACT policy"
echo "  dataset: ${dataset_root} (${dataset_repo_id})"
echo "  output: ${output_dir}"
echo "  steps: ${steps}, batch: ${batch_size}, horizon: ${chunk_size}"
echo "  backbone: ResNet18 (ImageNet IMAGENET1K_V1)"

uv run --extra dataset --extra train lerobot-train \
  --dataset.repo_id="${dataset_repo_id}" \
  --dataset.root="${dataset_root}" \
  --dataset.video_backend=pyav \
  --dataset.return_uint8=true \
  --policy.type=act \
  --policy.device="${device}" \
  --policy.vision_backbone=resnet18 \
  --policy.pretrained_backbone_weights=ResNet18_Weights.IMAGENET1K_V1 \
  --policy.chunk_size="${chunk_size}" \
  --policy.n_action_steps="${n_action_steps}" \
  --policy.push_to_hub=false \
  --output_dir="${output_dir}" \
  --job_name="${job_name}" \
  --batch_size="${batch_size}" \
  --steps="${steps}" \
  --num_workers=4 \
  --log_freq=100 \
  --env_eval_freq=0 \
  --save_checkpoint=true \
  --save_freq="${save_freq}" \
  --wandb.enable="${wandb_enable}"

uv run teleopit-act-manifest \
  --checkpoint "${output_dir}/checkpoints/last/pretrained_model" \
  --checkpoint-id "${job_name}-step-${steps}" \
  --dataset-repo-id "${dataset_repo_id}"
