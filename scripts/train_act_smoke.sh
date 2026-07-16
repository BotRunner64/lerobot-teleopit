#!/usr/bin/env bash
set -euo pipefail

dataset_root="${1:-data/lerobot/teleopit_v3}"
output_dir="${2:-outputs/train/act_smoke_500}"
steps="${3:-500}"
dataset_repo_id="${DATASET_REPO_ID:-local/teleopit_v3}"

uv run --extra dataset --extra train lerobot-train \
  --dataset.repo_id="${dataset_repo_id}" \
  --dataset.root="${dataset_root}" \
  --dataset.video_backend=pyav \
  --dataset.return_uint8=true \
  --policy.type=act \
  --policy.device=cuda \
  --policy.pretrained_backbone_weights=null \
  --policy.chunk_size=15 \
  --policy.n_action_steps=3 \
  --policy.push_to_hub=false \
  --output_dir="${output_dir}" \
  --job_name="act_smoke_${steps}" \
  --batch_size=8 \
  --steps="${steps}" \
  --num_workers=4 \
  --log_freq=100 \
  --save_checkpoint=true \
  --save_freq="${steps}" \
  --env_eval_freq=0 \
  --eval_steps=0 \
  --wandb.enable=false

uv run teleopit-act-manifest \
  --checkpoint "${output_dir}/checkpoints/last/pretrained_model" \
  --checkpoint-id "act-smoke-step-${steps}" \
  --dataset-repo-id "${dataset_repo_id}"
