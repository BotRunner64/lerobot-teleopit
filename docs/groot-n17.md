# GR00T N1.7 adapter

The host adapter targets the native GR00T N1.7 integration in LeRobot 0.6.0. Its default raw base
model is `nvidia/GR00T-N1.7-3B`; GR00T N1.5 configs and checkpoints are rejected.

## Dependencies

Install the dataset, training, GR00T, and development extras:

```bash
uv sync --extra dataset --extra train --extra groot --extra dev
```

The `groot` extra includes HTTPX SOCKS support because downloading the N1.7 base model must also
work in environments configured with an `ALL_PROXY=socks5...` proxy.

Model weights are not included in this repository. Training or first model construction may resolve
the configured base model through Hugging Face. A deployable host should have all referenced weights
available locally or in its cache before it is placed on an offline network.

## Teleopit contract

The converted dataset has one `640x480` RGB camera, a 68-dimensional state, a 50-dimensional action,
and one language task per frame. GR00T N1.7 pads state and action inputs to its 132-dimensional model
limits. The adapter keeps the existing network contract unchanged:

```text
observation: JPEG + float32[68] + task
response:    float32[T, 50], 1 <= T <= 50, 30 Hz
```

`embodiment_tag=new_embodiment` lets the official GR00T processor use statistics computed from the
Teleopit dataset. The saved LeRobot checkpoint must include `config.json`, model weights, and both
serialized processor pipelines. `teleopit-policy-manifest` verifies those files and the N1.7-specific
processor steps without loading the model.

## Fine-tuning entry point

GR00T keeps LeRobot's official training CLI because its model-specific options should not be forced
through the production ACT launcher. A minimal single-GPU integration run is:

```bash
uv run --extra dataset --extra train --extra groot lerobot-train \
  --dataset.repo_id=local/teleopit_v3 \
  --dataset.root=data/lerobot/teleopit_v3 \
  --dataset.video_backend=pyav \
  --dataset.return_uint8=true \
  --policy.type=groot \
  --policy.base_model_path=nvidia/GR00T-N1.7-3B \
  --policy.embodiment_tag=new_embodiment \
  --policy.chunk_size=40 \
  --policy.n_action_steps=40 \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --output_dir=outputs/train/groot_teleopit \
  --job_name=groot_teleopit \
  --batch_size=1 \
  --steps=10 \
  --save_checkpoint=true \
  --save_freq=10 \
  --wandb.enable=false
```

Ten steps verify integration only. The current five-episode dataset is too small to establish GR00T
policy quality. Increase steps and select trainable backbone components only after the complete
dataset, memory use, and saved processor statistics have been inspected.

## Serving

Attach a manifest after successful fine-tuning:

```bash
uv run teleopit-policy-manifest \
  --checkpoint /path/to/pretrained_model \
  --checkpoint-id groot-n17-teleopit \
  --dataset-repo-id local/teleopit_v3
```

Start the shared LeRobot backend:

```bash
uv run teleopit-policy-server \
  --backend lerobot \
  --checkpoint /path/to/pretrained_model \
  --device cuda
```

The adapter includes the request task in every inference batch, calls LeRobot's official GR00T
preprocessor/model/postprocessor sequence, and returns the complete postprocessed action chunk.
Unlike ACT, GR00T hand values are not clipped by the host adapter: an output outside the canonical
`[0, 1]` closure range is rejected so an embodiment or normalization mismatch cannot be hidden.
