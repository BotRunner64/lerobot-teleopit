# GR00T N1.7 adapter

The host adapter targets the native GR00T N1.7 integration in LeRobot 0.6.0. Its default raw base
model is `nvidia/GR00T-N1.7-3B`; GR00T N1.5 configs and checkpoints are rejected.

## Dependencies

Install the dataset, training, GR00T, and development extras:

```bash
uv sync --extra dataset --extra train --extra groot --extra dev
source .venv/bin/activate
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

GR00T uses the same public launcher as ACT. A minimal single-GPU integration run is:

```bash
teleopit-train \
  --policy groot \
  --dataset-root data/lerobot/teleopit_v3 \
  --devices 0 \
  --steps 10 \
  --save-every 10
```

Ten steps verify integration only. The current five-episode dataset is too small to establish GR00T
policy quality. The profile defaults to 10,000 steps, batch size 1, a 40-step native N1.7 horizon,
and checkpoints every 1,000 steps. Inspect the exact LeRobot command without downloading weights:

```bash
teleopit-train \
  --policy groot \
  --dataset-root data/lerobot/teleopit_v3 \
  --dry-run
```

Advanced model fields do not expand the stable common CLI. Override them explicitly when needed:

```bash
teleopit-train \
  --policy groot \
  --dataset-root data/lerobot/teleopit_v3 \
  --policy-arg base_model_path=/models/GR00T-N1.7-3B \
  --policy-arg tune_top_llm_layers=2
```

The launcher still delegates model construction, preprocessing, optimization, DDP, and checkpoint
serialization to LeRobot. After every successful run it writes the resolved Teleopit config and one
validated policy manifest into the final checkpoint.

## Serving

The unified training entry creates the manifest automatically. Attach one manually only for an
external checkpoint:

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
