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
serialized processor pipelines. `python scripts/create_policy_manifest.py` verifies those files and
the N1.7-specific processor steps without loading the model.

## Fine-tuning entry point

GR00T uses the same public launcher as ACT. A minimal single-GPU integration run is:

```bash
python scripts/train_policy.py \
  --policy groot \
  --dataset-root data/lerobot/teleopit_v3 \
  --devices 0 \
  --steps 10 \
  --save-every 10
```

Ten steps verify integration only. The production profile defaults to 20,000 optimizer updates,
micro-batch 1 per device, 8-way gradient accumulation, a 40-step native N1.7 horizon, and checkpoints
every 1,000 updates. Evaluation is disabled and all episodes remain in the training set. Device
selection stays a required runtime argument. Four GPUs give effective global batch 32; eight GPUs
give global batch 64, matching the standard
`per-device batch × accumulation × world size` semantics.

The optimizer defaults remain the N1.7 recipe: AdamW at `1e-4`, weight decay `1e-5`, gradient norm
clip `1.0`, and cosine decay with 5% warmup (1,000 warmup updates in the 20,000-update run).

Inspect the exact LeRobot command without downloading weights:

```bash
python scripts/train_policy.py \
  --policy groot \
  --dataset-root data/lerobot/teleopit_v3 \
  --devices 0,1,2,3 \
  --dry-run
```

For eight GPUs, select all eight explicitly. Add `--gradient-accumulation-steps 4` only when the goal
is to hold effective global batch at 32 instead of scaling it to 64:

```bash
python scripts/train_policy.py \
  --policy groot \
  --dataset-root data/lerobot/teleopit_v3 \
  --devices 0,1,2,3,4,5,6,7 \
  --gradient-accumulation-steps 4
```

Advanced model fields do not expand the stable common CLI. Override them explicitly when needed:

```bash
python scripts/train_policy.py \
  --policy groot \
  --dataset-root data/lerobot/teleopit_v3 \
  --devices 0,1,2,3 \
  --policy-arg base_model_path=/models/GR00T-N1.7-3B \
  --policy-arg tune_top_llm_layers=2
```

The worker splits each effective per-device batch before GR00T preprocessing, runs the eight
micro-batches sequentially, and then performs one gradient clip, optimizer update, and scheduler
update. Thus `--steps 20000`, `--save-every 1000`, and `policy.max_steps=20000` all use the same
optimizer-update unit. Model construction, DDP, and checkpoint serialization remain LeRobot-owned.
After every successful run the launcher writes the resolved Teleopit config and one validated policy
manifest into the final checkpoint.

## Serving

The unified training entry creates the manifest automatically. Attach one manually only for an
external checkpoint:

```bash
python scripts/create_policy_manifest.py \
  --checkpoint /path/to/pretrained_model \
  --checkpoint-id groot-n17-teleopit \
  --dataset-repo-id local/teleopit_v3
```

Start the shared LeRobot backend:

```bash
python scripts/run_policy_server.py \
  --backend lerobot \
  --checkpoint /path/to/pretrained_model \
  --device cuda \
  --execution-horizon 40
```

The adapter includes the request task in every inference batch, calls LeRobot's official GR00T
preprocessor/model/postprocessor sequence, and returns the requested leading action prefix. The
deployment horizon is required explicitly and may not exceed the minimum of the checkpoint
`chunk_size` and the processor's `action_horizon` and `valid_action_horizon`; the default N1.7
configuration uses all 40 native frames. Unlike ACT, GR00T hand values are not clipped by the host
adapter: an output outside the canonical `[0, 1]` closure range is rejected so an embodiment or
normalization mismatch cannot be hidden.
