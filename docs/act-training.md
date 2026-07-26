# ACT training

Teleopit training has one public interface:
`python scripts/train_policy.py --policy <type>`. Training parameters are named command-line
options; positional arguments and training environment variables are not supported.

## Setup

Install the dataset, training, and development dependencies:

```bash
uv sync --extra dataset --extra train --extra dev
source .venv/bin/activate
```

The training extra includes LeRobot, Accelerate, W&B, and SwanLab. Tracking is disabled by default,
so installing the extra does not create or upload an experiment log.

## Launch examples

Single GPU, using CUDA device 0:

```bash
python scripts/train_policy.py \
  --policy act \
  --dataset-root data/lerobot/teleopit_v3 \
  --devices 0 \
  --steps 150000 \
  --batch-size-per-device 32
```

Four-GPU DDP training with SwanLab:

```bash
python scripts/train_policy.py \
  --policy act \
  --dataset-root data/lerobot/teleopit_v3 \
  --devices 0,1,2,3 \
  --steps 150000 \
  --batch-size-per-device 32 \
  --logger swanlab \
  --project teleopit-act
```

Inspect the fully resolved configuration and Accelerate command without creating an output:

```bash
python scripts/train_policy.py \
  --policy act \
  --dataset-root data/lerobot/teleopit_v3 \
  --devices 0,1 \
  --dry-run
```

CPU is intended for launcher smoke tests, not production ACT training:

```bash
python scripts/train_policy.py \
  --policy act \
  --dataset-root data/lerobot/teleopit_v3 \
  --devices cpu \
  --steps 2
```

## Stable options

Dataset and output:

- `--dataset-root` is required and must contain `meta/info.json`.
- `--dataset-repo-id` defaults to `local/<dataset-directory>` and must use the
  `<owner>/<dataset>` form.
- `--run-name` defaults to `act_<dataset>_h<chunk-size>_<steps>`.
- `--output-dir` defaults to `outputs/train/<run-name>` and must not already exist.

Training:

- `--steps` defaults to 150,000 optimizer updates.
- `--batch-size-per-device` is the micro-batch and defaults to 32.
- `--gradient-accumulation-steps` defaults to 1.
- `--workers-per-device` defaults to 4 DataLoader workers in every rank.
- `--save-every` defaults to 25,000 updates.
- `--precision` is one of `no`, `fp16`, or `bf16`; it defaults to `no`.
- `--seed` defaults to 1000.

ACT policy:

- `--chunk-size` defaults to 50 and is restricted to the protocol range 1 through 50.
- `--action-steps` defaults to 3 and cannot exceed `--chunk-size`. It is serialized as LeRobot's
  native rollout default, but deployment requires an independent `--execution-horizon` and may
  override it without retraining.
- The `vision_backbone` profile field defaults to `resnet18`.
- The `pretrained_backbone_weights` profile field defaults to
  `ResNet18_Weights.IMAGENET1K_V1`.

Run `python scripts/train_policy.py --help` for the complete interface. ACT backbone overrides use
the same model-specific escape hatch as other policies, for example:

```bash
python scripts/train_policy.py \
  --policy act \
  --dataset-root data/lerobot/teleopit_v3 \
  --devices 0 \
  --policy-arg vision_backbone=resnet34
```

## Distributed semantics

`--devices` is required and accepts `cpu` or an explicit comma-separated CUDA device list. Multiple
CUDA devices select DDP automatically.

The launcher prints micro-batch × accumulation × world size before starting:

```text
global batch = micro-batch per device x accumulation steps x number of devices
```

`--steps` remains the number of optimizer updates. Increasing the GPU count therefore increases the
number of samples processed per update and across the complete run. The launcher does not
automatically rescale the learning rate or reduce the number of updates.

LeRobot Accelerate owns model wrapping, gradient synchronization, DataLoader sharding, and rank-aware
checkpointing. The launcher waits for every rank to exit successfully, then the parent process writes
`teleopit_train_config.json` and creates `policy_manifest.json` exactly once. A failed distributed run
does not create a manifest.

## Experiment logging

Choose one logger with `--logger`:

- `none`: local console and output files only; this is the default.
- `wandb`: native LeRobot W&B logging.
- `swanlab`: SwanLab's W&B compatibility hook, with W&B upload disabled.
- `both`: upload the same metrics to SwanLab and W&B.

Use `--logger-mode offline` to keep the selected logger offline. Authentication belongs in
`SWANLAB_API_KEY` or `WANDB_API_KEY`; credentials are never accepted as launcher arguments or written
to the resolved configuration.

Model artifact upload is disabled by default because local checkpoints are already complete. Pass
`--log-checkpoints` to enable W&B artifact upload; this is accepted only with `--logger wandb` or
`--logger both`.

Only global rank zero initializes a logger. SwanLab is connected before LeRobot calls `wandb.init`,
so the upstream training loop and metric names remain unchanged.

LeRobot's generated W&B tags are disabled for `swanlab` and `both` because SwanLab limits each tag
to 20 characters while LeRobot permits 64. The full dataset ID and all other resolved settings are
still recorded in the experiment configuration. Native `wandb` logging keeps the generated tags.

## Outputs

After successful training, the output contains the normal LeRobot checkpoints plus:

```text
<output-dir>/
├── teleopit_train_config.json
└── checkpoints/last/pretrained_model/policy_manifest.json
```

The resolved launcher configuration records the selected devices, world size, micro-batch,
accumulation count, and effective global batch size. The deployable checkpoint contract remains
`[T, 50]` actions at 30 Hz and is unchanged by the launcher or logger choice.
