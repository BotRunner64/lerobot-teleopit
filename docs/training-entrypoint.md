# Dataset Conversion and Training

[English](training-entrypoint.md) | [中文](training-entrypoint.zh-CN.md)

This page starts with Teleopit teleoperation recordings and walks through data
conversion and policy training. Before you begin, install the dependencies for
the appropriate model by following the [README](../README.md#installation).

## Prepare recordings

The conversion script accepts a Teleopit v4 dataset with approximately the
following directory structure:

```text
data/raw/my_task/
├── schema.json
├── episodes.jsonl
├── data/episode_000000.h5
└── videos/d435i_rgb/episode_000000.mp4
```

For instructions on recording data, see Teleopit's
[teleoperation dataset documentation](https://BotRunner64.github.io/Teleopit/reference/resources/teleoperation-datasets).

### Merge multiple recording sessions (optional)

If the same task was recorded across multiple sessions, merge them before
conversion:

```bash
python scripts/merge_raw_datasets.py \
  --source data/raw/session_01 data/raw/session_02 \
  --output data/raw/my_task
```

Episodes in the merged dataset follow the order of the directories passed to
`--source`.

### Convert to a LeRobot Dataset

```bash
python scripts/convert_dataset.py \
  --source data/raw/my_task \
  --output data/lerobot/my_task \
  --repo-id local/my_task \
  --workers 4
```

For a local dataset, use `local/<name>` as the `--repo-id`. After conversion,
`data/lerobot/my_task` can be used directly for training or with ReplayPolicy.

## Train a policy

ACT and GR00T use the same training script. `--devices 0` selects the first
GPU; for multi-GPU training, use a list such as `--devices 0,1,2,3`.

### ACT

```bash
python scripts/train_policy.py \
  --policy act \
  --dataset-root data/lerobot/my_task \
  --devices 0
```

### GR00T N1.7

```bash
python scripts/train_policy.py \
  --policy groot \
  --dataset-root data/lerobot/my_task \
  --devices 0,1,2,3
```

By default, GR00T downloads `nvidia/GR00T-N1.7-3B` from Hugging Face. If the
weights are already available locally, add:

```bash
--policy-arg base_model_path=/models/GR00T-N1.7-3B
```

To verify the data, output path, and launch arguments before training, add
`--dry-run` to the training command. This prints the final configuration
without starting training.

## Common options

The default training scales for the two policies are:

| Policy | Steps | Batch / GPU | Gradient accumulation | Chunk | Save every |
| --- | ---: | ---: | ---: | ---: | ---: |
| ACT | 150,000 | 32 | 1 | 50 | 25,000 |
| GR00T N1.7 | 20,000 | 1 | 8 | 40 | 1,000 |

Override these values directly from the command line:

```bash
python scripts/train_policy.py \
  --policy act \
  --dataset-root data/lerobot/my_task \
  --devices 0,1 \
  --steps 50000 \
  --batch-size-per-device 16 \
  --gradient-accumulation-steps 2 \
  --save-every 5000 \
  --output-dir outputs/train/act_my_task
```

With multiple GPUs, the total batch size is the product of the per-GPU batch
size, the gradient accumulation count, and the number of GPUs. If no GPU is
available, use `--devices cpu` for a launch check, but not for practical
training.

Experiment logging supports `--logger wandb`, `--logger swanlab`, and
`--logger both`. Credentials are read from `WANDB_API_KEY` and
`SWANLAB_API_KEY`, respectively.

To view the remaining options, run:

```bash
python scripts/train_policy.py --help
```

## Find training outputs

If `--output-dir` is not specified, results are written to an automatically
named directory under `outputs/train/`. Deployment uses the following
subdirectory:

```text
checkpoints/last/pretrained_model/
```

Next, see [Policy Deployment](deployment.md). For the action representation
learned by the model, see [Action Space](planar-relative-root-actions.md).
