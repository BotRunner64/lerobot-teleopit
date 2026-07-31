# Unified training entry point

`python scripts/train_policy.py --policy <type>` 是唯一公共训练入口。启动器只维护所有
policy 共有的工作：数据与输出校验、设备选择、日志、resolved config、checkpoint
命名和 manifest 创建。模型差异是 `training/profiles.py` 中的数据默认值；只有上游训练
流程确实不同，才应增加定制代码。

## Setup

ACT 使用：

```bash
uv sync --extra dataset --extra train --extra dev
```

GR00T N1.7 再增加 `--extra groot`。模型权重不在仓库中；首次使用可能从 Hugging Face
或 torchvision 下载。

## Defaults

steps 和 save interval 都以 optimizer update 为单位：

| Policy | Steps | Micro-batch/device | Accumulation | Chunk | Checkpoint action steps | Save every |
|---|---:|---:|---:|---:|---:|---:|
| ACT | 150,000 | 32 | 1 | 50 | 3 | 25,000 |
| GR00T N1.7 | 20,000 | 1 | 8 | 40 | 40 | 1,000 |

ACT 默认使用 ImageNet 预训练 ResNet18。GR00T 的基础模型和 processor 约束见
[`groot-n17.md`](groot-n17.md)。

`chunk_size` 是训练得到的预测长度。checkpoint 中的 `n_action_steps` 是 LeRobot 原生
rollout 默认值，不是端侧执行长度；ACT 服务返回完整 `chunk_size`，GR00T 服务自动采用
checkpoint 与 processor 的最大有效 horizon，端侧用 `high_level_policy.replan_steps`
独立控制异步重规划步长。

## Stable interface

最小命令只需要 policy、数据集和设备：

```bash
python scripts/train_policy.py \
  --policy act \
  --dataset-root data/lerobot/teleopit_v4 \
  --devices 0
```

稳定的公共参数包括：

- `--dataset-root`：必须包含 `meta/info.json`；
- `--dataset-repo-id`：默认 `local/<dataset-directory>`；
- `--devices`：必须是 `cpu` 或显式 CUDA device 列表；
- `--steps`、`--batch-size-per-device`、`--gradient-accumulation-steps`；
- `--workers-per-device`、`--save-every`、`--seed`；
- `--chunk-size`、`--action-steps`；
- `--precision`、`--logger`、`--logger-mode`、`--project`；
- `--output-dir`、`--run-name`、`--dry-run`。

不常用的模型字段通过可重复的 `--policy-arg NAME=VALUE` 覆盖：

```bash
python scripts/train_policy.py \
  --policy act \
  --dataset-root data/lerobot/teleopit_v4 \
  --devices 0 \
  --policy-arg vision_backbone=resnet34
```

公共契约管理的字段（如 `type`、`device`、`chunk_size`、`n_action_steps` 和
`max_steps`）不能用 `--policy-arg` 绕过。

## Devices and batches

多张 CUDA 卡自动使用 Accelerate DDP，一张卡对应一个进程。有效 global batch 为：

```text
micro-batch per device × accumulation steps × number of devices
```

`--steps` 始终表示 optimizer updates；增加 GPU 会增加每个 update 和整个 run 处理的
样本数，启动器不会自动缩放学习率或减少 steps。

LeRobot 0.6 的训练循环没有所需的梯度累积语义，因此 worker 在 policy preprocessing
之前拆分每个 device 的有效 batch。所有 micro-batch 完成后只执行一次 gradient clip、
optimizer step、scheduler step 和日志/checkpoint step。DDP 包装、数据分片和 checkpoint
序列化仍由 LeRobot 负责。

训练固定关闭 evaluation，并使用全部 episode。`cpu` 只用于启动器冒烟，且必须使用
`--precision no`。

## Root-pose labels

转换后的数据集保存 episode-local absolute reference actions，便于 ReplayPolicy 直接
读取。训练 worker 在 normalization/GR00T packing 之前，动态将每个样本的 root action
变换为平面相对 XY、绝对 Z 和相对旋转：

```text
delta_xy[k] = Rz(-yaw(reference_q[0])) * (reference_xy[k] - reference_xy[0])
height[k]   = reference_z[k]
delta_q[k]  = inverse(reference_q[0]) * reference_q[k]
```

它同时按相同表示重新计算 action normalization statistics；原始数据集 metadata
不会被写回。模型动作是 52D：2D source-yaw-relative XY、1D absolute Z、6D relative
rotation（旋转矩阵前两列）和原有 43D absolute joint/hand/neck target。第 0 帧 XY 和
rotation 被固定为 identity，Z 保留绝对高度。该 processor 会随 checkpoint 序列化，推理
时 observation 没有 action，所以它是 no-op；serving adapter 使用请求 anchor 重建 XY
和 rotation，直接使用模型预测的绝对 Z，最终仍返回 canonical 50D response。

## Logging

`--logger` 支持：

- `none`：仅本地输出，默认值；
- `wandb`：LeRobot 原生 W&B；
- `swanlab`：SwanLab 的 W&B compatibility hook；
- `both`：同时写入 SwanLab 和 W&B。

API key 只通过 `SWANLAB_API_KEY` 或 `WANDB_API_KEY` 提供。`--logger-mode offline`
使所选 logger 离线。checkpoint artifact 默认不上传；`--log-checkpoints` 只适用于
`wandb` 或 `both`。

SwanLab 每个 tag 最多 20 个字符，因此 `swanlab` 和 `both` 会禁用 LeRobot 自动生成的
W&B tags；完整配置仍写入实验配置。

## Outputs

可用 `--dry-run` 在不创建输出的情况下检查最终命令。正常训练要求 output directory
不存在。所有 rank 成功后，父进程才额外写入：

```text
<output-dir>/
├── teleopit_train_config.json
└── checkpoints/last/pretrained_model/policy_manifest.json
```

失败的训练不会创建 manifest。策略服务只接受由统一训练入口完成、且带有 manifest
的最终 checkpoint。

## Adding a policy

新增 policy 的最小步骤：

1. 在 `training/profiles.py` 增加一个 profile；
2. 需要时增加 dependency extra；
3. 增加 dry-run 命令展开测试和 serving adapter 契约测试；
4. 只有不能复用现有 worker 时才增加 launcher 分支。

不使用 entry-point discovery、训练插件生命周期或每个模型一套 shell/CLI。
