# 数据转换与训练

[English](training-entrypoint.md) | [中文](training-entrypoint.zh-CN.md)

本页从 Teleopit 的遥操录制开始，依次完成数据转换和策略训练。开始前请先按
[README](../README.md#installation) 安装对应模型的依赖。

## 准备录制

转换脚本接收 Teleopit v4 dataset，目录大致如下：

```text
data/raw/my_task/
├── schema.json
├── episodes.jsonl
├── data/episode_000000.h5
└── videos/d435i_rgb/episode_000000.mp4
```

如何录制数据见 Teleopit 的
[遥操数据集文档](https://BotRunner64.github.io/Teleopit/zh-Hans/reference/resources/teleoperation-datasets)。

### 合并多次录制（可选）

如果同一个任务分成了几次录制，可以在转换前合并：

```bash
python scripts/merge_raw_datasets.py \
  --source data/raw/session_01 data/raw/session_02 \
  --output data/raw/my_task
```

合并后的 episode 会按照 `--source` 中的目录顺序排列。

### 转换成 LeRobot Dataset

```bash
python scripts/convert_dataset.py \
  --source data/raw/my_task \
  --output data/lerobot/my_task \
  --repo-id local/my_task \
  --workers 4
```

本地数据集的 `--repo-id` 使用 `local/<名字>` 即可。转换完成后，
`data/lerobot/my_task` 可以直接用于训练或 ReplayPolicy。

## 训练策略

ACT 和 GR00T 使用同一个训练脚本。`--devices 0` 表示第一张 GPU；多卡训练可以使用
`--devices 0,1,2,3` 这样的列表。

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

GR00T 默认从 Hugging Face 下载 `nvidia/GR00T-N1.7-3B`。如果权重已经在本地，增加：

```bash
--policy-arg base_model_path=/models/GR00T-N1.7-3B
```

想在训练前确认数据、输出路径和启动参数是否正确，可以给训练命令加上 `--dry-run`。这只会打印
最终配置，不会启动训练。

## 常用参数

下面是两种策略的默认训练规模：

| Policy | Steps | Batch / GPU | Gradient accumulation | Chunk | Save every |
| --- | ---: | ---: | ---: | ---: | ---: |
| ACT | 150,000 | 32 | 1 | 50 | 25,000 |
| GR00T N1.7 | 20,000 | 1 | 8 | 40 | 1,000 |

可以直接从命令行覆盖这些值：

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

多卡时，总 batch size 是每张卡的 batch、梯度累积次数和 GPU 数量的乘积。没有 GPU 时可用
`--devices cpu` 做启动检查，但不适合实际训练。

实验日志支持 `--logger wandb`、`--logger swanlab` 和 `--logger both`。登录信息分别从
`WANDB_API_KEY` 和 `SWANLAB_API_KEY` 读取。

其余参数可运行下面的命令查看：

```bash
python scripts/train_policy.py --help
```

## 找到训练结果

如果没有指定 `--output-dir`，结果会写入 `outputs/train/` 下自动命名的目录。部署时需要的
是其中的：

```text
checkpoints/last/pretrained_model/
```

下一步见[策略部署](deployment.zh-CN.md)。模型实际学习的 action 表示见
[Action Space](planar-relative-root-actions.zh-CN.md)。
