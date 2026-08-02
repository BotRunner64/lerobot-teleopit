# 训练

安装环境后，先把 Teleopit 录制转换为 LeRobot Dataset，再通过统一入口启动 ACT 或
GR00T N1.7。

## 1. 安装环境

ACT：

```bash
uv sync --extra dataset --extra train --extra dev
source .venv/bin/activate
```

GR00T N1.7 额外安装 `groot`：

```bash
uv sync --extra dataset --extra train --extra groot --extra dev
source .venv/bin/activate
```

项目固定使用 Python 3.12 和 LeRobot 0.6.0。模型权重不在仓库中，首次训练可能需要从
Hugging Face 或 torchvision 下载。GR00T 默认使用 `nvidia/GR00T-N1.7-3B`；N1.5
checkpoint 不受支持。

## 2. 处理数据

输入是 Teleopit 录制的 v4 dataset：

```text
data/raw/my_task/
├── schema.json
├── episodes.jsonl
├── data/episode_000000.h5
└── videos/d435i_rgb/episode_000000.mp4
```

录制方法见 Teleopit 的[遥操数据集文档](https://BotRunner64.github.io/Teleopit/zh-Hans/reference/resources/teleoperation-datasets)。

如果一次任务分成了多次录制，先按指定顺序合并：

```bash
python scripts/merge_raw_datasets.py \
  --source data/raw/session_01 data/raw/session_02 \
  --output data/raw/my_task
```

source 必须使用完全一致的 schema；输入顺序就是新的 episode 顺序。输出目录非空时，只有
确认可以替换后才传入 `--force`。

转换为 LeRobot Dataset v3：

```bash
python scripts/convert_dataset.py \
  --source data/raw/my_task \
  --output data/lerobot/my_task \
  --repo-id local/my_task \
  --workers 4
```

转换器会检查 schema、manifest、HDF5 dtype/shape、有限值、30 Hz 视频帧数、帧率和
`640x480` 分辨率。输出目录中会生成标准 LeRobot v3 数据以及
`teleopit_conversion.json` 转换报告。

模型使用 43D observation 和 50D canonical action；具体字段与 root pose 处理见
[Action Space 设计](planar-relative-root-actions.md)。

## 3. 启动训练

先增加 `--dry-run` 检查解析后的配置和完整 launch command：

```bash
python scripts/train_policy.py \
  --policy act \
  --dataset-root data/lerobot/my_task \
  --devices 0 \
  --dry-run
```

确认无误后去掉 `--dry-run`。ACT：

```bash
python scripts/train_policy.py \
  --policy act \
  --dataset-root data/lerobot/my_task \
  --devices 0
```

GR00T N1.7：

```bash
python scripts/train_policy.py \
  --policy groot \
  --dataset-root data/lerobot/my_task \
  --devices 0,1,2,3
```

默认配置：

| Policy | Steps | Batch / GPU | Accumulation | Chunk | Save every |
| --- | ---: | ---: | ---: | ---: | ---: |
| ACT | 150,000 | 32 | 1 | 50 | 25,000 |
| GR00T N1.7 | 20,000 | 1 | 8 | 40 | 1,000 |

`--devices` 必须显式指定 `cpu` 或 CUDA device 列表。多卡自动使用 Accelerate DDP，有效
global batch 为：

```text
batch per device × gradient accumulation × GPU 数量
```

常用覆盖参数：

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

模型专属字段通过可重复的 `--policy-arg NAME=VALUE` 传入，例如使用本地 GR00T 权重：

```bash
--policy-arg base_model_path=/models/GR00T-N1.7-3B
```

需要实验记录时使用 `--logger wandb`、`--logger swanlab` 或 `--logger both`，API key 分别
通过 `WANDB_API_KEY` 和 `SWANLAB_API_KEY` 提供。

## 4. 训练输出

默认输出位于 `outputs/train/<run-name>/`。正常训练要求该目录不存在。所有训练进程成功后，
统一入口会写入：

```text
<output-dir>/
├── teleopit_train_config.json
└── checkpoints/last/pretrained_model/
    └── policy_manifest.json
```

失败的训练不会创建 manifest。部署时使用 `checkpoints/last/pretrained_model`，见
[部署策略](deployment.md)。
