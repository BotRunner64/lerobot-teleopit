# lerobot-teleopit

把 Teleopit 遥操录制转换成 LeRobot Dataset，训练 ACT / GR00T N1.7，并在主机工作站上
运行策略服务。

```text
Teleopit 录制 -> LeRobot Dataset -> ACT / GR00T -> Policy Server -> Teleopit Onboard
```

机器人上的实时控制仍由 [Teleopit](https://github.com/BotRunner64/Teleopit) 负责。本仓库只在
主机侧处理数据、训练模型和生成 action plan，不直接控制电机。

## 安装

需要 [uv](https://docs.astral.sh/uv/)。LeRobot 0.6.0 要求 Python 3.12 或更新版本。

```bash
git clone https://github.com/BotRunner64/lerobot-teleopit.git
cd lerobot-teleopit
```

根据要做的事情选择一组依赖：

```bash
# 转换数据，或运行 ReplayPolicy
uv sync --extra dataset

# 训练或部署 ACT
uv sync --extra dataset --extra train

# 训练或部署 GR00T N1.7
uv sync --extra dataset --extra train --extra groot
```

随后激活项目环境：

```bash
source .venv/bin/activate
```

参与开发时，在上面的命令末尾加上 `--extra dev`。项目当前固定使用 LeRobot 0.6.0。

## 快速开始

将一份 Teleopit 录制转换为 LeRobot Dataset：

```bash
python scripts/convert_dataset.py \
  --source data/raw/my_task \
  --output data/lerobot/my_task \
  --repo-id local/my_task
```

在第一张 GPU 上训练 ACT：

```bash
python scripts/train_policy.py \
  --policy act \
  --dataset-root data/lerobot/my_task \
  --devices 0
```

训练结束后，先用 ReplayPolicy 接通机器人侧，再换成生成的 checkpoint。完整命令和参数见
下面的文档。

## 文档

- [数据转换与训练](docs/training-entrypoint.md)：合并录制、转换数据、训练 ACT 或 GR00T。
- [部署策略](docs/deployment.md)：连接 Teleopit onboard，回放数据或运行训练好的策略。
- [Action Space](docs/planar-relative-root-actions.md)：模型输入输出和 root pose 坐标变换。

## 开发检查

```bash
uv run ruff check .
uv run pytest -q
```
