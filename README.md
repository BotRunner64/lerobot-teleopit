# lerobot-teleopit

Teleopit 的主机侧数据与策略服务。本仓库只负责：

- 合并并严格校验 Teleopit v4 HDF5/MP4 录制；
- 转换为 LeRobot Dataset v3 和 canonical 50D 动作；
- 通过统一入口训练 ACT 或 GR00T N1.7；
- 通过 msgpack/ZeroMQ 提供 ReplayPolicy 或 LeRobot checkpoint。

板载机器人运行时位于
`/home/wubingqian/project/my_project/Teleopit`。实时插值、限位、watchdog 和电机控制
仍由该仓库负责；本项目不依赖 Teleopit Python 包，也不发送电机命令。

## 安装

项目固定使用 Python 3.12 和 LeRobot 0.6.0。按实际工作流安装依赖：

```bash
# 数据转换、ReplayPolicy 和开发检查
uv sync --extra dataset --extra dev

# ACT 训练
uv sync --extra dataset --extra train --extra dev

# GR00T N1.7 训练或服务
uv sync --extra dataset --extra train --extra groot --extra dev
```

随后激活 `.venv`。所有公共入口都在 `scripts/`；`src/` 放实现以及仅由训练入口启动的
内部 worker module。

## 数据

多个 schema 完全一致的 raw 数据集可先合并。输入顺序就是新的 episode 顺序：

```bash
python scripts/merge_raw_datasets.py \
  --source data/raw/session_01 data/raw/session_02 \
  --output data/raw/merged
```

转换一个 raw 数据集：

```bash
python scripts/convert_dataset.py \
  --source /path/to/teleopit/raw \
  --output data/lerobot/teleopit_v4 \
  --repo-id local/teleopit_v4 \
  --workers 4
```

转换器严格校验 schema、manifest 和 HDF5，并在唯一一次输入视频解码中检查帧数、帧率和
分辨率。HDF5 预处理和视频解码使用 `--workers` 个线程，LeRobot 输出仍按 episode
顺序写入。输出非空时必须显式传入 `--force`。转换完成后直接写入
`teleopit_conversion.json`，不再重新加载或检查 LeRobot 输出。

## 训练

ACT 和 GR00T 共用一个入口：

```bash
python scripts/train_policy.py \
  --policy act \
  --dataset-root data/lerobot/teleopit_v4 \
  --devices 0

python scripts/train_policy.py \
  --policy groot \
  --dataset-root data/lerobot/teleopit_v4 \
  --devices 0,1,2,3
```

`--devices` 必须显式指定 `cpu` 或 CUDA device 列表。用 `--dry-run` 查看完整的
Accelerate/LeRobot 命令；模型专属高级参数通过可重复的
`--policy-arg NAME=VALUE` 传入。

训练成功后，入口会写入 resolved config，并在最终 checkpoint 中创建一次
`policy_manifest.json`。参数、默认值、分布式 batch 和日志语义见
[`docs/training-entrypoint.md`](docs/training-entrypoint.md)；GR00T 的模型约束见
[`docs/groot-n17.md`](docs/groot-n17.md)。

## 策略服务

先用 ReplayPolicy 验证转换、网络和板载调度链路：

```bash
python scripts/run_policy_server.py \
  --backend replay \
  --dataset-root data/lerobot/teleopit_v4 \
  --repo-id local/teleopit_v4 \
  --episode 0 \
  --chunk-size 15 \
  --bind tcp://127.0.0.1:5555
```

加载受支持的 ACT 或 GR00T checkpoint：

```bash
python scripts/run_policy_server.py \
  --backend lerobot \
  --checkpoint /path/to/pretrained_model \
  --device cuda \
  --bind tcp://127.0.0.1:5555
```

ACT 自动返回完整的 checkpoint `chunk_size`；GR00T 自动采用 checkpoint 与 processor
共同支持的最大有效 horizon。异步 Teleopit 客户端在当前计划继续以 30 Hz 执行时，每
`replan_steps` 提交一次新 observation；任意时刻最多有一个主机请求在途。

服务不再做 overlapping action-chunk ensemble，也不再实现 GR00T RTC。每次成功响应
都是由当前 observation 独立预测并重建出的完整新计划；何时替换计划、执行多少步完全由
Teleopit 的异步 receding-horizon 调度决定。

现场问题需要保留服务输入输出时，可增加：

```bash
--record-dir outputs/policy-recordings
```

每次运行会创建独立目录，保存原始 JPEG、canonical state、最终响应 action 和
`events.jsonl`。该数据包含现场画面，应按敏感实验数据处理。

## 固定契约

raw v4 数据中的 `observation.state` 仍是 68D，但模型只接收 43D canonical state：

```text
[0:29]   G1 29D joint positions, rad
[29:41]  left/right LinkerHand O6 measured closure, [0, 1]
[41:43]  OpenNeck measured yaw/pitch, physical degrees
```

训练数据持久化的 canonical action、ReplayPolicy 输出和网络响应都是
`float32[T,50]` reference pose：

```text
[0:3]    episode/session-local root xyz
[3:7]    episode/session-local root quaternion, wxyz
[7:36]   G1 29D reference joint positions, rad
[36:48]  left/right LinkerHand O6 closure, [0, 1]
[48:50]  OpenNeck yaw/pitch, physical degrees
```

训练 processor 会把每个 action chunk 的 root pose 转换成相对于该 chunk 第 0 帧的
source-yaw-relative XY、absolute Z 和 relative rotation；chunk 内所有帧都使用同一个
source frame，不是逐步 delta。ACT/GR00T 实际预测 52D model action：2D relative XY、
1D absolute Z、6D relative rotation 和 43D absolute joint/hand/neck target。推理请求仍
携带 observation 时刻的 `source_reference_root_pose`；主机使用它重建 XY 和 rotation，
直接采用模型预测的 Z，最后仍发送 canonical 50D response 给 Teleopit。详见
[`docs/planar-relative-root-actions.md`](docs/planar-relative-root-actions.md)。

`get_action` observation 包含一张 `640x480` JPEG、29D body joint positions、12D dex
readback、2D neck readback、7D source reference root pose 和 task。服务只公开
`ping`、`describe`、`reset`、`get_action`，默认绑定 localhost，不提供远程 `kill`。
网络消息结构由当前服务端、板载客户端和协议测试共同定义；字段变化必须同步修改
`/home/wubingqian/project/my_project/Teleopit/teleopit/high_level_policy/`。

策略适配器的最小职责边界见
[`docs/policy-adapters.md`](docs/policy-adapters.md)。

## 检查

```bash
uv run ruff check .
uv run pytest -q
```
