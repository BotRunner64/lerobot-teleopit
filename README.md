# lerobot-teleopit

Teleopit 的主机侧数据与策略服务。本仓库只负责：

- 合并并严格校验 Teleopit v3 HDF5/MP4 录制；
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
  --output data/lerobot/teleopit_v3 \
  --repo-id local/teleopit_v3 \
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
  --dataset-root data/lerobot/teleopit_v3 \
  --devices 0

python scripts/train_policy.py \
  --policy groot \
  --dataset-root data/lerobot/teleopit_v3 \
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
  --dataset-root data/lerobot/teleopit_v3 \
  --repo-id local/teleopit_v3 \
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
  --act-temporal-ensemble-coeff 0.01 \
  --bind tcp://127.0.0.1:5555
```

ACT 自动返回完整的 checkpoint `chunk_size`；GR00T 自动采用 checkpoint 与 processor
共同支持的最大有效 horizon。异步 Teleopit 客户端在当前计划继续以 30 Hz 执行时，每
`replan_steps` 提交一次新 observation；任意时刻最多有一个主机请求在途。

ACT 默认缓存重叠的完整模型预测，并使用请求中回显的板载单调时间戳做 temporal
aggregation；默认系数是 `0.01`，仅在对照诊断时使用
`--no-act-temporal-ensemble`。设计和时间对齐语义见
[`docs/temporal-chunk-aggregation.md`](docs/temporal-chunk-aggregation.md)。

GR00T N1.7 可为 absolute-action checkpoint 显式启用 inference-time RTC：

```bash
--groot-rtc-execution-horizon 8
```

RTC 缓存模型空间 chunk，并使用同一个板载时间戳契约对齐 overlap，无需修改 Teleopit
协议。启用条件、延迟估计以及 `replan_steps`/`execution_horizon` 调参见
[`docs/groot-rtc.md`](docs/groot-rtc.md)。

现场问题需要保留服务输入输出时，可增加：

```bash
--record-dir outputs/policy-recordings
```

每次运行会创建独立目录，保存原始 JPEG、canonical state、最终响应 action 和
`events.jsonl`。该数据包含现场画面，应按敏感实验数据处理。

## 固定契约

canonical action 为 `float32[50]`：

```text
[0:3]    episode/session-local root x/y + absolute z
[3:7]    local root quaternion, wxyz
[7:36]   G1 29D reference joint positions, rad
[36:48]  left/right LinkerHand O6 closure, [0, 1]
[48:50]  OpenNeck yaw/pitch, physical degrees
```

observation 为一张 `640x480` JPEG、`float32[68]` state 和 task。服务只公开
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
