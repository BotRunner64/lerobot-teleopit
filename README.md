# lerobot-teleopit

Teleopit 的主机侧 LeRobot 数据与策略服务。这个仓库负责：

- 严格校验 Teleopit v3 HDF5/MP4 录制并直接转换为 LeRobot Dataset v3；
- 将 36D 身体、12D LinkerHand O6 和 2D OpenNeck 动作编码为 canonical 50D 动作；
- 通过 msgpack/ZeroMQ 协议提供 ReplayPolicy 和受支持的 LeRobot checkpoint。

它不依赖 Teleopit Python 包，也不发送电机命令。实时插值、限位、watchdog 和底层控制仍属于 Teleopit。

## 环境

要求 Python 3.12，LeRobot 固定为 0.6.0。

```bash
uv sync --extra dataset --extra dev
```

训练依赖单独安装：

```bash
uv sync --extra dataset --extra train --extra dev
```

GR00T N1.7 还需要模型专用依赖：

```bash
uv sync --extra dataset --extra train --extra groot --extra dev
```

先激活项目虚拟环境；所有功能入口都直接从 `scripts/` 运行，`src/` 只提供可复用实现：

```bash
source .venv/bin/activate
```

## 合并 raw 数据

多个 Teleopit v3 raw 数据集可以先合并为一个连续编号的数据集：

```bash
python scripts/merge_raw_datasets.py \
  --source data/raw/session_01 data/raw/session_02 \
  --output data/raw/merged
```

也可以重复传入 `--source`。输入顺序决定输出 episode 顺序；例如第二个数据集的
`episode_000000` 会接在第一个数据集的最后一个 episode 后面。合并器要求所有
`schema.json` 完全一致，只复制 manifest 已提交的 HDF5 和 MP4，不修改源数据或
episode 内部内容。非空输出目录需要显式传入 `--force`，且复制和重载校验全部成功后
才会替换原输出。

## 转换数据

```bash
python scripts/convert_dataset.py \
  --source /home/wubingqian/project/my_project/Teleopit/data/recordings/sim2real_hdf5 \
  --output data/lerobot/teleopit_v3 \
  --repo-id local/teleopit_v3
```

转换器会在创建输出前完整预检源 schema、manifest、每个 HDF5 和每帧 MP4。它不会补帧、裁剪、重复或丢弃坏数据。输出非空时必须显式传 `--force`。

当前源数据的实测结果是 5 个 episode、4,396 帧；转换后已通过 canonical 动作全量往返和 LeRobot 公共读取接口逐帧重载。报告位于：

```text
data/lerobot/teleopit_v3/teleopit_conversion.json
```

可再次执行独立结构检查：

```bash
python scripts/validate_dataset.py \
  --dataset-root data/lerobot/teleopit_v3 \
  --repo-id local/teleopit_v3
```

## ReplayPolicy 服务

```bash
python scripts/run_policy_server.py \
  --dataset-root data/lerobot/teleopit_v3 \
  --repo-id local/teleopit_v3 \
  --episode 0 \
  --chunk-size 15 \
  --bind tcp://127.0.0.1:5555
```

服务只提供 `ping`、`describe`、`reset` 和 `get_action`，默认仅绑定 localhost，没有远程 `kill`。`reset` 建立唯一活动 session；`get_action` 要求该 session 内严格递增的 sequence id。

## 统一训练入口

ACT 和 GR00T N1.7 使用同一个训练入口；policy profile 提供各模型的稳定默认值，公共的
数据集、设备、日志、checkpoint 和 manifest 流程只维护一份：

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

用 `--dry-run` 可以只查看完整的 Accelerate/LeRobot 命令。模型专属高级参数统一通过
可重复的 `--policy-arg NAME=VALUE` 传入。入口设计、默认值和新增 policy 的步骤见
[`docs/training-entrypoint.md`](docs/training-entrypoint.md)。

## ACT 训练与服务

正式训练默认使用 ImageNet 预训练 ResNet18、50 帧（1.67 秒）动作 horizon、
全部 episode。训练入口只接受命名参数，必须显式指定数据集：

```bash
python scripts/train_policy.py \
  --policy act \
  --dataset-root data/lerobot/teleopit_v3 \
  --devices 0
```

默认训练 150,000 steps，每 25,000 steps 保存一次 checkpoint，并在全部训练进程成功后
自动生成一次 `policy_manifest.json`。首次运行会由 torchvision 下载 ImageNet ResNet18
权重。四卡 DDP 和 SwanLab logging 示例：

```bash
python scripts/train_policy.py \
  --policy act \
  --dataset-root data/lerobot/teleopit_v3 \
  --devices 0,1,2,3 \
  --batch-size-per-device 32 \
  --logger swanlab \
  --project teleopit-act
```

`--batch-size-per-device` 是每个训练进程的 micro-batch size；有效 global batch 还会乘以
`--gradient-accumulation-steps` 和设备数量，启动器会在训练前打印完整乘式。数据集 repo id
根据目录名自动记录为 `local/<dataset-directory>`。
`--devices` 必须按本次实际资源显式选择 GPU，也支持用于冒烟检查的 `cpu`；设备数量不属于
policy profile。

训练参数不再从环境变量或位置参数读取。`--logger` 支持 `none`、`wandb`、`swanlab`
和 `both`，默认 `none`；API key 仍通过对应服务的环境变量提供。正式部署支持的
`--chunk-size` 范围为 1 到 50，默认 50；修改 horizon 后必须重新训练。完整参数、
分布式语义和日志说明见
[`docs/act-training.md`](docs/act-training.md)。

已有受支持的 LeRobot checkpoint 可单独附加 manifest；policy 类型从 `config.json`
自动识别：

```bash
python scripts/create_policy_manifest.py \
  --checkpoint outputs/train/act_pick_and_place_cup_h50_150000/checkpoints/last/pretrained_model \
  --checkpoint-id act-pick-and-place-h50-step-150000 \
  --dataset-repo-id local/pick_and_place_cup
```

启动 ACT 服务：

```bash
python scripts/run_policy_server.py \
  --backend lerobot \
  --checkpoint outputs/train/act_pick_and_place_cup_h50_150000/checkpoints/last/pretrained_model \
  --device cuda \
  --execution-horizon 15 \
  --bind tcp://127.0.0.1:5555
```

服务使用严格的 chunk 同步推理。`chunk_size` 是训练后不可随意改变的模型预测长度；
`--execution-horizon` 是必填的部署参数，服务只返回预测中的这个前缀。Teleopit 完整执行
这段 30 Hz action 后才提交下一份观测。任意时刻只存在一个请求和一个执行中的 chunk，
不做重叠预测、时间戳跳帧或 temporal ensemble。ACT 的执行长度不得超过 checkpoint
`chunk_size`；GR00T 还不得超过 processor 中的有效 action horizon。该参数不会修改
checkpoint 或 manifest 中保存的原始 `n_action_steps`。ACT 的 `chunk_size` 默认是
50；建议从 15 帧开始验证。

ACT 输出头是无界线性的，因此适配器会记录并将 12 个 LinkerHand closure 投影到 canonical `[0,1]`。它不会裁剪根、关节或 OpenNeck 值；硬件限位与 watchdog 仍由 Teleopit 执行。非有限值、错误签名、近零四元数或 manifest/checkpoint 不匹配都会直接拒绝。

### 现场诊断录制

为了复现真机上“动作执行一段时间后保持不动”的问题，可以给同一个服务命令增加：

```bash
  --record-dir outputs/policy-recordings
```

录制默认关闭；启用后，每次启动会在该目录下新建一个 `run-*` 目录，并在日志中打印其
完整路径。每次 `reset` 对应一个 session，逐个 `get_action` 保存：

- 请求中的原始 JPEG 字节、canonical `float32[68]` state 和板载单调时间戳；
- 经过 adapter 并裁到运行时 `execution_horizon` 后、实际放进响应的 canonical
  `float32[T,50]` action chunk；
- 服务端接收时间、推理耗时、请求序号、错误和用于快速判断 chunk 是否趋于静止的统计量。

索引位于 `events.jsonl`，具体数组位于各 session 的 `requests/*.npz`。录制不增加或修改
任何网络字段，磁盘写入由有界后台队列完成；如果磁盘跟不上，会在日志及最终
`server_stop` 事件中报告丢弃数量。结束实验时用 `Ctrl-C` 正常停止服务，待日志出现
`Policy diagnostic recording closed` 后，把整个 `run-*` 目录保留下来。文件包含现场相机
画面和机器人状态，应按敏感实验数据处理。

该录制能确认“服务器收到了什么、最终返回了什么”；它不能单独证明板载端实际接受或执行
了哪一帧。如果录制中的 action 持续变化而机器人不动，排查重点应转向 Teleopit 的调度、
限位或 watchdog。

## GR00T N1.7

当前 `groot` adapter 只接受 LeRobot 0.6.0 的 GR00T N1.7 checkpoint；默认基础模型是
`nvidia/GR00T-N1.7-3B`，N1.5 会被拒绝。Teleopit 的 68D state 和 50D action
由 N1.7 的 132D 上限自动 padding。统一训练入口会在微调成功后自动生成 manifest：

```bash
python scripts/train_policy.py \
  --policy groot \
  --dataset-root data/lerobot/teleopit_v3 \
  --devices 0 \
  --steps 10 \
  --save-every 10
```

上面是单卡集成冒烟；GR00T profile 的正式默认值是每卡 micro-batch 1、梯度累积 8 次、
20,000 optimizer updates，每 1,000 updates 保存一次，且不做 eval。global batch 按官方
语义等于 `1 × 8 × GPU 数`：4 卡为 32，8 卡为 64。训练成功后入口会自动生成 manifest，
不需要再手动执行 manifest 命令。上面这次冒烟可直接启动：

```bash
python scripts/run_policy_server.py \
  --backend lerobot \
  --checkpoint outputs/train/groot_teleopit_v3_h40_10/checkpoints/last/pretrained_model \
  --device cuda \
  --execution-horizon 40 \
  --bind tcp://127.0.0.1:5555
```

对已有的外部 checkpoint，仍可单独执行
`python scripts/create_policy_manifest.py`。

GR00T adapter 会把请求中的 `task` 交给官方 N1.7 preprocessor，并严格拒绝超出
canonical hand `[0,1]` 域的输出。依赖、微调约束和 artifact 要求见
[`docs/groot-n17.md`](docs/groot-n17.md)。

canonical action 为 `float32[50]`：

```text
[0:3]    episode/session-local root x/y + absolute z
[3:7]    local root quaternion, wxyz
[7:36]   G1 29D reference joint positions, rad
[36:48]  left/right LinkerHand O6 closure, [0, 1]
[48:50]  OpenNeck yaw/pitch, physical degrees
```

LinkerHand O6 标定位于 `src/lerobot_teleopit/hand_calibration.json`。网络消息结构由当前代码和协议测试直接定义；活跃开发期间，主机端与 Teleopit 端需要同步修改。

## 开发检查

Policy adapter 的职责、扩展规则和刻意保持简单的边界见
[`docs/policy-adapters.md`](docs/policy-adapters.md)。

```bash
uv run ruff check scripts src tests
uv run pytest -q
```

当前实现边界：数据转换、协议、ReplayPolicy、ACT 和 GR00T N1.7 checkpoint adapter
已完成；Teleopit 侧异步 client/scheduler 尚未接入。本仓库任务不会自动修改 Teleopit
或执行真机控制。
