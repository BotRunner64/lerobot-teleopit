# lerobot-teleopit

Teleopit 的主机侧 LeRobot 数据与策略服务。这个仓库负责：

- 严格校验 Teleopit v3 HDF5/MP4 录制并直接转换为 LeRobot Dataset v3；
- 将 36D 身体、12D LinkerHand O6 和 2D OpenNeck 动作编码为 canonical 50D 动作；
- 通过 msgpack/ZeroMQ 协议提供 ReplayPolicy。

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

## 转换数据

```bash
uv run teleopit-convert \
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
uv run teleopit-validate \
  --dataset-root data/lerobot/teleopit_v3 \
  --repo-id local/teleopit_v3
```

## ReplayPolicy 服务

```bash
uv run teleopit-policy-server \
  --dataset-root data/lerobot/teleopit_v3 \
  --repo-id local/teleopit_v3 \
  --episode 0 \
  --chunk-size 15 \
  --bind tcp://127.0.0.1:5555
```

服务只提供 `ping`、`describe`、`reset` 和 `get_action`，默认仅绑定 localhost，没有远程 `kill`。`reset` 建立唯一活动 session；`get_action` 要求该 session 内严格递增的 sequence id。

## ACT 训练与服务

正式训练默认使用 ImageNet 预训练 ResNet18、50 帧（1.67 秒）动作 horizon、
全部 episode。训练入口只接受命名参数，必须显式指定数据集：

```bash
bash scripts/train_act.sh \
  --dataset-root data/lerobot/teleopit_v3 \
  --devices 0
```

默认训练 150,000 steps，每 25,000 steps 保存一次 checkpoint，并在全部训练进程成功后
自动生成一次 `policy_manifest.json`。首次运行会由 torchvision 下载 ImageNet ResNet18
权重。四卡 DDP 和 SwanLab logging 示例：

```bash
bash scripts/train_act.sh \
  --dataset-root data/lerobot/teleopit_v3 \
  --devices 0,1,2,3 \
  --batch-size-per-device 8 \
  --logger swanlab \
  --project teleopit-act
```

`--batch-size-per-device` 是每个训练进程的 batch size；启动器会打印乘以设备数量后的
global batch。数据集 repo id 根据目录名自动记录为 `local/<dataset-directory>`。
`--devices` 要求显式填写 GPU 编号，也支持用于冒烟检查的 `cpu`。

训练参数不再从环境变量或位置参数读取。`--logger` 支持 `none`、`wandb`、`swanlab`
和 `both`，默认 `none`；API key 仍通过对应服务的环境变量提供。正式部署支持的
`--chunk-size` 范围为 1 到 50，默认 50；修改 horizon 后必须重新训练。完整参数、
分布式语义和日志说明见
[`docs/act-training.md`](docs/act-training.md)。

已有 ACT checkpoint 可单独附加 manifest：

```bash
uv run teleopit-act-manifest \
  --checkpoint outputs/train/act_pick_and_place_cup_h50_150000/checkpoints/last/pretrained_model \
  --checkpoint-id act-pick-and-place-h50-step-150000 \
  --dataset-repo-id local/pick_and_place_cup
```

启动 ACT 服务：

```bash
uv run teleopit-policy-server \
  --backend act \
  --checkpoint outputs/train/act_pick_and_place_cup_h50_150000/checkpoints/last/pretrained_model \
  --device cuda \
  --temporal-ensemble-coeff 0.01 \
  --bind tcp://127.0.0.1:5555
```

ACT 服务默认缓存最近的重叠预测，并按照请求携带的板载单调时间戳进行 temporal
aggregation。它兼容 `high_level_policy.replan_steps=3`；主机和 Teleopit 的协议上限均为
50 帧，因此 50 帧 horizon 不会改变消息字段或调度方式。相比旧的 15 帧上限，这需要同步
升级两端代码。
`--no-temporal-ensemble` 仅用于对照诊断。设计与参数说明见
[`docs/temporal-chunk-aggregation.md`](docs/temporal-chunk-aggregation.md)。

ACT 输出头是无界线性的，因此适配器会记录并将 12 个 LinkerHand closure 投影到 canonical `[0,1]`。它不会裁剪根、关节或 OpenNeck 值；硬件限位与 watchdog 仍由 Teleopit 执行。非有限值、错误签名、近零四元数或 manifest/checkpoint 不匹配都会直接拒绝。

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

```bash
uv run ruff check src tests
uv run pytest -q
```

当前实现边界：数据转换、协议、ReplayPolicy 和 ACT checkpoint 适配已完成；Teleopit 侧异步 client/scheduler 尚未接入。本仓库任务不会自动修改 Teleopit 或执行真机控制。
