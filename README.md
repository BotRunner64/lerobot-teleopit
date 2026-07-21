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

500 步集成冒烟可直接运行：

```bash
bash scripts/train_act_smoke.sh \
  data/lerobot/teleopit_v3 \
  outputs/train/act_smoke_500 \
  500
```

脚本使用 LeRobot 官方 ACT、processor 和 checkpoint writer，配置为 `chunk_size=15`、`n_action_steps=3`，训练完成后自动生成 `policy_manifest.json`。500 步仅验证集成，不代表策略质量或泛化能力。

已有 ACT checkpoint 可单独附加 manifest：

```bash
uv run teleopit-act-manifest \
  --checkpoint outputs/train/act_smoke_500/checkpoints/last/pretrained_model \
  --checkpoint-id act-smoke-step-500 \
  --dataset-repo-id local/teleopit_v3
```

启动 ACT 服务：

```bash
uv run teleopit-policy-server \
  --backend act \
  --checkpoint outputs/train/act_smoke_500/checkpoints/last/pretrained_model \
  --device cuda \
  --temporal-ensemble-coeff 0.01 \
  --bind tcp://127.0.0.1:5555
```

ACT 服务默认缓存最近的重叠预测，并按照请求携带的板载单调时间戳进行 temporal
aggregation。它兼容 `high_level_policy.replan_steps=3`，不改变 Teleopit 网络协议；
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
