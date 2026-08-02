# lerobot-teleopit

Teleopit 的主机侧 LeRobot 工具链，用于处理遥操数据、训练 ACT / GR00T N1.7，并通过
ZeroMQ 向机器人部署策略。

```text
Teleopit 录制 -> LeRobot Dataset -> ACT / GR00T -> Policy Server -> Teleopit Onboard
```

本仓库提供：

- Teleopit v4 HDF5/MP4 到 LeRobot Dataset v3 的合并与转换；
- ACT 和 GR00T N1.7 的统一训练入口；
- ReplayPolicy 和 LeRobot checkpoint 的策略服务。

机器人控制运行时位于 [Teleopit](https://github.com/BotRunner64/Teleopit)。插值、限速、
watchdog、motion tracker 和电机控制均由 onboard 侧负责；本仓库只返回 reference action
plan，不依赖 Teleopit Python 包，也不直接控制硬件。

项目使用 Python 3.12 和 LeRobot 0.6.0。

## 文档

- [训练](docs/training-entrypoint.md)：合并与转换录制，启动 ACT / GR00T 训练。
- [部署策略](docs/deployment.md)：先用 ReplayPolicy 验证链路，再部署训练好的 checkpoint。
- [Action Space 设计](docs/planar-relative-root-actions.md)：observation、canonical action、
  model action 及 root pose 变换。
