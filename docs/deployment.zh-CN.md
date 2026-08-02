# 策略部署

[English](deployment.md) | [中文](deployment.zh-CN.md)

策略服务运行在主机工作站，机器人端运行 Teleopit。两边通过 ZeroMQ 连接，不需要共享
Python 环境。

建议先回放一条 dataset，确认网络连接和机器人侧执行链路正常，再加载训练好的模型。开始前请先按
[README](../README.md#installation) 安装对应依赖。

## 1. 启动 ReplayPolicy

ReplayPolicy 不运行模型，而是依次发送 dataset 中已经记录好的 action。它适合用来检查从
主机到机器人的整条链路。

```bash
python scripts/run_policy_server.py \
  --backend replay \
  --dataset-root data/lerobot/my_task \
  --repo-id local/my_task \
  --episode 0 \
  --start-frame 0 \
  --chunk-size 15 \
  --bind tcp://0.0.0.0:5555
```

`--episode` 和 `--start-frame` 决定从哪里开始回放，`--chunk-size` 决定每次响应发送多少帧。
如果客户端也在本机，可以把 `--bind` 改成 `tcp://127.0.0.1:5555`。

## 2. 连接 Teleopit onboard

进入机器人端的 Teleopit 仓库和它自己的环境，启动 high-level policy runtime：

```bash
python scripts/run/run_high_level_policy_sim2real.py \
  controller.policy_path=ckpt/track_g1_neck_o6.onnx \
  high_level_policy.endpoint=tcp://HOST_IP:5555 \
  high_level_policy.task="pick up the object" \
  real_robot.network_interface=eth0
```

把 `HOST_IP` 换成主机工作站在机器人网络中的 IP。真机启动、安全检查和遥控器操作见
Teleopit 的[机器人端部署教程](https://BotRunner64.github.io/Teleopit/zh-Hans/tutorials/high-level-policy-sim2real)。

这里使用的服务没有登录鉴权；`0.0.0.0` 只应绑定在机器人使用的局域网，不要将端口暴露到
公网。

## 3. 换成训练好的策略

ReplayPolicy 可以正常执行后，停止回放服务，加载训练生成的 `pretrained_model` 目录：

```bash
python scripts/run_policy_server.py \
  --backend lerobot \
  --checkpoint outputs/train/act_my_task/checkpoints/last/pretrained_model \
  --device cuda \
  --bind tcp://0.0.0.0:5555
```

`--checkpoint` 要指向 `pretrained_model` 本身，而不是它上面的 `last` 目录。ACT 和 GR00T
使用同一个命令；GR00T 环境需要安装 `groot` extra。

Teleopit 会一边执行当前 action plan，一边异步请求下一份计划。重规划频率和计划切换由
onboard 配置控制，主机端不需要额外设置。坐标系和 action 字段见
[Action Space](planar-relative-root-actions.zh-CN.md)。

## 记录一次请求

如果需要检查模型实际收到和返回了什么，在 server 命令末尾增加：

```bash
--record-dir outputs/policy-recordings
```

服务会为本次运行创建一个新目录，其中包含相机帧、state、root pose、返回的 action 和
`events.jsonl`。
