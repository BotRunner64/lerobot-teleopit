# 部署策略

策略服务运行在主机工作站；Teleopit 运行在机器人 onboard 计算机。两个项目使用独立环境，
只通过 ZeroMQ/msgpack 通信。

部署顺序是：先用 ReplayPolicy 验证完整链路，再加载训练得到的 checkpoint。

## 1. 验证 ReplayPolicy

安装数据与服务依赖：

```bash
uv sync --extra dataset --extra dev
source .venv/bin/activate
```

回放一条转换后的 episode：

```bash
python scripts/run_policy_server.py \
  --backend replay \
  --dataset-root data/lerobot/my_task \
  --repo-id local/my_task \
  --episode 0 \
  --start-frame 0 \
  --chunk-size 15 \
  --bind tcp://127.0.0.1:5555
```

ReplayPolicy 按顺序返回 dataset 中的 canonical action。`--chunk-size` 必须在 1 到 50
之间；episode 最后一段可以更短，耗尽后由 onboard 发起新的 `reset`。

主机与 onboard 分离时，将 `--bind` 改为主机的机器人网地址，或使用
`tcp://0.0.0.0:5555`。该服务没有认证和加密，只应在可信局域网内开放端口。

## 2. 部署 checkpoint

ACT 环境：

```bash
uv sync --extra dataset --extra train --extra dev
```

GR00T N1.7 环境：

```bash
uv sync --extra dataset --extra train --extra groot --extra dev
```

加载[训练](training-entrypoint.md)生成的最终 checkpoint：

```bash
python scripts/run_policy_server.py \
  --backend lerobot \
  --checkpoint /path/to/checkpoints/last/pretrained_model \
  --device cuda \
  --bind tcp://0.0.0.0:5555
```

checkpoint 必须包含 `config.json`、`model.safetensors`、pre/postprocessor 配置和
`policy_manifest.json`。服务会在加载权重前检查 LeRobot 版本、policy 类型、输入输出维度、
horizon 和 processor。请求 CUDA 但 CUDA 不可用时会直接失败，不会回退到 CPU。

ACT 返回完整的 checkpoint `chunk_size`。GR00T 使用 checkpoint 与 processor 共同支持的
最大有效 horizon。两者最终都返回相同的 canonical `float32[T,50]` action。

## 3. 启动 Teleopit onboard

在 Teleopit 自己的环境中运行：

```bash
python scripts/run/run_high_level_policy_sim2real.py \
  controller.policy_path=ckpt/track_g1_neck_o6.onnx \
  high_level_policy.endpoint=tcp://HOST_IP:5555 \
  high_level_policy.task="pick up the object" \
  real_robot.network_interface=eth0
```

真机依赖、硬件初始化、安全范围、遥控器操作和 watchdog 行为见 Teleopit 的
[onboard 部署教程](https://BotRunner64.github.io/Teleopit/zh-Hans/tutorials/high-level-policy-sim2real)。

Teleopit 会在当前 30 Hz action plan 继续执行时异步请求下一份计划，同一时间最多一个请求
在途。每个 learned-policy response 都从该次 observation 的 source reference pose 独立
重建；主机不聚合重叠 chunk。何时替换计划、执行多少步、50 Hz 插值和安全限制均由
onboard 侧负责。

observation、action layout 和 root pose 重建见
[Action Space 设计](planar-relative-root-actions.md)。

## 保存诊断数据

需要排查现场问题时，在任一 server 命令后增加：

```bash
--record-dir outputs/policy-recordings
```

每次运行会创建独立目录，保存原始 JPEG、43D canonical state、source root pose、最终
50D response 和 `events.jsonl`。写盘在后台进行，不阻塞策略推理。记录中包含现场画面和
机器人状态，应按敏感实验数据处理。
