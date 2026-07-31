# GR00T N1.7

本项目只支持 LeRobot 0.6.0 的原生 GR00T N1.7 集成，默认基础模型为
`nvidia/GR00T-N1.7-3B`。N1.5 config 和 checkpoint 会被拒绝。

## Dependencies

```bash
uv sync --extra dataset --extra train --extra groot --extra dev
```

`groot` extra 包含 HTTPX SOCKS 支持，供配置了 `ALL_PROXY=socks5...` 的环境下载模型。
权重不随仓库发布；离线部署前必须把所有引用权重放到本地或缓存中。

## Teleopit mapping

模型与网络边界为：

```text
observation: JPEG + float32[43] canonical state + task
anchor:      float32[7] source reference root pose（仅用于主机端重建）
response:    float32[T, 50], 1 <= T <= 40, 30 Hz
```

43D state 是 29D body joint positions、12D dex measured closure 和 2D neck measured
yaw/pitch。N1.7 processor 将 43D state 和 52D model action padding 到模型的 132D
上限，并使用 `embodiment_tag=new_embodiment` 读取 Teleopit 数据集统计。adapter 把每次
请求中的 `task` 交给官方 processor。

训练前置 processor 会把 chunk 内 root pose 统一表示为相对第 0 帧的平面 XY、绝对 Z 和
相对旋转；
其中旋转使用 rotation matrix 前两列组成的 6D 表示。GR00T 预测后，adapter 将其还原为
quaternion，并使用请求中的 source reference root pose 重建 session-local reference
pose，最终响应仍是 50D。`use_relative_actions=false` 仍用于关闭 GR00T 自带的逐步
joint-relative 机制，它不关闭 Teleopit 的 chunk-source root 表示。

checkpoint 必须包含：

```text
config.json
model.safetensors
policy_preprocessor.json
policy_postprocessor.json
policy_manifest.json
```

manifest 校验会在加载权重前检查 N1.7 版本、维度、horizon、processor steps 和所引用的
processor state files。

## Fine-tuning

GR00T 使用统一训练入口：

```bash
python scripts/train_policy.py \
  --policy groot \
  --dataset-root data/lerobot/teleopit_v4 \
  --devices 0,1,2,3
```

profile 默认值为每卡 micro-batch 1、梯度累积 8、20,000 optimizer updates、每
1,000 updates 保存、40 帧 horizon，并关闭 evaluation。优化器字段保持 N1.7 recipe：
AdamW `1e-4`、weight decay `1e-5`、gradient norm clip `1.0`、cosine decay 和 5%
warmup。

模型专属字段用 `--policy-arg` 覆盖，例如：

```bash
--policy-arg base_model_path=/models/GR00T-N1.7-3B
```

公共 CLI、global batch、日志和输出语义见
[`training-entrypoint.md`](training-entrypoint.md)。

## Serving

统一训练入口会自动创建 manifest。训练完成后启动共享的 LeRobot backend：

```bash
python scripts/run_policy_server.py \
  --backend lerobot \
  --checkpoint /path/to/pretrained_model \
  --device cuda
```

服务自动取 checkpoint `chunk_size`、`n_action_steps`、processor `action_horizon` 和
`valid_action_horizon` 的最小值作为有效预测 horizon。GR00T 输出的 hand closure
不在主机端裁剪；任何超出 canonical `[0, 1]` 的值都会被拒绝，以免隐藏 embodiment
或 normalization 错误。

服务没有 RTC 或 overlap aggregation；每个请求只产生一个独立的新 chunk。
