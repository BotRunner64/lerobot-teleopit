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

数据集和网络契约保持不变：

```text
observation: JPEG + float32[68] + task
response:    float32[T, 50], 1 <= T <= 40, 30 Hz
```

N1.7 processor 将 68D state 和 50D action padding 到模型的 132D 上限，并使用
`embodiment_tag=new_embodiment` 读取 Teleopit 数据集统计。adapter 把每次请求中的
`task` 交给官方 processor。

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
  --dataset-root data/lerobot/teleopit_v3 \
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

GR00T N1.7 的 inference-time RTC 可显式启用，无需重新训练或修改板载协议：

```bash
python scripts/run_policy_server.py \
  --backend lerobot \
  --checkpoint /path/to/pretrained_model \
  --device cuda \
  --groot-rtc-execution-horizon 8
```

RTC 当前要求 checkpoint 使用 `use_relative_actions=false`；统一训练 profile 已显式固定
该值。主机会缓存 postprocessor 前的模型空间 chunk，通过请求携带的板载单调时间戳截取
未执行 overlap，并用最近成功推理延迟估计 `inference_delay`。缓存随 session reset
清空。原理、限制以及 `replan_steps`/`execution_horizon` 调参方法见
[`groot-rtc.md`](groot-rtc.md)。
