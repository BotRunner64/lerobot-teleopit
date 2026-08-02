# Action Space 设计

[English](planar-relative-root-actions.md) | [中文](planar-relative-root-actions.zh-CN.md)

本项目在三个边界使用两种 action 表示：dataset 与网络使用易于检查和回放的 50D
canonical reference action；ACT 与 GR00T 实际学习 52D planar-relative model action。

```text
Teleopit raw reference
        │  episode-localize
        ▼
50D canonical action ── training processor ──► 52D model action
        ▲                                          │
        └──── source root pose reconstruction ─────┘
```

## Canonical observation

策略 observation 由一张 `640x480` RGB JPEG、task 和 `float32[43]` state 组成：

```text
[0:29]   G1 29D measured joint positions，rad
[29:41]  左右 LinkerHand O6 measured closure，[0, 1]
[41:43]  OpenNeck measured yaw/pitch，physical degrees
```

raw dataset 的 `observation.state` 是 68D；转换器只取前 29 个 joint position。O6 原始
readback 根据 `hand_calibration.json` 转换为 closure，OpenNeck 保持物理角度。

部署请求还携带 observation 时刻的 `source_reference_root_pose: float32[7]`。它不是模型
state，而是推理后重建 root action 的坐标锚点。

## 50D canonical action

LeRobot dataset、ReplayPolicy 输出和 ZeroMQ response 使用相同布局：

```text
[0:2]    local root XY
[2]      absolute root Z
[3:7]    local root quaternion，wxyz
[7:36]   G1 29D reference joint positions，rad
[36:48]  左右 LinkerHand O6 closure，[0, 1]
[48:50]  OpenNeck yaw/pitch，physical degrees
```

“local”取决于边界：dataset 中是 episode-local，部署 response 中是 session-local。Z 始终
使用共同 ground-aligned 坐标系中的绝对高度。

转换 dataset 时，以每条 episode 第一帧的 root XY 和 yaw 为 anchor：

```text
local_xy[k] = Rz(-anchor_yaw) * (world_xy[k] - anchor_xy)
local_q[k]  = inverse(q_yaw(anchor_yaw)) * world_q[k]
local_z[k]  = world_z[k]
```

因此不同起始位置和朝向的 episode 可以进入同一个局部坐标系，同时保留真实高度。joint、
hand 和 neck target 保持绝对目标，不转换为逐步 delta。

## 52D model action

训练 sample 从 frame `t` 开始。整个 action chunk 都使用 frame `t` 的同一个 source pose，
而不是相对前一帧计算 delta：

```text
delta_xy[t,k] = Rz(-yaw(q[t])) * (xy[t+k] - xy[t])
height[t,k]   = z[t+k]
delta_q[t,k]  = inverse(q[t]) * q[t+k]
```

`delta_q` 使用其旋转矩阵前两列编码为连续的 rotation 6D。模型 action 为：

```text
[0:2]    source-yaw-relative root XY
[2]      absolute root Z
[3:9]    source-relative root rotation 6D
[9:38]   G1 29D absolute joint targets
[38:50]  左右 O6 absolute closure targets
[50:52]  OpenNeck absolute yaw/pitch targets
```

chunk 第 0 帧的 XY 固定为 `[0,0]`，rotation 6D 固定为 identity
`[1,0,0,0,1,0]`；Z 仍是该帧的绝对高度。训练 processor 在 normalization 或 GR00T input
packing 之前完成转换，并使用所有未 padding 的 source/target pair 重新计算 52D action
statistics。50D dataset 和它的 metadata 不会被写回。

这种表示对平面平移和 yaw 旋转保持等变，同时保留由重力和地面定义的绝对高度。dataset 与
部署 session 必须使用相同的 ground-aligned Z 原点。

## 推理重建

每个 `get_action` request 都携带 observation 时刻的 source reference：

```text
source_reference_root_pose = [x, y, z, qw, qx, qy, qz]
```

主机将模型输出重建为 session-local canonical action：

```text
reference_xy[k] = source_xy + Rz(source_yaw) * delta_xy[k]
reference_z[k]  = predicted_absolute_height[k]
reference_q[k]  = source_q * gram_schmidt(rotation6d[k])
```

第 0 帧的 relative XY 和 rotation 会再次强制为 identity，因此第一帧 XY 与 quaternion
精确等于 request anchor。第 0 帧 Z 仍采用模型预测的绝对高度，不复制 anchor Z。

最终 response 是 `float32[T,50]`；52D model action 不会出现在网络协议中。每次 response
都只使用本次 request 的 anchor 独立重建，主机不缓存或聚合重叠 chunk。Teleopit onboard
负责决定何时替换当前计划。

## 必须保持的约束

- quaternion 一律使用归一化 `wxyz`；
- canonical hand closure 必须在 `[0,1]`；
- OpenNeck 使用物理角度，不使用舵机 raw value；
- dataset 与 response action 始终是 50D，model action 始终是 52D；
- `get_action` 必须携带 observation-time source reference root pose；
- action layout 或 hand calibration 变化必须同步修改 Teleopit client 和两个仓库的协议测试。

对应实现位于 `src/lerobot_teleopit/data/action_codec.py`、
`src/lerobot_teleopit/training/planar_root.py`、
`src/lerobot_teleopit/policy/adapter.py` 和
`src/lerobot_teleopit/server/messages.py`。
