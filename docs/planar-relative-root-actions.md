# Action Space Design

[English](planar-relative-root-actions.md) | [中文](planar-relative-root-actions.zh-CN.md)

This project uses two action representations across three boundaries. The
dataset and network use an easily inspected and replayed 50D canonical
reference action, while ACT and GR00T learn a 52D planar-relative model action.

```text
Teleopit raw reference
        │  episode-localize
        ▼
50D canonical action ── training processor ──► 52D model action
        ▲                                          │
        └──── source root pose reconstruction ─────┘
```

## Canonical observation

A policy observation consists of one `640x480` RGB JPEG, a task, and a
`float32[43]` state:

```text
[0:29]   G1 29D measured joint positions, rad
[29:41]  Left and right LinkerHand O6 measured closure, [0, 1]
[41:43]  OpenNeck measured yaw/pitch, physical degrees
```

The raw dataset's `observation.state` is 68D; the converter takes only the
first 29 joint positions. Raw O6 readback is converted to closure using
`hand_calibration.json`, while OpenNeck remains in physical angles.

A deployment request also carries the observation-time
`source_reference_root_pose: float32[7]`. It is not part of the model state;
it is the coordinate anchor used to reconstruct root actions after inference.

## 50D canonical action

The LeRobot dataset, ReplayPolicy output, and ZeroMQ response use the same
layout:

```text
[0:2]    Local root XY
[2]      Absolute root Z
[3:7]    Local root quaternion, wxyz
[7:36]   G1 29D reference joint positions, rad
[36:48]  Left and right LinkerHand O6 closure, [0, 1]
[48:50]  OpenNeck yaw/pitch, physical degrees
```

The meaning of "local" depends on the boundary: it is episode-local in the
dataset and session-local in a deployment response. Z always represents
absolute height in a shared, ground-aligned frame.

During dataset conversion, the root XY and yaw of the first frame in each
episode define the anchor:

```text
local_xy[k] = Rz(-anchor_yaw) * (world_xy[k] - anchor_xy)
local_q[k]  = inverse(q_yaw(anchor_yaw)) * world_q[k]
local_z[k]  = world_z[k]
```

Episodes with different initial positions and headings can therefore share a
local coordinate frame while retaining their true heights. Joint, hand, and
neck targets remain absolute targets and are not converted to stepwise deltas.

## 52D model action

A training sample starts at frame `t`. The entire action chunk uses the same
source pose from frame `t`, rather than computing deltas relative to the
previous frame:

```text
delta_xy[t,k] = Rz(-yaw(q[t])) * (xy[t+k] - xy[t])
height[t,k]   = z[t+k]
delta_q[t,k]  = inverse(q[t]) * q[t+k]
```

`delta_q` is encoded as continuous rotation 6D using the first two columns of
its rotation matrix. The model action is:

```text
[0:2]    Source-yaw-relative root XY
[2]      Absolute root Z
[3:9]    Source-relative root rotation 6D
[9:38]   G1 29D absolute joint targets
[38:50]  Left and right O6 absolute closure targets
[50:52]  OpenNeck absolute yaw/pitch targets
```

For frame 0 of the chunk, XY is fixed to `[0,0]` and rotation 6D is fixed to
the identity `[1,0,0,0,1,0]`; Z remains the absolute height of that frame. The
training processor performs this conversion before normalization or GR00T
input packing and recalculates 52D action statistics from all unpadded
source/target pairs. The 50D dataset and its metadata are not rewritten.

This representation is equivariant to planar translation and yaw rotation
while retaining the absolute height defined by gravity and the ground. The
dataset and deployment session must use the same ground-aligned Z origin.

## Inference reconstruction

Every `get_action` request carries the observation-time source reference:

```text
source_reference_root_pose = [x, y, z, qw, qx, qy, qz]
```

The host reconstructs model output into a session-local canonical action:

```text
reference_xy[k] = source_xy + Rz(source_yaw) * delta_xy[k]
reference_z[k]  = predicted_absolute_height[k]
reference_q[k]  = source_q * gram_schmidt(rotation6d[k])
```

The relative XY and rotation of frame 0 are forced to the identity again, so
its XY and quaternion exactly match the request anchor. Frame 0 Z still uses
the model's predicted absolute height; it does not copy the anchor Z.

The final response is `float32[T,50]`; the 52D model action never appears in
the network protocol. Each response is reconstructed independently using only
the anchor from its request. The host neither caches nor aggregates overlapping
chunks. Teleopit onboard decides when to replace the current plan.

## Required invariants

- Quaternions always use normalized `wxyz`.
- Canonical hand closure must remain in `[0,1]`.
- OpenNeck uses physical angles, not raw servo values.
- Dataset and response actions are always 50D; model actions are always 52D.
- `get_action` must carry the observation-time source reference root pose.
- Any action-layout or hand-calibration change must be applied to the Teleopit
  client and the protocol tests in both repositories.

The corresponding implementations are in
`src/lerobot_teleopit/data/action_codec.py`,
`src/lerobot_teleopit/training/planar_root.py`,
`src/lerobot_teleopit/policy/adapter.py`, and
`src/lerobot_teleopit/server/messages.py`.
