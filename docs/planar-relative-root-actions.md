# Planar-relative root actions with absolute height

## Contract

The LeRobot dataset stores canonical actions as episode-local absolute reference poses. For every
sampled action chunk beginning at frame `t`, the training processor uses one fixed source pose and
encodes translation as:

```text
delta_xy[t, k] = Rz(-yaw(reference_q[t]))
                 * (reference_xy[t + k] - reference_xy[t])
height[t, k]   = reference_z[t + k]
```

Root rotation remains relative to the full source quaternion:

```text
delta_q[t, k] = inverse(reference_q[t]) * reference_q[t + k]
```

This is chunk-wise: all `k` use the source at `t`, rather than the preceding frame. The model action
is `float32[T,52]`:

```text
[0:2]    source-yaw-relative root XY translation
[2]      episode/session-local absolute root height
[3:9]    source-relative root rotation, first two columns of its rotation matrix
[9:38]   29 absolute joint targets
[38:50]  12 absolute hand-closure targets
[50:52]  2 absolute neck targets
```

The first planar delta is projected to zero and its relative rotation to exact identity
`[1, 0, 0, 0, 1, 0]`. Its height is not projected: it remains the canonical absolute height at the
source frame. The remaining 43 action fields stay as absolute targets.

The representation is equivariant to the physically relevant planar `SE(2)` symmetry: translating
or yaw-rotating an episode does not change its XY or rotation deltas. Height is deliberately not
translation-invariant because gravity and the ground plane give it an absolute physical meaning.
The dataset and deployment session must therefore use the same ground-aligned z origin.

## Training

The dataset converter keeps absolute episode-local actions so ReplayPolicy remains simple and
portable. The unified training worker exposes a 52D model action to LeRobot and inserts
`teleopit_planar_relative_xy_absolute_z_rot6d_v1` immediately before action normalization or GR00T
input packing. It derives normalization statistics from all valid, unpadded source/target pairs and
installs those statistics in memory.

The processor step is serialized into the checkpoint and required by manifest validation. At
inference it sees no input action and is intentionally a no-op. Checkpoints using any other root
representation are rejected.

## Serving

Each Teleopit `get_action` request continues to supply the observation-time
`source_reference_root_pose = [x, y, z, qw, qx, qy, qz]`. After postprocessing, the host reconstructs
every predicted root pose:

```text
reference_xy[k] = source_xy + Rz(source_yaw) * delta_xy[k]
reference_z[k]  = absolute_height[k]
reference_q[k]  = source_q * gram_schmidt(rotation6d[k])
```

The request anchor's z is intentionally not used to reconstruct predicted height. The response
remains the existing canonical `float32[T,50]` plan with session-local absolute root poses, so this
model-facing change does not alter the ZeroMQ protocol or the onboard Teleopit runtime.

No action-chunk ensemble or inference-time RTC is applied. Each response is an independent plan
anchored to its own request for XY and rotation; Teleopit decides when that response replaces the
currently executing plan.
