# Source-relative root actions

## Contract

The LeRobot dataset stores canonical actions as episode-local absolute reference poses. The learned
policy does not regress those root poses directly. For every sampled action chunk beginning at
frame `t`, the training processor uses one fixed source frame:

```text
delta_pose[t, k] = inverse(reference_pose[t]) * reference_pose[t + k]
```

This is chunk-wise relative: all `k` use `reference_pose[t]`. It is not a step-wise transform
against `reference_pose[t + k - 1]`. The model action is `float32[T,52]`:

```text
[0:3]    source-relative root translation
[3:9]    source-relative root rotation, first two columns of its rotation matrix
[9:38]   29 absolute joint targets
[38:50]  12 absolute hand-closure targets
[50:52]  2 absolute neck targets
```

The first root delta is projected to exact identity, whose 6D rotation is
`[1, 0, 0, 0, 1, 0]`. Using the continuous 6D representation avoids training directly across the
quaternion sign equivalence `q == -q`. The remaining 43 action fields stay as absolute targets.

Left-multiplying an entire trajectory by a rigid world transform leaves these root deltas
unchanged. The model therefore does not need the session-local origin or root anchor as an input.

## Training

The dataset converter keeps absolute episode-local actions so ReplayPolicy remains simple and
portable. The unified training worker exposes a 52D model action to LeRobot and inserts
`teleopit_source_relative_root_rot6d_v1` immediately before action normalization or GR00T input
packing. It derives 52D normalization statistics from all valid, unpadded source/target pairs and
installs those statistics in memory.

The processor step is serialized into the checkpoint and required by manifest validation. At
inference it sees no input action and is intentionally a no-op.

## Serving

Each Teleopit `get_action` request supplies the observation-time
`source_reference_root_pose = [x, y, z, qw, qx, qy, qz]` in the current session-local reference
frame. After postprocessing, the host reconstructs every predicted root pose:

```text
delta_rotation[k] = gram_schmidt(rotation6d[k])
reference_pose[k] = source_reference_root_pose * delta_pose[k]
```

The host converts the orthonormal rotation matrix to a quaternion before pose composition. The
response remains the existing canonical `float32[T,50]` plan with session-local absolute root
poses. Thus the model-facing representation can be rotation/translation invariant without
changing the network protocol or pushing delta integration into the onboard execution loop.

No action-chunk ensemble or inference-time RTC is applied. Each response is an independent plan
anchored to its own request; Teleopit decides when that response replaces the currently executing
plan.
