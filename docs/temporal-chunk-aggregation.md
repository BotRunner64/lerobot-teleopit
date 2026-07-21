# Temporal ACT chunk aggregation

## Problem

The production ACT checkpoint predicts a 50-frame action chunk at 30 Hz. Teleopit normally
requests a fresh chunk every three source frames. A fresh prediction is not
constrained to agree exactly with the previous prediction for the same future
time, so replacing the old chunk can create a discontinuity even when each
individual chunk is smooth.

LeRobot includes `ACTTemporalEnsembler`, and HumDex uses the same ACT inference
idea, but both implementations assume a new prediction at every environment
step. This deployment intentionally runs host inference less often and returns a
complete chunk over the network. Calling LeRobot's `predict_action_chunk()` also
bypasses its `select_action()` temporal ensembler.

## Host-side design

Temporal aggregation belongs to the learned-policy adapter on the host:

1. Keep recent raw ACT chunks within the current session.
2. Use the echoed onboard monotonic observation timestamps and the 30 Hz action
   rate to align every old chunk with the new chunk.
3. Interpolate an old chunk when request timing is not an exact multiple of one
   source frame.
4. For each timestamp in the new chunk, combine every prediction that covers
   that timestamp using ACT's exponential weighting convention. The default
   coefficient is `0.01`, where older predictions receive slightly more weight.
5. Average scalar/vector fields linearly. Align quaternion signs, compute their
   weighted sum, and normalize it. Quaternion interpolation follows the same
   shortest-representation rule.
6. Reset all cached predictions on policy `reset`.

The buffer is bounded by the checkpoint horizon. Chunks that no longer cover
the current observation timestamp are discarded.

## Runtime configuration

Host ACT serving enables aggregation by default:

```bash
uv run teleopit-policy-server \
  --backend lerobot \
  --checkpoint /path/to/pretrained_model \
  --device cuda \
  --act-temporal-ensemble-coeff 0.01
```

Use `--no-act-temporal-ensemble` only for comparison or diagnosis.

`high_level_policy.replan_steps` remains the onboard request stride. It does not
need to equal LeRobot's serialized `n_action_steps` because this service returns
complete chunks through `predict_action_chunk()`; `n_action_steps` is not used
to schedule this adapter.

## Teleopit compatibility

The protocol limit is 50 frames in both repositories. The message fields and
scheduler semantics are unchanged; only the allowed dynamic first dimension was
increased from 15 to 50. The service returns:

```text
source_onboard_monotonic_timestamp_ns: int64
action_fps: 30
actions: float32[T, 50], 1 <= T <= 50
```

The production ACT checkpoint returns `T = 50`.

The onboard scheduler continues to compensate for inference/network latency,
interpolate the returned 30 Hz chunk to its 50 Hz loop, apply safety projection,
and rate-limit outputs. Aggregation changes only the values inside the host
response.
