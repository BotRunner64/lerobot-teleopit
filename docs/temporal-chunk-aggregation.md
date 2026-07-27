# Temporal ACT chunk aggregation

## Problem

The production ACT checkpoint predicts a 50-frame action chunk at 30 Hz. Teleopit requests a fresh
chunk every few source frames while the previous plan is still executing. Independent predictions
are not constrained to agree exactly for the same future timestamp, so replacing an active plan can
create a discontinuity even when each individual chunk is smooth.

LeRobot includes `ACTTemporalEnsembler`, but it assumes a new prediction at every environment step.
This deployment intentionally runs host inference less often and returns a complete chunk over the
network. Calling LeRobot's `predict_action_chunk()` also bypasses its `select_action()` temporal
ensembler.

## Host-side design

Temporal aggregation belongs to the ACT adapter on the host:

1. Keep recent raw ACT chunks within the current session.
2. Align old and new predictions using the echoed onboard monotonic observation timestamps and the
   30 Hz action rate.
3. Interpolate old predictions when request timing is not an exact source-frame multiple.
4. For every timestamp in the new chunk, combine all predictions that cover it using ACT's
   exponential weighting convention. The default coefficient is `0.01`, with older predictions
   receiving slightly more weight.
5. Average scalar/vector fields linearly; align quaternion signs, take their weighted sum, and
   normalize.
6. Clear all cached predictions on policy `reset`.

Aggregation runs on and returns the full trained prediction horizon, so the onboard scheduler keeps
the complete fallback plan while a newer request is in flight.

## Runtime configuration

ACT aggregation is enabled by default:

```bash
python scripts/run_policy_server.py \
  --backend lerobot \
  --checkpoint /path/to/pretrained_model \
  --device cuda \
  --act-temporal-ensemble-coeff 0.01
```

Use `--no-act-temporal-ensemble` only for comparison or diagnosis.

The onboard `high_level_policy.replan_steps` controls request cadence independently of the
checkpoint's serialized `n_action_steps` and full host prediction horizon.

## Cross-repository contract

No network field changes are required. The service continues to return:

```text
source_onboard_monotonic_timestamp_ns: int64
action_fps: 30
actions: float32[T, 50], 1 <= T <= 50
```

Teleopit must schedule actions against the echoed source timestamp, continue the active plan while a
single request is in flight, and replace it when the newer timestamp-aligned response arrives.
