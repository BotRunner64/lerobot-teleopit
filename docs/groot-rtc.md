# GR00T N1.7 inference-time RTC

## Scope

Teleopit already runs an asynchronous receding-horizon loop: the onboard
runtime continues the active 30 Hz plan while one host request is in flight,
and every response is scheduled against its echoed onboard monotonic source
timestamp. GR00T RTC therefore remains entirely on the host. It does not add a
LeRobot dependency to the onboard repository and does not change the ZeroMQ
protocol.

RTC is opt-in and currently supports checkpoints with
`use_relative_actions=false`. Native GR00T N1.7 disables its overlap prefix for
relative-action checkpoints because a cached model-space action is anchored to
the preceding observation state. Supporting that mode requires re-anchoring
the cached absolute actions before normalizing them against the new state.

## Host behavior

For every successful GR00T response, the runtime:

1. retains the raw model-space chunk before the postprocessor;
2. associates it with the request's
   `onboard_monotonic_timestamp_ns`;
3. uses the next request timestamp to locate the unexecuted portion, including
   linear interpolation for a fractional 30 Hz frame offset;
4. sends at most `execution_horizon` upcoming rows to
   `predict_action_chunk()` as `prev_chunk_left_over`;
5. converts the maximum successful latency in a rolling 100-request window to
   `inference_delay = ceil(latency_seconds * 30)`;
6. clears the cached chunk and latency history on policy `reset`.

If the previous chunk has expired, inference proceeds normally without an RTC
prefix. A response is cached only after postprocessing and canonical action
validation succeed, so a failed response cannot become future guidance.

## Starting the service

Start with the checkpoint's native ramp rate:

```bash
python scripts/run_policy_server.py \
  --backend lerobot \
  --checkpoint /path/to/pretrained_model \
  --device cuda \
  --groot-rtc-execution-horizon 8 \
  --record-dir outputs/groot-rtc-check \
  --log-level DEBUG
```

The N1.7 checkpoint default is `rtc_ramp_rate=6.0`. Override it only after
adjusting the horizon:

```bash
--groot-rtc-ramp-rate 4.0
```

`execution_horizon` must not exceed the effective horizon jointly allowed by
the checkpoint and its processor. Omitting
`--groot-rtc-execution-horizon` preserves ordinary chunk prediction.

## Tuning `replan_steps` and `execution_horizon`

The two values control different things:

- onboard `replan_steps` is the minimum spacing between source observations;
  smaller values improve reactivity;
- host `execution_horizon` is the portion of the old plan used to guide the
  beginning of the new prediction; larger values improve continuity but retain
  the old plan longer.

First measure warm inference latency. Let:

```text
D = ceil(p95_server_inference_ms * 30 / 1000)
```

`D` is the approximate number of actions executed while the host is producing
the next chunk. Choose:

```text
execution_horizon = D + 3..5
```

and keep it within the effective model horizon. The extra 3–5 frames provide a
soft transition after the latency-frozen prefix. For the current 40-frame
Teleopit checkpoint, use this starting table:

| Warm p95 inference | Delay `D` | Initial `replan_steps` | Initial `execution_horizon` |
| --- | ---: | ---: | ---: |
| up to 100 ms | 3 | 3 | 6–8 |
| 100–200 ms | 4–6 | 3 | 8–12 |
| 200–300 ms | 7–9 | 3–5 | 12–16 |

The recommended first real-robot trial is:

```text
replan_steps = 3
execution_horizon = 8
rtc_ramp_rate = 6.0
```

Run at low speed and inspect the first and last action rows plus the DEBUG RTC
log. Then adjust one variable at a time:

- visible discontinuity: increase `execution_horizon` by 2; if necessary,
  reduce `rtc_ramp_rate`;
- response feels stale or ignores a new observation: reduce
  `execution_horizon` by 2 or increase `rtc_ramp_rate`;
- `estimated_delay_steps >= overlap_steps`: increase
  `execution_horizon`, reduce GR00T inference latency, or both;
- GPU is continuously occupied: this is expected with a small
  `replan_steps`; the single-in-flight client prevents a request backlog.

`replan_steps` need not equal `execution_horizon`. With a 40-frame chunk, keep
enough remaining plan for both inference and blending. If observed request
spacing grows close to the chunk horizon, optimize inference before increasing
the RTC overlap further.

## Cross-repository contract

No request or response fields change. Teleopit continues to send:

```text
observation timestamp + JPEG + float32[68] + task
```

and the host continues to return:

```text
source_onboard_monotonic_timestamp_ns
action_fps = 30
actions = float32[T, 50]
```

The onboard scheduler remains the authority for interpolation, safety limits,
watchdog behavior, pause/resume, and final motor commands.
