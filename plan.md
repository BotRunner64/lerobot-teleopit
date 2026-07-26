# lerobot-teleopit Development Plan

## 1. Purpose

`lerobot-teleopit` is the host-side high-level imitation-learning system for
Teleopit. It converts Teleopit recordings to LeRobot Dataset v3, trains and
serves LeRobot policies, and communicates predicted reference-action chunks to
the Teleopit low-level runtime running on the robot onboard computer.

This repository must remain independent from the Teleopit Python environment.
The two systems run on different machines, use different virtual environments,
and integrate only through explicit data and tested network contracts.

### Required reference repositories

- Teleopit low-level/runtime repository:
  `/home/wubingqian/project/my_project/Teleopit`
- GR00T whole-body integration reference:
  `/home/wubingqian/project/teleop_projects/GR00T-WholeBodyControl`
- Isaac-GR00T policy-server reference:
  `/home/wubingqian/project/policy_projects/Isaac-GR00T`

Before changing recording fields, action semantics, coordinate transforms, or
deployment behavior, inspect the corresponding implementation in the Teleopit
repository. Do not infer these contracts from this document alone when the
runtime implementation is available.

## 2. Architectural Decision

The system is intentionally split into two repositories and environments.

```text
Host workstation: lerobot-teleopit
  Teleopit HDF5 -> LeRobot v3 -> training -> checkpoint -> PolicyServer
                                      |
                                      | tested ZMQ protocol
                                      v
Robot onboard: Teleopit
  camera/state -> PolicyClient -> action scheduler -> ReferenceTimeline
               -> motion tracker -> G1 / LinkerHand / OpenNeck
```

### This repository owns

- Teleopit HDF5 to LeRobot v3 conversion.
- Dataset validation, statistics, and conversion reports.
- LeRobot training configuration and launch helpers.
- Checkpoint and policy-manifest validation.
- Host-side policy inference and replay servers.
- LeRobot-specific preprocessing and postprocessing.
- The host implementation of the network protocol.
- Open-loop policy evaluation and protocol conformance tests.

### Teleopit owns

- RealSense, G1, LinkerHand, and OpenNeck hardware access.
- Robot state sampling and camera/state synchronization.
- `STANDING`, `POLICY`, and `DAMPING` runtime states.
- The onboard policy-network client and latest-only queues.
- Root yaw/XY alignment to the current robot pose.
- Action validation, rate limiting, watchdogs, and emergency fallback.
- `ReferenceTimeline` interpolation from the high-level action rate to 50 Hz.
- The existing 50 Hz motion tracker and 200 Hz PD control loop.
- All final hardware commands.

### Forbidden coupling

- Do not add Teleopit as a Python dependency of this repository.
- Do not run `pip install -e /home/wubingqian/project/my_project/Teleopit` in
  the LeRobot environment.
- Do not import `teleopit` from converter, training, evaluation, or server code.
- Do not add LeRobot, Transformers, or this repository as dependencies of the
  Teleopit onboard environment.
- Do not share live Python objects, pickle payloads, or implementation-specific
  class names across the network.
- Do not allow the host to send motor commands or bypass Teleopit safety logic.

The contract between the repositories is semantic data plus a tested wire
protocol, not a shared Python runtime.

## 3. Environment Requirements

- Use a dedicated `uv` environment and commit `uv.lock`.
- Use Python 3.12. The selected LeRobot release requires Python 3.12 or newer.
- Pin LeRobot `0.6.0`. Its public Dataset v3 writer and reader APIs have passed
  the conversion/reload smoke test on the initial Teleopit recordings.
- Pin Torch/CUDA and video dependencies through the lockfile.
- The repository must be installable without access to the Teleopit source tree.
- Keep model checkpoints, recordings, converted datasets, caches, and generated
  videos out of Git.

Suggested dependency groups:

```text
default       protocol, NumPy, ZMQ/msgpack, configuration, CLI
dataset       LeRobot, PyAV/video tooling, HDF5
train         LeRobot training and experiment dependencies
dev           pytest, linting, type checking
```

If LeRobot cannot be cleanly separated into optional groups, prefer one locked
host environment over trying to share any environment with Teleopit.

## 4. Initial Repository Layout

```text
lerobot-teleopit/
├── pyproject.toml
├── uv.lock
├── README.md
├── plan.md
├── src/lerobot_teleopit/
│   ├── __init__.py
│   ├── hand_calibration.json
│   ├── hand_calibration.py
│   ├── data/
│   │   ├── source_schema.py
│   │   ├── action_codec.py
│   │   ├── converter.py
│   │   └── validation.py
│   ├── policy/
│   │   ├── base.py
│   │   ├── lerobot_policy.py
│   │   ├── replay_policy.py
│   │   └── manifest.py
│   ├── server/
│   │   ├── messages.py
│   │   ├── serializer.py
│   │   └── policy_server.py
│   └── evaluation/
│       └── open_loop.py
├── scripts/
│   ├── merge_raw_datasets.py
│   ├── convert_dataset.py
│   ├── validate_dataset.py
│   ├── create_policy_manifest.py
│   ├── train_policy.py
│   ├── train_policy_worker.py
│   └── run_policy_server.py
├── configs/
│   ├── dataset/
│   ├── policy/
│   │   └── act.yaml
│   └── server/
│       └── default.yaml
└── tests/
    ├── test_action_codec.py
    ├── test_conversion.py
    ├── test_protocol.py
    ├── test_policy_server.py
    └── test_replay_policy.py
```

Prefer the smallest implementation that satisfies the current ACT-based
workflow. Do not introduce a generic plugin framework or multiple policy
backends before a concrete second backend is required.

## 5. Source Recording Contract

The initial source dataset is expected at:

```text
/home/wubingqian/project/my_project/Teleopit/data/recordings/sim2real_hdf5
```

The converter must read and validate the Teleopit source layout:

```text
schema.json
episodes.jsonl
data/episode_XXXXXX.h5
videos/d435i_rgb/episode_XXXXXX.mp4
```

Current frame fields are:

| Source field | Shape | Meaning |
|---|---:|---|
| `observation.state` | 68 | G1 joint position 29, joint velocity 29, base quaternion 4, base angular velocity 3, projected gravity 3 |
| `observation.mode` | scalar | Teleopit runtime mode |
| `action` | 36 | Reference root position 3, root quaternion `wxyz` 4, reference G1 joint position 29 |
| `action.hand` | 12 | Left/right LinkerHand O6 commands when enabled |
| `action.neck` | 2 | OpenNeck physical yaw/pitch commands in degrees |
| `observation.images.d435i_rgb` | 480x640x3 | RGB image stored in the episode MP4 |

The converter must use `schema.json` as the authority for optional fields. It
must reject unsupported source-schema versions or mismatched robot/hand/neck
types before creating any output episode.

For the first pipeline test, use every currently recorded episode. Do not filter
failed or low-quality attempts. Dataset quality and generalization are not the
goal of the first milestone.

## 6. Canonical LeRobot Dataset v3 Contract

Write LeRobot Dataset v3 directly. Do not create v2/v2.1 and migrate it.

Canonical training features:

| LeRobot feature | Shape | Dtype | Meaning |
|---|---:|---|---|
| `observation.images.d435i_rgb` | 480x640x3 | uint8 | RGB image |
| `observation.state` | 68 | float32 | Episode-local robot state |
| `action` | 50 | float32 | Episode-local body reference plus hands and neck |
| `task` | string | string | Natural-language task from `episodes.jsonl` |

Do not add `observation.mode` to the current dataset. The initial episodes are used as MOCAP
demonstrations, while deployment mode remains an onboard state-machine concern.

### Action layout: `teleopit-g1-reference`

```text
action[0:3]    local root position: x, y, absolute z
action[3:7]    local root quaternion: w, x, y, z
action[7:36]   reference G1 joint positions, 29 radian values
action[36:48]  normalized LinkerHand commands, left 6 then right 6
action[48:50]  OpenNeck yaw and pitch in physical degrees
```

Changes to this layout must be made in the host and Teleopit repositories together.

### Episode-local root transform

The recorded `action[:7]` has already passed through Teleopit's runtime yaw/XY
alignment and therefore contains session/world coordinates. Training must not
learn those arbitrary global coordinates.

For each episode, derive `p0_xy` and `yaw0` from the first reference action:

```text
p_local_xy = Rz(-yaw0) * (p_world_xy - p0_xy)
z_local    = z_world
q_local    = inverse(q_yaw0) * q_world
```

Requirements:

- Quaternion order is scalar-first `wxyz`.
- Normalize every quaternion.
- Reject a near-zero or non-finite quaternion.
- Enforce temporal quaternion sign continuity.
- Preserve root height as an absolute value because the Teleopit runtime only
  reanchors yaw and XY.
- Apply the same yaw-frame transform to the base quaternion inside
  `observation.state`.
- Do not modify G1 joint positions or velocities during localization.

Store each episode's conversion anchor in a conversion report for debugging and
round-trip validation. The anchor is metadata, not a policy input.

### LinkerHand normalization

Convert each raw O6 actuator command to a closure value:

```text
closure = (open_raw - command_raw) / (open_raw - close_raw)
```

Semantics:

- `0.0` means fully open.
- `1.0` means fully closed.
- Use the open/close poses in the bundled `hand_calibration.json`.
  The converter must not import Teleopit or read a live Teleopit config.
- Reject values outside the expected range beyond a small documented numerical
  tolerance; do not silently reinterpret an incompatible hand configuration.

Keep all 12 dimensions even if the initial gripper demonstrations command
correlated fingers. This preserves compatibility with future O6 hand-pose data.

OpenNeck values remain physical yaw/pitch degrees. Hardware limits and safety
clipping remain an onboard Teleopit responsibility.

## 7. Dataset Conversion Requirements

The converter must:

1. Load `schema.json` and `episodes.jsonl` first.
2. Validate robot, hand, neck, camera, FPS, and feature definitions.
3. Pair every committed manifest entry with exactly one HDF5 and one MP4 file.
4. Decode MP4 frames as RGB uint8.
5. Require exact HDF5/video frame-count equality.
6. Validate shapes, dtypes, finiteness, and quaternion norms for every frame.
7. Apply the localization and hand codec.
8. Call the official LeRobot v3 writer APIs.
9. Save each episode once and call `finalize()` once after all episodes.
10. Reopen the completed dataset through `LeRobotDataset` and iterate it.

Fail fast. Never pad, trim, repeat, drop, or replace frames to make a malformed
episode pass.

The command should follow this shape:

```bash
python scripts/convert_dataset.py \
  --source /home/wubingqian/project/my_project/Teleopit/data/recordings/sim2real_hdf5 \
  --output data/lerobot/teleopit_v3 \
  --repo-id local/teleopit_v3
```

Safety and reproducibility rules:

- Never modify source recordings.
- Refuse a non-empty output directory unless `--force` is explicitly provided.
- `--force` may only remove/recreate the selected output dataset root.
- Write a machine-readable conversion report with source paths, source schema
  hash, episode counts, frame counts, anchors, and validation results.
- Record the exact LeRobot and repository versions used for conversion.

### Required round-trip test

Decode each generated LeRobot action through the inverse conversion using its
episode anchor and compare it with the original Teleopit source action.

- Body/root/joint values must agree within a documented floating-point tolerance.
- Hand commands must agree after inverse normalization within actuator rounding
  tolerance.
- Neck commands must agree within floating-point tolerance.
- The test must cover every frame, not a sample.

The initial known dataset contains five committed episodes and 4,396 frames.
Conversion acceptance requires preserving all five episodes and all 4,396
frames. If the source dataset changes, report the discovered counts rather than
hard-coding them in converter logic.

## 8. Policy Training Requirements

Use LeRobot ACT as the first policy. Do not begin with a VLA or a custom model.
The initial objective is end-to-end integration rather than generalization.

Production training configuration:

```text
dataset_fps       = 30
observation_dim   = 68
action_dim        = 50
chunk_size        = 50
n_action_steps    = 3
batch_size        = 32
training_steps    = 150,000
vision_backbone   = pretrained ImageNet ResNet18
```

`chunk_size` determines the trained ACT decoder length. `n_action_steps` is
serialized with the LeRobot checkpoint but does not fix the deployed response
length; serving requires an explicit runtime `execution_horizon`.

The current wire-protocol limit is 50 action frames. Training configuration may
change without changing action semantics, but a horizon above 50 requires a
coordinated protocol update in both repositories.

Requirements:

- Initialize ResNet18 from torchvision ImageNet weights; do not use a randomly
  initialized visual backbone for a deployable run.
- Preserve the task string even if ACT does not consume language.
- Use LeRobot's supported normalization and preprocessing pipeline.
- Return denormalized physical actions from the deployed policy adapter.
- Store all training parameters and dataset identity with the checkpoint.
- Keep checkpoints and experiment logs outside Git.

Every deployable checkpoint directory must include `policy_manifest.json`:

```json
{
  "format": "lerobot-teleopit-policy-manifest",
  "observation_schema": "teleopit-g1-state",
  "observation_dim": 68,
  "action_schema": "teleopit-g1-reference",
  "action_dim": 50,
  "dataset_repo_id": "local/pick_and_place_cup",
  "dataset_fps": 30,
  "chunk_size": 50,
  "n_action_steps": 3,
  "policy_type": "act",
  "checkpoint_id": "...",
  "lerobot_version": "0.6.0"
}
```

The server must reject a checkpoint whose processor/model signature conflicts
with this manifest.

## 9. Network Protocol

Use ZeroMQ over TCP with msgpack-compatible typed payloads. NumPy arrays must be
serialized without pickle. JPEG image bytes may be embedded directly.

The protocol is independent of LeRobot. Teleopit never sends or receives
LeRobot Python objects or normalized model tensors.

### Required endpoints

```text
ping
describe
reset
get_action
```

Do not expose a remote `kill` endpoint.

### `describe` response

```text
observation_schema
observation_dim
action_schema
action_dim
dataset_fps
max_action_horizon
policy_type
policy_id
ready
```

Teleopit must refuse `POLICY` mode if the description is incompatible.

### Observation request

```text
session_id: string
sequence_id: int64
onboard_monotonic_timestamp_ns: int64
task: string
image_encoding: "jpeg"
image: bytes
state: float32[68]
```

The image and state must represent one onboard camera tick. The host must not
combine independently timed streams.

`state[58:62]` must already be expressed in the session-local yaw frame created
when Teleopit enters `POLICY`; the remaining body-frame state channels are not
rotated by the host.

### Action response

```text
session_id: string
source_sequence_id: int64
source_onboard_monotonic_timestamp_ns: int64
action_fps: 30
actions: float32[T, 50]
policy_id: string
server_inference_ms: float
```

Actions are denormalized physical/canonical values. Never send LeRobot-normalized
action tensors to Teleopit.

`T` is in `[1, max_action_horizon]`; a replay tail may be shorter than the
configured maximum. For a learned policy, the host predicts the checkpoint's
trained `chunk_size` and returns its leading runtime `execution_horizon`.
The reported `max_action_horizon` is therefore `execution_horizon`.

### Session and time rules

- The onboard client creates a new `session_id` whenever `POLICY` mode starts or
  reconnects.
- The server echoes the session and source observation identifiers.
- The onboard client rejects results for old sessions or old observations.
- The echoed onboard monotonic timestamp identifies the source observation; it
  is not an action-timeline origin.
- Teleopit starts each returned chunk when it receives and validates it. It
  executes the whole chunk before sending the next observation.

### Transport behavior

- A synchronous REP server is acceptable for the current implementation.
- The onboard Teleopit client calls it from an isolated worker so the robot
  control loop keeps sending its held safe reference during inference.
- Exactly one observation may be outstanding. A new observation is published
  only after the preceding returned chunk has finished.
- A timed-out REQ socket must be recreated before the next request.
- Payload and response size limits must be validated.
- Bind addresses, ports, timeouts, and optional authentication must remain runtime
  configuration.

## 10. Host Policy Service

Define a small internal policy interface:

```text
describe() -> PolicyDescription
reset(session_id, task) -> None
get_action(observation) -> ActionChunk
```

Implement two backends for the first milestone.

### ReplayPolicy

- Reads canonical actions from a converted LeRobot v3 episode.
- Returns action chunks without loading a learned checkpoint.
- Supports selecting an episode and start frame.
- Provides deterministic reset behavior.
- Is the first end-to-end deployment backend.

ReplayPolicy is required before ACT deployment because it separates conversion,
networking, scheduling, and low-level integration errors from model errors.

### LeRobotPolicy

- Loads the pinned LeRobot ACT checkpoint and processor.
- Converts the protocol observation to the exact LeRobot policy input.
- Performs inference in the host LeRobot environment.
- Applies LeRobot postprocessing/denormalization.
- Requires an explicit runtime `execution_horizon` within the checkpoint
  `chunk_size` and, for GR00T, its processor-effective action horizon; returns
  a contiguous float32 action chunk with shape `[execution_horizon, 50]`.
- Rejects non-finite or near-zero root quaternions, normalizes valid
  quaternions, and enforces sign continuity within and across chunks.
- Records and projects the unbounded ACT hand outputs into the canonical
  closure domain `[0, 1]`. This is representation-domain projection, not a
  replacement for onboard actuator limits or safety clipping.
- Validates all outputs before serialization.
- Does not perform robot safety clipping or hardware control.

The server must log request sequence, queue/inference latency, returned horizon,
and validation failures without logging raw image bytes.

## 11. Required Teleopit-Side Integration

Changes in this section belong in:

```text
/home/wubingqian/project/my_project/Teleopit
```

They are documented here to keep the end-to-end contract explicit. Do not edit
the Teleopit repository from this repository's implementation tasks unless the
task explicitly includes cross-repository changes.

Expected Teleopit components:

```text
teleopit/upper_policy/schema.py
teleopit/upper_policy/client.py
teleopit/upper_policy/scheduler.py
teleopit/sim2real/mp/upper_policy_worker.py
teleopit/configs/sim2real_policy.yaml
```

Teleopit integration behavior:

1. Add a distinct `POLICY` robot mode.
2. On entry, create a new session and reset the network client, active chunk,
   reference timeline, policy/reference state, and yaw/XY alignment.
3. Anchor the local reference to the current robot root pose using Teleopit's
   existing reference alignment logic.
4. Sample one policy observation only when no request or action chunk is active.
5. Use an isolated worker for the blocking network request.
6. Execute every accepted action chunk completely at 30 Hz before requesting
   the next observation.
7. Send body action `[0:36]` through the existing reference timeline and motion
   tracker rather than directly to G1 motors.
8. Convert hand action `[36:48]` back to LinkerHand commands.
9. Route neck action `[48:50]` through the existing OpenNeck worker.
10. Keep the 50 Hz motion tracker and 200 Hz PD loop independent from host
    inference latency.

Onboard safety requirements:

- Exact 50D shape and float32-compatible finite values.
- Valid normalized quaternion with temporal sign continuity.
- Root height, XY speed, yaw rate, and per-frame displacement limits.
- G1 joint position and joint-rate limits.
- Hand closure range and OpenNeck range checks.
- Monotonic action sequence and current session validation.
- Maximum observation/result age.
- Whole-chunk rejection for structural or logical mismatches.
- Explicit rate limiting/interpolation after validation.
- Hold the final validated reference while the single synchronous inference is
  in flight.
- Pause `POLICY` after a policy or network timeout.
- Local `L1+R1 -> DAMPING` must remain available without host communication.

The host must never be trusted as the final safety boundary.

## 12. Test Strategy

### Unit tests

- Source schema parsing and mismatch errors.
- Root localization and inverse localization.
- Quaternion normalization/sign continuity.
- LinkerHand normalization/inverse normalization.
- Action layout and exact dimensions.
- Protocol serialization of arrays, JPEG bytes, and metadata.
- Protocol envelope and field mismatch behavior.
- Policy manifest validation.

### Dataset tests

- Convert a tiny synthetic episode in CI.
- Reopen the generated v3 dataset through LeRobot.
- Verify tasks, episode metadata, stats, and video access.
- Verify exact frame counts.
- Verify full action round-trip.
- Verify failure on MP4/HDF5 mismatch, NaN, invalid quaternion, missing optional
  action, and incompatible source schema.

### Server tests

- Mock policy ping/describe/reset/get_action round-trip.
- Timeout and malformed-request behavior.
- Wrong session and malformed envelope behavior.
- ReplayPolicy deterministic chunks.
- ACT smoke inference with a small/local test checkpoint where available.
- The server remains responsive after a failed request.

### Cross-repository conformance

Both repositories must cover the same request envelope, observation, description,
action response, and error shapes in their protocol tests. During active development,
wire changes must update both repositories together.

### End-to-end gates

1. Convert all current source episodes to LeRobot v3.
2. Replay converted ground-truth actions over the real network protocol.
3. Drive Teleopit sim2sim/motion tracker from ReplayPolicy and compare with the
   source reference trajectory.
4. Run the trained ACT policy in open loop and validate shape/finiteness.
5. Run closed-loop in MuJoCo for a sustained test without stale-action or safety
   failures.
6. Only then enable real-robot `POLICY` mode with the local remote and damping
   fallback active.

## 13. Acceptance Criteria

The initial integration is complete only when all of the following are true:

- The host environment installs from its lockfile without installing Teleopit.
- The Teleopit onboard environment runs without installing LeRobot or this repo.
- All five initial episodes and 4,396 frames convert to a reloadable LeRobot v3
  dataset, assuming the source has not changed.
- Full-frame source/action round-trip validation passes.
- `ReplayPolicy` can serve the converted dataset to a Teleopit client.
- Policy description/schema mismatches fail before `POLICY` motion starts.
- ACT training produces a checkpoint with a valid `policy_manifest.json`.
- ACT inference returns finite physical action chunks of shape `[T, 50]`.
- Teleopit consumes body references only through its existing motion tracker.
- Host disconnect, timeout, stale result, or invalid action causes an onboard
  controlled fallback without blocking the low-level control loop.
- Tests document and cover every data/action slice and protocol field.

Policy task quality is explicitly not an acceptance criterion for the initial
integration. The goal is a correct, reproducible, safe end-to-end integration.

## 14. Development Rules

- Prefer the smallest implementation that satisfies the current requirement.
- Fail fast on schema, signature, dimension, dtype, or protocol mismatches.
- Never silently pad, trim, clip, reorder, or replace invalid training data.
- Keep coordinate-frame and unit conversions explicit and tested.
- Use one canonical implementation per conversion direction.
- Keep LeRobot-specific code behind the policy/data adapter boundary.
- Do not fork or patch LeRobot until a concrete upstream limitation is proven.
- Pin versions; do not use unbounded Git main dependencies in reproducible runs.
- Do not commit recordings, converted datasets, checkpoints, generated videos,
  caches, or credentials.
- Do not auto-commit changes unless explicitly requested.
- Update README usage and architecture documentation with every public workflow
  change.
- Provide actionable error messages containing the mismatched components and the
  direct correction path.
- Tests must not require a physical robot. Hardware tests must be separate and
  explicitly invoked.

## 15. Implementation Milestones

### Milestone 0: Dependency and API spike

- Create the Python 3.12 `uv` project and lock LeRobot 0.6.0.
- Verify a small Dataset v3 create/write/finalize/reload cycle.

### Milestone 1: Domain contract and protocol

- Implement the source schema contract, localization, and 50D action codec.
- Implement serializer/session conformance tests.
- Implement typed messages, serializer, validation, and mock server tests.

### Milestone 2: Dataset v3 conversion

- Implement direct LeRobot v3 writer.
- Add full round-trip and dataset reload validation.
- Convert the initial five-episode dataset and generate a report.
- Keep the host and Teleopit implementations aligned on the action, state,
  ndarray, envelope, and error rules.

### Milestone 3: Replay deployment

- Implement ReplayPolicy and PolicyServer.
- Coordinate the lightweight Teleopit client/scheduler implementation.
- Validate replay through Teleopit simulation and motion tracker.

### Milestone 4: ACT training and serving

- Add pinned ACT configuration and training launcher.
- Produce a smoke-test checkpoint and manifest.
- Implement LeRobotPolicy and open-loop evaluation.
- Swap ReplayPolicy for ACT without changing the wire protocol.

### Milestone 5: Closed-loop and real robot

- Exercise the request-wait-execute cycle, inference holds, and watchdogs.
- Validate sustained MuJoCo closed-loop execution.
- Perform guarded real-robot testing from `STANDING`, with local damping and
  conservative limits enabled.

Each milestone must leave the repository runnable and tested. Do not begin
real-robot policy execution before ReplayPolicy has passed the same network and
motion-tracker path.
