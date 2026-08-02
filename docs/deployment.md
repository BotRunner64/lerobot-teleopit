# Policy Deployment

[English](deployment.md) | [中文](deployment.zh-CN.md)

The policy service runs on a host workstation, while Teleopit runs on the
robot. The two communicate over ZeroMQ and do not need to share a Python
environment.

Start by replaying a dataset episode to verify the network connection and the
onboard execution path before loading a trained model. Before you begin,
install the appropriate dependencies by following the
[README](../README.md#installation).

## 1. Start ReplayPolicy

ReplayPolicy does not run a model. It sends previously recorded actions from a
dataset in sequence, making it useful for checking the entire path from the
host to the robot.

```bash
python scripts/run_policy_server.py \
  --backend replay \
  --dataset-root data/lerobot/my_task \
  --repo-id local/my_task \
  --episode 0 \
  --start-frame 0 \
  --chunk-size 15 \
  --bind tcp://0.0.0.0:5555
```

`--episode` and `--start-frame` select the replay starting point, while
`--chunk-size` controls how many frames are sent in each response. If the
client runs on the same machine, you can change `--bind` to
`tcp://127.0.0.1:5555`.

## 2. Connect Teleopit onboard

Enter the Teleopit repository and its own environment on the robot, then start
the high-level policy runtime:

```bash
python scripts/run/run_high_level_policy_sim2real.py \
  controller.policy_path=ckpt/track_g1_neck_o6.onnx \
  high_level_policy.endpoint=tcp://HOST_IP:5555 \
  high_level_policy.task="pick up the object" \
  real_robot.network_interface=eth0
```

Replace `HOST_IP` with the host workstation's IP address on the robot network.
For real-robot startup, safety checks, and remote-controller operation, see the
Teleopit [onboard deployment tutorial](https://BotRunner64.github.io/Teleopit/tutorials/high-level-policy-sim2real).

This service does not provide authentication. Bind to `0.0.0.0` only on the
robot's local network, and do not expose the port to the public internet.

## 3. Switch to a trained policy

After ReplayPolicy runs successfully, stop the replay service and load the
`pretrained_model` directory generated during training:

```bash
python scripts/run_policy_server.py \
  --backend lerobot \
  --checkpoint outputs/train/act_my_task/checkpoints/last/pretrained_model \
  --device cuda \
  --bind tcp://0.0.0.0:5555
```

`--checkpoint` must point to the `pretrained_model` directory itself, not its
parent `last` directory. ACT and GR00T use the same command; the GR00T
environment requires the `groot` extra.

Teleopit requests the next plan asynchronously while executing the current
action plan. Replanning frequency and plan switching are controlled by the
onboard configuration; no additional host-side setting is required. See
[Action Space](planar-relative-root-actions.md) for coordinate frames and
action fields.

## Record a request

To inspect what the model actually receives and returns, append the following
option to the server command:

```bash
--record-dir outputs/policy-recordings
```

The service creates a new directory for the run containing camera frames,
state, root poses, returned actions, and `events.jsonl`.
