# Unified training entry point

`python scripts/train_policy.py --policy <type>` is the single public training interface. Install
the required extras into the project virtual environment and activate it before invoking the
script. The launcher owns behavior shared by every policy: dataset and output validation, explicit
CUDA/DDP selection, logging, resolved configuration, checkpoint naming, and deployable manifest
creation.

Policy-specific defaults live in the explicit registry in `training/profiles.py`. A profile is data,
not a second training implementation: it selects the default horizon, batch size, steps, checkpoint
frequency, project name, and LeRobot policy fields. ACT and GR00T both execute the same worker and
use LeRobot's policy, optimizer, scheduler, DDP, and checkpoint components. The worker only adds the
gradient-accumulation execution that LeRobot 0.6's loop lacks.

Current defaults (steps and checkpoint intervals are optimizer updates):

| Policy | Steps | Micro-batch/device | Accumulation | Global batch | Chunk | Checkpoint action steps | Save every |
|---|---:|---:|---:|---:|---:|---:|---:|
| ACT | 150,000 | 32 | 1 | `32 × world size` | 50 | 3 | 25,000 |
| GR00T N1.7 | 20,000 | 1 | 8 | `8 × world size` | 40 | 40 | 1,000 |

`Chunk` is the trained prediction horizon. `Checkpoint action steps` is LeRobot's serialized native
rollout default, not the host deployment horizon. Serving requires an explicit
`--execution-horizon` in `[1, chunk_size]`; GR00T also caps it to the processor's effective action
horizon.

`--devices` is required at launch because GPU allocation is a runtime resource, not a policy
default. With the GR00T defaults, four GPUs produce global batch 32 and eight GPUs produce global
batch 64. Set `--gradient-accumulation-steps 4` on eight GPUs when an experiment specifically needs
to preserve global batch 32.

Training evaluation is disabled: the launcher fixes the environment evaluation frequency and
held-out-dataset evaluation interval to zero and uses the complete dataset for training.

When accumulation is greater than one, the worker splits the effective local batch before policy
preprocessing. Each micro-batch therefore gets its own GR00T visual-token preprocessing and model
forward pass. Gradient clipping, optimizer stepping, LR scheduling, logging step numbers, and
checkpoint intervals happen once after all micro-batches have contributed.

Common behavior has named options such as `--steps`, `--devices`,
`--gradient-accumulation-steps`, `--chunk-size`, `--logger`, and `--dry-run`. Less common model
fields use repeated `--policy-arg NAME=VALUE`; the launcher forwards
them under LeRobot's `--policy.*` namespace while protecting fields managed by the common contract.
This keeps the stable interface small without preventing model-specific experiments.

To add another policy:

1. Add one `TrainingProfile` registry entry with safe defaults.
2. Add its dependency extra if the locked environment does not already contain it.
3. Add a dry-run command expansion test and a manifest/serving adapter contract test.
4. Add custom launcher code only when the policy genuinely cannot use the shared LeRobot worker.

There is no entry-point discovery or training plugin lifecycle. A policy that only differs in
configuration does not need a new class, CLI, shell script, or worker.
