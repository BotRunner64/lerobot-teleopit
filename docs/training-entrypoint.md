# Unified training entry point

`teleopit-train --policy <type>` is the single public training interface. Install the required extras
into the project virtual environment and activate it before invoking the command. The launcher owns
behavior shared by every policy: dataset and output validation, explicit CUDA/DDP selection, logging,
resolved configuration, checkpoint naming, and deployable manifest creation.

Policy-specific defaults live in the explicit registry in `training/profiles.py`. A profile is data,
not a second training implementation: it selects the default horizon, batch size, steps, checkpoint
frequency, project name, and LeRobot policy fields. ACT and GR00T both execute the same worker, which
delegates the actual optimization and checkpoint serialization to LeRobot.

Current defaults:

| Policy | Steps | Batch/device | Chunk | Executed actions | Save every |
|---|---:|---:|---:|---:|---:|
| ACT | 150,000 | 8 | 50 | 3 | 25,000 |
| GR00T N1.7 | 10,000 | 1 | 40 | 40 | 1,000 |

Common behavior has named options such as `--steps`, `--devices`, `--chunk-size`, `--logger`, and
`--dry-run`. Less common model fields use repeated `--policy-arg NAME=VALUE`; the launcher forwards
them under LeRobot's `--policy.*` namespace while protecting fields managed by the common contract.
This keeps the stable interface small without preventing model-specific experiments.

To add another policy:

1. Add one `TrainingProfile` registry entry with safe defaults.
2. Add its dependency extra if the locked environment does not already contain it.
3. Add a dry-run command expansion test and a manifest/serving adapter contract test.
4. Add custom launcher code only when the policy genuinely cannot use the shared LeRobot worker.

There is no entry-point discovery or training plugin lifecycle. A policy that only differs in
configuration does not need a new class, CLI, shell script, or worker.
