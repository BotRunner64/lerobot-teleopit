# Policy adapter architecture

The network protocol exposes one fixed Teleopit robot contract: one JPEG camera, a 43-dimensional
canonical policy state, a language task, a source reference root pose, and canonical
50-dimensional reference-action chunks. `ReplayPolicy` implements the response contract directly.
Learned policies share `LeRobotPolicy`, which owns device selection, checkpoint loading, the
official LeRobot processor pipelines, and model invocation.

Only behavior that differs by model family belongs in a `PolicyAdapter`:

- validate policy-specific checkpoint and runtime constraints;
- map a Teleopit observation into one unbatched LeRobot input;
- reset model-specific state;
- validate the postprocessed planar-relative chunk and reconstruct its root pose in the request's
  reference frame while preserving the predicted absolute height.

ACT and GR00T checkpoints predict the shared 52-dimensional model action: source-yaw-relative root
XY, absolute root Z, source-relative root rotation in 6D, and 43 absolute non-root targets. The
common adapter reconstructs XY and rotation from the request anchor, copies Z directly, and returns
the canonical 50-dimensional protocol action. This conversion is not part of the network contract.

The registry in `policy/adapter.py` is deliberately explicit. It avoids import-time discovery and
keeps optional policy dependencies lazy. Adding a policy requires one adapter module, one registry
entry, its dependency extra, and contract tests. The server, network protocol, and generic LeRobot
runtime should not change.

Do not add a new abstraction until at least two adapters need the same behavior. The onboard runtime
controls its asynchronous replan stride independently of the host prediction horizon. ACT returns
the full trained `chunk_size`; GR00T derives its effective horizon from checkpoint and processor
limits. The serialized `n_action_steps` remains part of the artifact signature and is not exposed as
a deployment knob. Neither adapter caches or aggregates overlapping predictions. Replanning and
plan replacement remain onboard responsibilities.

The manifest stores the common deployable contract and derives `policy_type` from LeRobot's
`config.json`. Model hyperparameters and embodiment settings stay in that config instead of being
duplicated. Each adapter validates its own serialized processor structure before model weights are
loaded.
