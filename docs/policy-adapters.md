# Policy adapter architecture

The network protocol exposes one fixed Teleopit robot contract: one JPEG camera, a 68-dimensional
state, a language task, and canonical 50-dimensional action chunks. `ReplayPolicy` implements that
contract directly. Learned policies share `LeRobotPolicy`, which owns device selection, checkpoint
loading, the official LeRobot processor pipelines, and model invocation.

Only behavior that differs by model family belongs in a `PolicyAdapter`:

- validate policy-specific checkpoint and runtime constraints;
- map a Teleopit observation into one unbatched LeRobot input;
- reset model-specific state;
- validate and adapt the postprocessed action chunk.

The registry in `policy/adapter.py` is deliberately explicit. It avoids import-time discovery and
keeps optional policy dependencies lazy. Adding a policy requires one adapter module, one registry
entry, its dependency extra, and contract tests. The server, network protocol, and generic LeRobot
runtime should not change.

Do not add a new abstraction until at least two adapters need the same behavior. The shared runtime
requires an explicit deployment `execution_horizon` and returns that leading prefix so the onboard
runtime can execute one complete chunk before requesting the next observation. `chunk_size` remains
the checkpoint's trained prediction horizon, while the serialized `n_action_steps` remains part of
the artifact signature and is overridden only in the in-memory runtime config. Model-family-specific
output projection remains in its adapter.

The manifest stores the common deployable contract and derives `policy_type` from LeRobot's
`config.json`. Model hyperparameters and embodiment settings stay in that config instead of being
duplicated. Each adapter validates its own serialized processor structure before model weights are
loaded.
