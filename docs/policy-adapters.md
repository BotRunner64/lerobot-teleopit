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

Do not add a new abstraction until at least two adapters need the same behavior. ACT temporal
aggregation therefore remains inside `ActAdapter`; GR00T-specific RTC can remain inside
`GrootAdapter`. A shared chunk strategy should be extracted only if another policy reuses one of
those implementations.

The manifest stores the common deployable contract and derives `policy_type` from LeRobot's
`config.json`. Model hyperparameters and embodiment settings stay in that config instead of being
duplicated. Each adapter validates its own serialized processor structure before model weights are
loaded.
