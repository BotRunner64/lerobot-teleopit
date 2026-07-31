# AGENTS.md

## Project scope

This repository owns the host-side Teleopit dataset conversion, LeRobot policy
loading, and ZeroMQ policy service. The onboard robot runtime remains in
`/home/wubingqian/project/my_project/Teleopit` and must not gain a LeRobot
dependency.

## Cross-repository contract

- The current client/server code and protocol tests define the network contract.
- Protocol changes must be coordinated with
  `/home/wubingqian/project/my_project/Teleopit/teleopit/high_level_policy/`.
- The deployment loop is asynchronous and receding-horizon: at most one host
  request is in flight while the current `[T, 50]` plan continues at 30 Hz, and
  Teleopit submits a fresh observation every configured replan stride.
- Every successful learned-policy response is independently reconstructed from
  planar-relative XY, absolute-Z model output; the host does not aggregate
  overlapping chunks.
- `get_action` carries the observation-time source reference root pose. The host
  returns session-local absolute reference poses after reconstruction.

## Design documents

- Planar-relative root-action representation with absolute height:
  [`docs/planar-relative-root-actions.md`](docs/planar-relative-root-actions.md)
- Unified ACT/GR00T training entry point:
  [`docs/training-entrypoint.md`](docs/training-entrypoint.md)
