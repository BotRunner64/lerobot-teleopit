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
- The deployment loop is chunk-synchronous: one request is in flight, the
  returned `[T, 50]` actions execute at 30 Hz, and the next observation is
  requested only after that chunk finishes.

## Design documents

- Unified ACT/GR00T training entry point:
  [`docs/training-entrypoint.md`](docs/training-entrypoint.md)
