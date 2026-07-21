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
- Host-only changes that preserve the existing `[T, 50]` response, 30 Hz action
  timestamps, and session semantics do not require a Teleopit change.

## Design documents

- Temporal ACT chunk aggregation:
  [`docs/temporal-chunk-aggregation.md`](docs/temporal-chunk-aggregation.md)
- Unified ACT/GR00T training entry point:
  [`docs/training-entrypoint.md`](docs/training-entrypoint.md)

## External implementation references

- HumDex temporal aggregation reference (read-only):
  `/home/wubingqian/project/dex_project/HumDex/act/scripts/policy_util.py`
- LeRobot 0.6 ACT temporal ensembler (dependency reference):
  `.venv/lib/python3.12/site-packages/lerobot/policies/act/modeling_act.py`
