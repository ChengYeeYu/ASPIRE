# ASPIRE Agent Guide (Code-as-Steering branch)

This is the model-neutral entry point for repository-aware coding agents. Read it before installing dependencies, starting
services, launching experiments, editing code, or accessing runtime artifacts.

## Working root

Use `aspire/steer` as the working root. Read [`aspire/steer/README.md`](aspire/steer/README.md) first, then
`aspire/steer/library/README.md` and `aspire/steer/library/steerlib/README.md` before writing programs. The research
agent's brief is `aspire/steer/prompts/explorer.md`.

Before a long run (`scripts/agent/explore.py`, `scripts/pipeline/adapt.py` panels, held-out verification), report the tasks, episode
ranges, expected runtime, GPU, credentials and output paths, then wait for explicit confirmation.

## Repository Rules

- Do not push to any remote unless the user explicitly requests it.
- Do not delete, overwrite, or mix existing experiment outputs without explicit confirmation.
- Preserve development and held-out episode boundaries exactly: initial states 0-19 are for development, 20-49 are held
  out and are used only by `scripts/pipeline/verify.py` (or `scripts/pipeline/adapt.py` evaluation).
- Programs must not read simulator ground truth, and must leave the frozen weights unchanged after every episode.
- Keep credentials in approved environment variables or protected files and out of generated-code processes, logs,
  prompts, Markdown, and committed files.
- Treat generated Python as untrusted. Process isolation and timeouts are not a hardened security sandbox.
- Report commands, outputs, artifact paths, blockers, and deviations precisely. Never claim an experiment completed when
  required results are missing.
