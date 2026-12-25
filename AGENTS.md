# ASPIRE Agent Guide (Code-as-Steering branch)

This is the model-neutral entry point for repository-aware coding agents. Read it before installing dependencies, starting
services, launching experiments, editing code, or accessing runtime artifacts.

## Working root

Use `aspire/code_as_steering` as the working root and read its README first.

Before a long run, report the tasks, episode ranges, expected runtime, GPU, credentials and output paths, then wait for explicit confirmation.

## Repository Rules

- Do not push to any remote unless the user explicitly requests it.
- Do not delete, overwrite, or mix existing experiment outputs without explicit confirmation.
- Preserve development and held-out episode boundaries exactly: initial states 0-19 are for development, 20-49 are held
  out and are used only by `scripts/heldout.py`.
- Programs must not read simulator ground truth, and must leave the frozen weights unchanged after every episode.
- Keep credentials in approved environment variables or protected files and out of generated-code processes, logs,
  prompts, Markdown, and committed files.
- Treat generated Python as untrusted. Process isolation and timeouts are not a hardened security sandbox.
- Report commands, outputs, artifact paths, blockers, and deviations precisely. Never claim an experiment completed when
  required results are missing.
