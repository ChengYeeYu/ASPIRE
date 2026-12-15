# Top-Level Agent Guide

> **Claude Code:** Read and follow [`AGENTS.md`](AGENTS.md) first. It is the repository-wide, model-neutral routing and
> safety contract. This file adds workspace guidance for Claude Code; `AGENTS.md` governs when the two overlap.

This branch contains only the Code-as-Steering workspace. Use `aspire/code_as_steering` as the working root:

```bash
cd aspire/code_as_steering
.venv/bin/python scripts/pipeline/run_program.py --program none --suite libero_goal_lan --task 7 --episodes 0-4
```

Core harness files (`harness/`) follow the style rules in [`refactor.txt`](refactor.txt): no run results in core files,
short comments in ASD-STE100.

## Generated-Code Security Boundary

Steering programs are language-model-generated Python with full import access. Timeouts and the weight check are not a
hardened security sandbox. Keep credentials out of worker environments, use an isolated host or container without
sensitive mounts, and restrict network access.
