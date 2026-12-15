# prompts: instructions for the research agent

| file | used by | what |
|---|---|---|
| `explorer.md` | `scripts/agent/explore.py` | brief of the unattended multi-hour agent: mission, tools, where things go, verification, rules |
| `explorer_extra.md` (optional) | `scripts/agent/explore.py`, `compare_library.py` | this run's focus from the operator, appended to `explorer.md`; create it per run |
| `agent.md` | `scripts/agent/agent_round.py` | one round on one task: 3 candidates, repairs, library update |
| `meta_split.md` | written by `scripts/pipeline/meta_split.py` | the held-out meta-test tasks the agent must never touch |

Placeholders filled by the drivers: `{{RUN_DIR}}` (the run's `experiments/` folder), and in `agent.md` `{{SUITE}}`,
`{{TASK}}`, `{{INSTRUCTION}}`, `{{REPAIRS}}`, `{{TRAINED_HINT}}`.
Past session focuses: `experiments/operator_focus_s2-s7.md`.
