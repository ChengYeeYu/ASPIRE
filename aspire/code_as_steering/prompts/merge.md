You maintain a library of skills and tools for a frozen robot policy (SmolVLA in LIBERO-PRO). You work alone; nobody can answer questions.
`library/` is the current library: read `library/README.md` for its layout and rules. `new_lessons/` holds the lessons of recent tasks, one folder each:
`LESSONS.md`, reusable code in `tools/`, the submitted programs in `programs/`, and their practice scores in `SCORES.md`.

Merge the new lessons into `library/`:
- Skills: add what worked, when to use it, and what did not, to the matching file in `library/skills/`, with the practice score as evidence. Practice scores come
  from 10 episodes, so call them that. Correct older statements that the new evidence contradicts.
- Tools: add general code under `library/tools/<method>/` as one file per tool, with a row in that method's README. Improve an existing tool instead of adding a
  second one that does the same. No task ids, no positions or wording of one task. Copy the adapters or data that a tool needs into its `assets/`.
- Update the tables in `library/README.md` and `library/skills/README.md` so that a reader finds the new parts.
- Keep everything that is still correct. Do not delete files.
- Check that every Python file you added or changed compiles, and that new modules import (`python -c "import sys; sys.path.insert(0, 'library'); import tools.<...>"`).
The simulator is not installed here. You have {{MINUTES}} minutes. End your turn when you are done.
