{{INTRO}}RESULT of program {{N}}: {{SCORE}} practice episodes succeeded (goal: {{GOOD}}/10 or better).
{{ROWS}}

Recordings are in `{{FOLDER}}/`, for each episode without an error:
- `episode_<n>.json`: result, robot path and gripper every 5 steps, policy internals per action chunk, and what your program logged.
- `episode_<n>.npz`: camera images and robot state at every chunk start, and all executed actions (open it with `Lab.load`).

{{LEFT}}. Find out why the failed episodes failed, change the program, and submit it as before.
