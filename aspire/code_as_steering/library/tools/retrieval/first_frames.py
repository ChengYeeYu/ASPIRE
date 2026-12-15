"""Render the first agentview frame (same reset as harness.rollout.run_episode, no policy) of tasks -> npz.
Usage: first_frames.py out.npz suite:task[,..] ... [--eps 0,1,2]
Used to build the trained-skill index (library/tools/retrieval/assets/) scene keys. Never run on meta-test tasks."""
import sys
import numpy as np
from harness.rollout import load_task, make_env, DUMMY_ACTION

args = sys.argv[1:]
eps = [0, 1, 2]
if "--eps" in args:
    i = args.index("--eps"); eps = [int(x) for x in args[i + 1].split(",")]; args = args[:i] + args[i + 2:]
out, specs = args[0], args[1:]
frames, names, instr = [], [], []
for spec in specs:
    s, ts = spec.split(":")
    for t in ts.split(","):
        task = load_task(s, int(t))
        env = make_env(task)
        for e in eps:
            env.seed(e)
            obs = env.reset()
            if task.init_states is not None and len(task.init_states):
                obs = env.set_init_state(task.init_states[e % len(task.init_states)])
            for _ in range(10):
                obs, _, _, _ = env.step(DUMMY_ACTION)
            frames.append(np.array(obs["agentview_image"])); names.append(f"{s}:{t}:{e}"); instr.append(task.instruction)
        env.close()
        print(s, t, task.instruction, flush=True)
np.savez_compressed(out, frames=np.stack(frames), names=np.array(names), instr=np.array(instr))
