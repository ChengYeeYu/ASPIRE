"""Roll out the frozen SmolVLA (lerobot/smolvla_libero) in LIBERO / LIBERO-PRO, the way lerobot's LIBERO eval does.

Observation: agentview and wrist images 256x256, rotated 180 degrees; state = eef position, eef axis-angle, gripper qpos (8).
Episode: init state `episode % n_init_states`, 10 no-op steps, then policy actions until success or the suite's step limit.
"""

from __future__ import annotations

import math
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")   # LIBERO init-state files are pickled numpy arrays

CHECKPOINT = "lerobot/smolvla_libero"
MAX_STEPS = {"libero_spatial": 280, "libero_object": 280, "libero_goal": 300, "libero_10": 520, "libero_90": 400}
DUMMY_ACTION = [0, 0, 0, 0, 0, 0, -1]
SIZE = 256


def max_steps(suite: str) -> int:
    base = next((k for k in sorted(MAX_STEPS, key=len, reverse=True) if suite == k or suite.startswith(k + "_")), None)
    return MAX_STEPS.get(base, 500)


def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """robosuite quaternion (x, y, z, w) to axis-angle, as lerobot's LiberoProcessorStep."""
    w = float(np.clip(quat[3], -1.0, 1.0))
    den = math.sqrt(max(1.0 - w * w, 0.0))
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return quat[:3] * 2.0 * math.acos(w) / den


def bddl_language(path: str, default: str) -> str:
    """The instruction written in the BDDL file (LIBERO-PRO puts its language perturbations there)."""
    m = re.search(r"\(:language\s+([^)]*)\)", Path(path).read_text())
    return m.group(1).strip() if m else default


@dataclass
class Task:
    suite: str
    task_id: int
    name: str
    instruction: str
    bddl: str
    init_states: np.ndarray | None = field(repr=False)


def load_task(suite: str, task_id: int) -> Task:
    from libero import benchmark                     # lazy: the offline lab runs where LIBERO is not installed
    from libero.utils import get_libero_path

    ts = benchmark.get_benchmark_dict()[suite]()
    t = ts.get_task(task_id)
    bddl = str(Path(get_libero_path("bddl_files")) / t.problem_folder / t.bddl_file)
    try:
        init = ts.get_task_init_states(task_id)
    except (FileNotFoundError, OSError):
        init = None
    # The policy was trained on the benchmark's task language. LIBERO-PRO writes its perturbed instruction in the BDDL file:
    # *_lan (paraphrase) and *_task (a new goal: the registry keeps the trained wording, the BDDL states the new task).
    instruction = bddl_language(bddl, t.language) if suite.endswith(("_lan", "_task")) else t.language
    return Task(suite, task_id, t.name, instruction, bddl, init)


class Policy:
    """SmolVLA with lerobot's pre/post processors. `hooks` is filled by harness.hooks."""

    def __init__(self, checkpoint: str = CHECKPOINT, device: str = "cuda", n_action_steps: int | None = None):
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        self.policy = SmolVLAPolicy.from_pretrained(checkpoint).to(device).eval()
        if n_action_steps:                       # replan more often than the trained 50-step chunks
            self.policy.config.n_action_steps = n_action_steps
        self.pre, self.post = make_pre_post_processors(self.policy.config, pretrained_path=checkpoint)
        self.device = device

    def reset(self) -> None:
        self.policy.reset()

    def chunk_due(self) -> bool:
        """True when the next act() computes a new action chunk (runs the VLM on the current observation)."""
        return len(self.policy._queues["action"]) == 0

    @staticmethod
    def batch(obs: dict, instruction: str) -> dict:
        """The raw lerobot batch for one observation (before the preprocessor)."""
        def img(key):
            a = np.ascontiguousarray(obs[key][::-1, ::-1])           # rotate 180 degrees
            return torch.from_numpy(a).permute(2, 0, 1).float().div(255).unsqueeze(0)
        state = np.concatenate([obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]])
        return {"observation.images.image": img("agentview_image"), "observation.images.image2": img("robot0_eye_in_hand_image"),
                "observation.state": torch.from_numpy(state).float().unsqueeze(0), "task": [instruction]}

    @torch.no_grad()
    def act(self, obs: dict, instruction: str) -> np.ndarray:
        action = self.policy.select_action(self.pre(self.batch(obs, instruction)))
        return self.post(action).squeeze(0).float().cpu().numpy()


def _internal() -> bool:
    return os.environ.get("STEER_INTERNAL") == "1"


def make_env(task: Task) -> OffScreenRenderEnv:
    from libero.envs import OffScreenRenderEnv

    env = OffScreenRenderEnv(bddl_file_name=task.bddl, camera_heights=SIZE, camera_widths=SIZE, control_freq=20)
    env.reset()
    return env


def run_episode(env: OffScreenRenderEnv, policy: Policy, task: Task, episode: int, on_step=None, program=None,
                steering=None, introspect=None, trace: bool = False, ctx=None, save_obs: bool = False) -> dict:
    """One episode.

    program(t, obs, internals) -> list of steering terms (see harness.hooks.Steering.set), called before every new action chunk;
    `internals` is the introspection summary of the previous chunk (None for the first, or without `introspect`). Requires
    `steering`. on_step(t, obs, action) may return a replacement action (action-level programs).
    trace=True adds "trace": every chunk (time, steering terms, internals) and every 5th step (eef position, gripper, action).
    ctx (harness.library.Context): its instruction is what the VLA receives, ctx.t follows the step, ctx.logs go into the trace.
    save_obs=True adds "obs": the raw observation at every chunk start and every executed action (for harness.lab and adapters).
    """
    saved = {"t": [], "agentview_image": [], "robot0_eye_in_hand_image": [], "robot0_eef_pos": [], "robot0_eef_quat": [],
             "robot0_gripper_qpos": [], "actions": []}
    chunks, steps_log, internals = [], [], None
    if introspect is not None:
        introspect.reset()
    policy.reset()
    env.seed(episode)
    obs = env.reset()
    if task.init_states is not None and len(task.init_states):
        obs = env.set_init_state(task.init_states[episode % len(task.init_states)])
    for _ in range(10):
        obs, _, _, _ = env.step(DUMMY_ACTION)
    for robot in env.robots:
        robot.controller.use_delta = True
    t0, success, steps = time.time(), False, 0
    for steps in range(1, max_steps(task.suite) + 1):
        if ctx is not None:
            ctx.t = steps
        due = policy.chunk_due()
        terms = []
        if due and program is not None:
            # internal-only mode: the program reads a copy, so editing the observation cannot reach the VLA
            seen = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in obs.items()} if _internal() else obs
            terms = program(steps, seen, internals) or []
            steering.set(terms)
        if due and introspect is not None:
            introspect.begin_chunk(steps)
        if due and save_obs:
            saved["t"].append(steps)
            for k in ("agentview_image", "robot0_eye_in_hand_image", "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"):
                saved[k].append(np.array(obs[k]))
        instruction = task.instruction if ctx is None else ctx.instruction
        if _internal() and instruction != task.instruction:
            raise PermissionError("internal-only mode: the instruction must reach the VLA unchanged")
        action = policy.act(obs, instruction)
        if due and introspect is not None:
            internals = introspect.end_chunk()
        if due and trace:
            chunks.append({"t": steps, "steering": [(w, l, round(float(s), 3)) for w, l, _, s in terms], "internals": internals})
        if trace and steps % 5 == 1:
            steps_log.append({"t": steps, "eef": [round(float(x), 3) for x in obs["robot0_eef_pos"]],
                              "gripper": round(float(obs["robot0_gripper_qpos"][0]), 4),
                              "action": [round(float(x), 3) for x in action]})
        if on_step is not None:
            replaced = on_step(steps, obs, action)
            if replaced is not None and _internal():
                raise PermissionError("internal-only mode: on_step may observe but not replace the VLA's actions")
            action = action if replaced is None else replaced
        if save_obs:
            saved["actions"].append(np.array(action, dtype=np.float32))
        obs, _, done, _ = env.step(action.tolist())
        if env.check_success():
            success = True
            break
        if done:
            break
    if steering is not None and program is not None:
        steering.clear()
    out = {"episode": episode, "success": success, "steps": steps, "seconds": round(time.time() - t0, 1)}
    if trace:
        out["trace"] = {"chunks": chunks, "steps": steps_log, "log": [] if ctx is None else ctx.logs}
    if save_obs:
        out["obs"] = {k: np.stack(v) for k, v in saved.items()}
    return out


def parse_episodes(spec: str) -> list[int]:
    """'0-19', '5' or a comma list of either ('0-4,7,9')."""
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out
