"""Two bubblewrap sandboxes. Both hide every home and shared folder and mount back only what is listed here.

  agent       : workspace (rw), Claude settings of this session (rw), Python env, model cache. Network on.
                No simulator, no repository, no other session, no SLURM socket.
  evaluation  : harness, the program, a throwaway copy of the library, the simulator (ro), an output folder (rw). Network off.
A new process namespace ends every background process when the sandbox ends.
"""

from __future__ import annotations

import os
from pathlib import Path

HOME = Path.home()
VENV = Path(os.environ.get("ABL_VENV", HOME / "ASPIRE-steer/aspire/code_as_steering/.venv"))
SIM = Path(os.environ.get("ABL_SIM", HOME / "ASPIRE/aspire/sim/cap/third_party"))
HF_HUB = Path(os.environ.get("ABL_HF_HUB", HOME / ".cache/huggingface/hub"))
LIBERO_CONFIG = Path(os.environ.get("LIBERO_CONFIG_PATH", HOME / ".libero"))
CLAUDE = Path(os.environ.get("ABL_CLAUDE", HOME / ".local/bin/claude"))
BWRAP = os.environ.get("ABL_BWRAP", "bwrap")
HIDE = ["/home", "/tc1home", "/tc1share1", "/tc1share2", "/tc1share3", "/scratch-shared", "/root", "/mnt", "/media", "/run", "/tmp", "/var/tmp"]
INSIDE = Path("/home/agent")
WORK = INSIDE / "work"
PASS = ("LANG", "LC_ALL", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES", "CUDA_HOME", "SSL_CERT_FILE")


def base(extra_env: dict[str, str]) -> list[str]:
    cmd = [BWRAP, "--die-with-parent", "--unshare-pid", "--unshare-ipc", "--ro-bind", "/", "/", "--dev-bind", "/dev", "/dev", "--proc", "/proc"]
    hidden = list(HIDE)
    if not any(HOME.is_relative_to(h) for h in hidden):
        hidden.append(str(HOME))
    for h in hidden:
        if Path(h).is_dir() and not Path(h).is_symlink():
            cmd += ["--tmpfs", h]
    resolv = Path("/etc/resolv.conf").resolve()                          # DNS file, when it lives in a hidden folder
    if resolv.exists() and any(resolv.is_relative_to(h) for h in hidden):
        cmd += ["--ro-bind", str(resolv), str(resolv)]
    python = (VENV / "bin" / "python").resolve()                         # the interpreter lives outside the environment folder
    for path in dict.fromkeys([VENV, python.parents[1], python.parents[1].parent, HF_HUB]):
        if path.exists() and any(path.is_relative_to(h) for h in hidden):
            cmd += ["--ro-bind", str(path), str(path)]
    env = {k: os.environ[k] for k in PASS if k in os.environ}
    env |= {"HOME": str(INSIDE), "USER": "agent", "PATH": f"{VENV}/bin:/usr/local/bin:/usr/bin:/bin", "TERM": "dumb", "HF_HOME": str(HF_HUB.parent),
            "HF_HUB_CACHE": str(HF_HUB), "HF_HUB_OFFLINE": "1", "MUJOCO_GL": "egl", "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1", "PYTHONDONTWRITEBYTECODE": "1",
            "TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1"} | extra_env
    cmd += ["--clearenv"]
    for k, v in env.items():
        cmd += ["--setenv", k, v]
    return cmd


def agent(work: Path, claude_dir: Path, command: list[str]) -> list[str]:
    exe = CLAUDE.resolve()
    inside_exe = INSIDE / "bin" / "claude"
    env = {"CLAUDE_CONFIG_DIR": str(INSIDE / "claude"), "DISABLE_AUTOUPDATER": "1", "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
           "BASH_DEFAULT_TIMEOUT_MS": "600000", "BASH_MAX_TIMEOUT_MS": "1800000", "PYTHONPATH": f"{WORK}:{WORK}/library"}
    return base(env) + ["--bind", str(work), str(WORK), "--bind", str(claude_dir), str(INSIDE / "claude"), "--ro-bind", str(exe), str(inside_exe),
                        "--chdir", str(WORK)] + [str(inside_exe) if c == "claude" else c for c in command]


def evaluation(harness: Path, library: Path, evaluator: Path, out: Path, args: list[str], program: Path | None = None) -> list[str]:
    """`library` and `program` are throwaway copies: a program may write caches next to its code."""
    cmd = base({"LIBERO_CONFIG_PATH": str(INSIDE / "libero_config"), "NUMBA_CACHE_DIR": "/tmp/numba", "MPLCONFIGDIR": "/tmp/mpl"})
    cmd += ["--unshare-net", "--ro-bind", str(harness), str(WORK / "harness"), "--bind", str(library), str(WORK / "library"),
            "--ro-bind", str(evaluator), str(INSIDE / "eval" / "evaluate.py"), "--bind", str(out), str(INSIDE / "out"),
            "--ro-bind", str(LIBERO_CONFIG), str(INSIDE / "libero_config"), "--ro-bind", str(SIM), str(SIM)]
    if program is not None:
        cmd += ["--bind", str(program), str(WORK / "submission")]
    return cmd + ["--chdir", str(WORK), f"{VENV}/bin/python", str(INSIDE / "eval" / "evaluate.py"), "--root", str(WORK), "--out", str(INSIDE / "out"), *args]
