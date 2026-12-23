"""Device checks, seed control and isolated run directories."""

import json
import platform
import subprocess
from pathlib import Path

import numpy as np
import torch

from proposed.config.scenario import EVAL_REWARD, TRAIN_REWARD


def seed_all(seed: int):
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def prepare(args):
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA requested but unavailable. Select --device cpu for a CPU run."
        )
    seed_all(args.seed)
    root = Path(__file__).resolve().parents[2]

    def git(*cmd):
        r = subprocess.run(
            ["git", "-C", str(root), *cmd], capture_output=True, text=True
        )
        return r.stdout.strip() if r.returncode == 0 else None

    try:
        revision = git("rev-parse", "HEAD") if (root / ".git").exists() else None
        dirty = bool(git("status", "--porcelain")) if revision else None
    except FileNotFoundError:
        revision = dirty = None
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    config = {
        **vars(args),
        "python": platform.python_version(),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
        "reward": TRAIN_REWARD if args.command == "train" else EVAL_REWARD,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "commit": revision,
        "dirty": dirty,
    }
    (out / "config.json").write_text(json.dumps(config, indent=2, default=str) + "\n")
    return out
