"""Shared arguments for both entry points."""

import argparse
from math import isfinite
from pathlib import Path

from proposed.config.policy import MAX_EPISODES, NUM_STEPS
from proposed.config.scenario import BUFFER, CHUNKS, DATASETS, SNR


def positive_int(value):
    i = int(value)
    if i < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return i


def finite(value):
    v = float(value)
    if not isfinite(v):
        raise argparse.ArgumentTypeError("expected a finite value")
    return v


def positive(value):
    v = finite(value)
    if v <= 0:
        raise argparse.ArgumentTypeError("expected a positive value")
    return v


def common(sub, command, help):
    p = sub.add_parser(command, help=help)
    p.add_argument("--out", type=Path, required=True, help="new run directory")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--episodes",
        type=positive_int,
        default=MAX_EPISODES if command == "train" else 1,
    )
    return p


def train_parser(sub):
    p = common(sub, "train", "train on the fixed 20-rate ladder")
    p.add_argument(
        "--chunks",
        type=int,
        default=CHUNKS,
        help=f"2 to {NUM_STEPS} chunks per episode",
    )
    p.add_argument("--buffer", type=positive, default=BUFFER)
    p.add_argument("--snr", type=finite, default=SNR)
    p.add_argument("--save-every", type=positive_int, default=5000)
    return p


def eval_parser(sub, command="eval"):
    p = common(sub, command, "evaluate on CSV rate ladders or a synthetic stream")
    p.add_argument(
        "--datasets",
        nargs="+",
        default=["bbb"],
        help="synthetic, " + ", ".join(DATASETS) + ", or CSV paths",
    )
    p.add_argument(
        "--paired",
        action="store_true",
        help="sample channel intervals even when a chunk is skipped",
    )
    p.add_argument("--buffers", nargs="+", type=positive, default=[BUFFER])
    p.add_argument("--snrs", nargs="+", type=finite, default=[SNR])
    return p


def validate(parser, args):
    if args.command == "train" and not 2 <= args.chunks <= NUM_STEPS:
        parser.error(f"expected 2..{NUM_STEPS} chunks")
    if not 0 <= args.seed < 2**32:
        parser.error("seed must fit in an unsigned 32-bit integer")
