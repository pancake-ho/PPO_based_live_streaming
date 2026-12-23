"""Select controllers by name, independent of paper numbering."""

import argparse
from pathlib import Path

from proposed.config.cli import eval_parser, positive_int, train_parser, validate
from proposed.config.policy import MAX_EPISODES, NUM_STEPS

from .settings import MAX_GLOBAL_EPISODES

TRAINABLE = ("bitrate", "skip", "alvs", "tclivi")
ACTORS = (*TRAINABLE, "target")


def parse(argv):
    p = argparse.ArgumentParser(
        description="Train baselines or compare actors on common streams"
    )
    sub = p.add_subparsers(dest="command", required=True)
    train = train_parser(sub)
    train.set_defaults(episodes=None)
    train.add_argument("--method", required=True, choices=TRAINABLE)
    train.add_argument("--workers", type=positive_int, help="ALVS only, default 3")
    check = eval_parser(sub)
    check.add_argument("--method", required=True, choices=("buffer", *ACTORS))
    check.add_argument("--actor", type=Path)
    compare = eval_parser(sub, "compare")
    compare.add_argument("--proposed", type=Path, required=True)
    for method in ACTORS:
        compare.add_argument("--" + method, type=Path, help=f"{method} actor weights")
    args = p.parse_args(argv)
    validate(p, args)
    if args.command == "train":
        if args.workers and args.method != "alvs":
            p.error("--workers is specific to ALVS")
        if args.method == "alvs":
            args.workers = args.workers or 3
        args.episodes = args.episodes or (
            MAX_GLOBAL_EPISODES if args.method == "alvs" else MAX_EPISODES
        )
        if args.method == "tclivi" and args.episodes * args.chunks < NUM_STEPS:
            p.error(f"TCLiVi requires at least {NUM_STEPS} transitions to update")
    elif args.command == "eval" and bool(args.actor) != (args.method != "buffer"):
        p.error("provide --actor for learned policies only")
    return args
