"""Train and evaluate joint bitrate, speed and skip control."""

import argparse
from pathlib import Path

from proposed.config.cli import eval_parser, train_parser, validate
from proposed.run.runtime import prepare


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    train_parser(sub)
    eval_parser(sub).add_argument("--actor", type=Path, required=True)
    p.set_defaults(method="proposed")
    args = p.parse_args(argv)
    validate(p, args)
    if args.command == "train":
        from proposed.training.train import train

        train(args, prepare(args))
    else:
        from proposed.evaluation.policy import PPOPolicy
        from proposed.evaluation.runner import evaluate

        policy = PPOPolicy(args.actor, args.device)
        evaluate(args, prepare(args), {"proposed": policy})


if __name__ == "__main__":
    main()
