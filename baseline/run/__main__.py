from baseline.config.cli import ACTORS, parse
from proposed.run.runtime import prepare


def policy(name, path, device):
    from baseline.evaluation.policies import ALVSPolicy, BufferPolicy, HistoryPolicy
    from proposed.evaluation.policy import PPOPolicy

    if name == "buffer":
        return BufferPolicy()
    if name == "alvs":
        return ALVSPolicy(path, device)
    if name in ("tclivi", "target"):
        return HistoryPolicy(path, device, legacy=name == "target")
    return PPOPolicy(path, device, name)


def main(argv=None):
    args = parse(argv)
    if args.command == "train":
        from proposed.training.train import train

        if args.method == "alvs":
            from baseline.training.alvs import train as train_alvs

            train_alvs(args, prepare(args))
        elif args.method == "tclivi":
            from baseline.training.tclivi import build_history_policy
            from proposed.config.policy import NUM_STEPS

            train(args, prepare(args), build_history_policy, NUM_STEPS)
        else:
            train(args, prepare(args))
        return
    from proposed.evaluation.runner import evaluate

    if args.command == "compare":
        paths = {"proposed": args.proposed, "buffer": None}
        paths.update(
            {name: getattr(args, name) for name in ACTORS if getattr(args, name)}
        )
    else:
        paths = {args.method: args.actor}
    policies = {name: policy(name, path, args.device) for name, path in paths.items()}
    evaluate(args, prepare(args), policies)


if __name__ == "__main__":
    main()
