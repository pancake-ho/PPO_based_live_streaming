"""Shared trajectory collection for joint PPO, ablations and the history encoder."""

import csv
from pathlib import Path

import torch

from proposed.config.scenario import TRAIN_REWARD
from proposed.environment.simulator import StreamingEnv

from .ppo import PPO


def save_pair(out: Path, actor, critic, step):
    for name, model in (("actor", actor), ("critic", critic)):
        path = out / (f"{name}_{step}.pth" if step else f"{name}.pth")
        torch.save(model.state_dict(), path)


def build_ppo(args):
    env = StreamingEnv(
        num_chunks=args.chunks, t_buffer=args.buffer, snr_db=args.snr, **TRAIN_REWARD
    )
    return env, PPO(args.method, args.device)


def train(args, out, build=build_ppo, update_after=1):
    """History PPO accumulates complete episodes up to its update threshold."""
    env, agent = build(args)
    updates = 0
    with (out / "training.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "episode",
                "return",
                "chunks",
                "skipped",
                "stall_s",
                "speed",
                "quality_level",
                "updates",
            ]
        )
        for episode in range(1, args.episodes + 1):
            state = env.reset()
            total = 0.0
            for _ in range(env.num_chunks):
                action, *params = agent.select_action(state)
                next_state, reward, done, _ = env.step(action)
                agent.store_experience(state, action, reward, next_state, done, *params)
                state = next_state
                total += reward
                if done:
                    break
            if len(agent.states) >= update_after:
                agent.update()
                agent.clear_memory()
                updates += 1
            writer.writerow(
                [
                    episode,
                    total,
                    len(env.x_j),
                    sum(env.x_j),
                    env.get_total_stall_time(),
                    env.get_average_speed(),
                    env.get_average_quality(),
                    updates,
                ]
            )
            if episode % 100 == 0 or episode == args.episodes:
                print(f"episode={episode} return={total:.3f} updates={updates}")
                f.flush()
            if episode % args.save_every == 0 and updates:
                save_pair(out, agent.actor, agent.critic, episode)
    if not updates:
        raise ValueError("No update performed. Increase the episode count.")
    save_pair(out, agent.actor, agent.critic, None)
