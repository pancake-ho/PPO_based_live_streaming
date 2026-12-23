"""Run seeded sweeps with optional channel alignment across policies."""

import csv
from itertools import product

import numpy as np

from proposed.config.scenario import EVAL_REWARD
from proposed.environment.dash import load_video
from proposed.environment.simulator import StreamingEnv
from proposed.run.runtime import seed_all


def episode(video, policy, buffer, snr, seed, paired=False):
    seed_all(seed)
    env = StreamingEnv(
        num_chunks=video.chunks,
        t_i=video.duration,
        t_buffer=buffer,
        rates=video.rates,
        snr_db=snr,
        paired=paired,
        **EVAL_REWARD,
    )
    state = env.reset()
    policy.reset()
    latency = []
    total = 0.0
    for _ in range(env.num_chunks):
        latency.append(float(state[0]))
        state, r, done, _ = env.step(policy.act(state, env))
        total += r
        if done:
            break
    skipped, played = env.get_skip_statistics()
    if not done or skipped + played != video.chunks or not np.isfinite(env.l_i).all():
        raise RuntimeError(f"Incomplete transmission for {video.name} seed={seed}")
    stats = dict(
        played_chunks=played,
        skipped_chunks=skipped,
        avg_quality=env.mean_bitrate(),
        skip_rate=skipped / video.chunks,
        total_stall=env.get_total_stall_time(),
        live_latency=float(np.mean(latency)),
        avg_speed=env.get_average_speed(),
        episode_return=total,
    )
    if not all(np.isfinite(x) for x in stats.values()):
        raise ValueError("Non-finite episode metrics")
    return stats


def evaluate(args, out, policies):
    rows = []
    for i, name in enumerate(args.datasets):
        video = load_video(name)
        for buffer, snr in product(args.buffers, args.snrs):
            for method, policy in policies.items():
                runs = [
                    episode(
                        video,
                        policy,
                        buffer,
                        snr,
                        args.seed + 1000 * i + ep,
                        args.paired,
                    )
                    for ep in range(args.episodes)
                ]
                means = {key: float(np.mean([r[key] for r in runs])) for key in runs[0]}
                rows.append(
                    dict(
                        dataset=name,
                        buffer_s=buffer,
                        snr_db=snr,
                        method=method,
                        **means,
                    )
                )
                print(
                    f"{name} {method} buffer={buffer:g}s snr={snr:g}dB played={means['played_chunks']:g}/{video.chunks} bitrate={means['avg_quality']:.3f}Mbps stall={means['total_stall']:.3f}s"
                )
    with (out / "metrics.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    from proposed.plot.sweep import plot

    plot(rows, out)
