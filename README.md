# Low-Latency Live Streaming with PPO

A live player that falls behind can lower the bitrate, speed up playback or skip a chunk. Each choice changes what the viewer sees and how much video remains in the buffer. This project trains a single PPO policy to choose all three actions and compares it with controllers that have fewer choices.

The [simulator](proposed/environment/simulator.py) tracks generation, transmission and playback on the same timeline. At each decision, the [actor](proposed/models/policy.py) observes live latency and buffered playback time in seconds. Its three heads select a target bitrate, a speed (0.9×, 1.0× or 1.1×) and whether to skip. A skipped chunk consumes no transmission time.

## Run a CPU example

From the repository root with Python 3.10+ and a virtual environment, run a short training job and compare the resulting actor with a buffer heuristic on two videos.

```bash
python -m pip install -r requirements.txt
python -m proposed.run train --device cpu --episodes 20 --chunks 100 --out runs/demo
python -m baseline.run compare --proposed runs/demo/actor.pth \
  --datasets bbb sintel --snrs 25 35 45 --paired --out runs/comparison
```

Open `runs/comparison/sweep_1.png` for the first video. The [plots](proposed/plot/sweep.py) show played bitrate, skip fraction, cumulative stall and live latency. The two videos, three SNR values and two methods produce 12 rows in `metrics.csv`. This example exercises the pipeline. A short run may learn to skip every chunk, so check `played_chunks` before interpreting low stall times.

Every run requires a fresh `--out` directory. The runner records arguments, versions, device and Git revision when available in `config.json`. Training writes `training.csv`, `actor.pth` and `critic.pth`. These weights exclude optimizer and random generator state. Evaluation accepts an actor state dictionary or a checkpoint with an `actor` key. Select `--device cuda` explicitly for GPU runs.

## Compare controllers

| Method | Decisions | Implementation |
| --- | --- | --- |
| `proposed` | Bitrate, speed, skip | [Joint PPO](proposed/training/ppo.py) |
| `buffer` | Bitrate | [Buffer thresholds](baseline/evaluation/policies.py), no training |
| `bitrate` | Bitrate | PPO with normal speed and no skips |
| `skip` | Bitrate, skip | PPO with normal speed |
| `alvs` | Bitrate, speed | [Asynchronous actor-critic](baseline/training/alvs.py) with throughput and download history |
| `tclivi` | Bitrate, speed, skip | [History-based PPO](baseline/training/tclivi.py) with 10 × 6 inputs |
| `target` | Bitrate, target buffer | [Legacy actor](baseline/models/tclivi.py) with 48 × 6 inputs, evaluation only |

The two PPO ablations reuse the joint trainer. The ALVS and TCLiVi variants adapt their observations to the same simulator. Use method names when loading older weights because earlier scripts used inconsistent baseline numbers.

```bash
python -m baseline.run train --method bitrate --episodes 2 --out runs/bitrate
python -m baseline.run train --method skip --episodes 2 --out runs/skip
python -m baseline.run train --method alvs --episodes 2 --chunks 32 --workers 2 --out runs/alvs
python -m baseline.run train --method tclivi --episodes 4 --out runs/tclivi

python -m baseline.run compare --proposed runs/demo/actor.pth \
  --bitrate runs/bitrate/actor.pth --skip runs/skip/actor.pth \
  --alvs runs/alvs/actor.pth --tclivi runs/tclivi/actor.pth \
  --datasets bbb elephants forest sintel tears swiss --paired --snrs 25 35 --out runs/all
```

These short commands check all training paths. TCLiVi needs at least 1,024 transitions for an update. ALVS uses three workers by default and scheduling can affect reproducibility. The comparison always includes `buffer`. Supply only the actors you want to compare. Use `--target PATH` for a legacy target-buffer model.

For a single controller or a sweep over initial buffer sizes, use `eval`.

```bash
python -m proposed.run eval --actor runs/demo/actor.pth --datasets synthetic --buffers 2 4 8 --out runs/buffers
python -m baseline.run eval --method bitrate --actor runs/bitrate/actor.pth --datasets forest --out runs/forest
```

## How to interpret an evaluation

- **Video quality.** A learned policy selects one of 20 training rates. The [DASH adapter](proposed/environment/dash.py) finds the closest available bitrate in kbps for the selected video. Ties go to the lower bitrate, then the lower representation ID. For example, a 1,032 kbps target on Tears of Steel selects 1,005 kbps (ID 2). See the [six video ladders](data/README.md).
- **Channel conditions.** With `--paired`, policies see the same channel capacity at the same interval for each scenario and episode, even if they skip different chunks. The default samples only requested intervals. Keep dataset order fixed because it affects episode seeds. Use `--episodes` to average multiple episodes per row.
- **Playback metrics.** `avg_quality` is the mean played bitrate in Mbps, or zero if nothing played. `total_stall` sums stalled seconds. `live_latency` averages latency at decision times. `avg_speed` includes every selected speed, including skipped decisions. Read these alongside `skip_rate`, `played_chunks` and `skipped_chunks`.
- **Reward.** The simulator uses the squared quality index and clips rewards to ±20. The quality, stall, skip and delay weights are (1, 30, 100, 0.5) in training and (1, 300, 100, 1) in evaluation. Representation IDs depend on the dataset. Compare physical playback metrics across videos and avoid comparing raw returns across ladders or training objectives.

## Research scope

This code accompanies the research project *Timeline-Aware Joint Control of Latency and Stalls for Low-Latency Live Streaming*. The manuscript uses four rates for synthetic experiments and a separate 20-rate Big Buck Bunny setup. The current simulation trains on 20 levels from 0.045 to 4.219 Mbps, with 300 two-second chunks by default. The cross-video mapping extends the earlier evaluation code. The examples above do not reproduce manuscript scores.

The refactor keeps the original PPO update, including the next-step terminal mask in advantage estimation and the active heads' log probabilities on skipped steps. These details matter when comparing with the manuscript's skip-aware objective. The [GStreamer prototype](proposed/transport/README.md) has its own four-rate actor and runs separately.

## Code and tests

Both [proposed](proposed/) and [baseline](baseline/) use `run/` for commands, `config/` for arguments and defaults, `environment/` for dynamics or observations, `models/` for networks, `training/` for updates and `evaluation/` for inference. The [shared runner](proposed/evaluation/runner.py) evaluates all controllers. Start with [scenario defaults](proposed/config/scenario.py) and [PPO settings](proposed/config/policy.py) to change an experiment.

```bash
python -m unittest discover -s tests -v
python -m baseline.run compare --help
```

The [tests](tests/) cover a recorded playback trace, all 120 policy-level and video combinations, manifest conversion, policy heads, checkpoint compatibility, control messages and a CPU train-to-plot run. The [original source tree](https://github.com/pancake-ho/PPO_based_live_streaming/tree/34f531679e42139edb53039c59f9c6f7587934d2) preserves earlier scripts and figures.
