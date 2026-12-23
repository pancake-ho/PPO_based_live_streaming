"""Adapt baseline observations and actions to the shared playback simulator."""

from collections import deque

import numpy as np
import torch

from baseline.config.settings import ALVS_HISTORY, NUM_FEATURES, TCLIVI_HISTORY
from baseline.environment.tclivi import history_features
from baseline.models import alvs, tclivi
from proposed.config.scenario import RATES
from proposed.environment.dash import nearest_rep
from proposed.evaluation.policy import load_actor


class BufferPolicy:
    def reset(self):
        pass

    def act(self, state, env):
        ratio = state[1] / env.t_buffer
        index = 0 if ratio < 0.5 else 1 if ratio < 1 else 2 if ratio < 2 else -1
        return env.quality_levels[min(index, len(env.quality_levels) - 1)], 1, 0


class ALVSPolicy:
    def __init__(self, path, device):
        self.actor = load_actor(alvs.Actor(), path, device)
        self.device = device

    def reset(self):
        self.last = 1
        self.throughput = deque([0.0] * ALVS_HISTORY, maxlen=ALVS_HISTORY)
        self.download = deque([0.0] * ALVS_HISTORY, maxlen=ALVS_HISTORY)

    @torch.no_grad()
    def act(self, state, env):
        if env.k_j:
            bits = env.bitrate_map[env.k_j[-1]] * 1e6 * env.t_i
            self.throughput.append(bits / (env.l_i[-1] + 1e-9))
            self.download.append(env.l_i[-1])
        tau, buffer = state
        inputs = {
            "throughput_history": np.asarray(self.throughput) / 1e7,
            "download_time_history": np.asarray(self.download) / 10,
            "next_chunk_sizes": [rate * env.t_i / 8 for rate in RATES.values()],
            "other_features": [
                buffer / 10,
                tau / 10,
                RATES[self.last] / 5,
                1 - len(env.k_j) / env.num_chunks,
            ],
        }
        q, s = self.actor(
            {
                k: torch.as_tensor(
                    v, dtype=torch.float32, device=self.device
                ).unsqueeze(0)
                for k, v in inputs.items()
            }
        )
        self.last = int(q.argmax()) + 1
        return nearest_rep(self.last, env.bitrate_map), int(s.argmax()), 0


class HistoryPolicy:
    """The target-buffer and three-head variants have incompatible weights."""

    def __init__(self, path, device, *, legacy=False):
        self.legacy = legacy
        self.device = device
        self.length = 48 if legacy else TCLIVI_HISTORY
        model = tclivi.TargetBufferActor() if legacy else tclivi.Actor()
        self.actor = load_actor(model, path, device)

    def reset(self):
        self.history = deque(
            np.zeros((self.length, NUM_FEATURES), np.float32), maxlen=self.length
        )
        self.last = 1

    @torch.no_grad()
    def act(self, state, env):
        if self.legacy:
            tau, buffer = state
            download = env.l_i[-1] if env.l_i else 0.0
            stall = env.d_i[-1] if env.d_i else 0.0
            self.history.append(
                [
                    download / env.t_i,
                    RATES[self.last] * env.t_i / 8,
                    stall / env.t_i,
                    buffer / env.t_buffer,
                    tau / env.t_buffer,
                    self.last / 20,
                ]
            )
        elif env.k_j:
            i = len(env.k_j) - 1
            buffer = env.calculate_remaining_play_time(env.u_i[i], i + 1)
            self.history.append(history_features(env, i, self.last, buffer))
        history = torch.as_tensor(
            np.asarray(self.history), device=self.device, dtype=torch.float32
        ).unsqueeze(0)
        if self.legacy:
            level, target = divmod(int(self.actor(history).argmax()), 2)
            self.last = level + 1
            speed = 0 if state[1] < 1 + target else 2 if state[1] > 3 + target else 1
            skip = 0
        else:
            q, s, x = self.actor(history)
            self.last = int(q.argmax()) + 1
            speed, skip = int(s.argmax()), int(x.argmax())
        return nearest_rep(self.last, env.bitrate_map), speed, skip
