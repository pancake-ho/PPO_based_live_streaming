from collections import deque

import numpy as np

from proposed.config.scenario import RATES
from proposed.environment.channel import WirelessChannel
from proposed.environment.playback import Playback


class ALVSEnv(Playback):
    def __init__(
        self,
        num_chunks=300,
        t_buffer=4,
        t_i=2,
        W1=1,
        W2=300,
        W3=100,
        W_tau=1,
        history_len=8,
        verbose=False,
        snr_db=35.0,
    ):

        self.num_chunks = num_chunks
        self.t_buffer = t_buffer
        self.t_i = t_i

        self.quality_levels = list(range(1, 21))
        self.max_quality = max(self.quality_levels)
        self.W1, self.W2, self.W3, self.W_tau = W1, W2, W3, W_tau

        self.playback_speeds = [0.9, 1.0, 1.1]
        self.num_speed_levels = len(self.playback_speeds)

        self.bitrate_map = dict(RATES)

        self.channel_model = WirelessChannel(gamma_dB=snr_db)
        self.verbose = verbose

        self.history_len = history_len
        self.reset()

    def reset(self):

        self.interval_capacities, self.actual_completion_times, self.chunk_actions = (
            {},
            {},
            {},
        )
        self.chunk_play_end_times = {}
        self.generated_chunk_times = {
            i: (i + 1) * self.t_i for i in range(self.num_chunks)
        }
        (
            self.u_i,
            self.p_i,
            self.d_i,
            self.k_j,
            self.speed_idx_j,
            self.l_i,
            self.x_j,
            self.received_chunks,
        ) = [], [], [], [], [], [], [], []
        self.tau_i = []
        self.current_chunk_idx = 0

        self.last_quality = 1
        self.throughput_history = deque([0] * self.history_len, maxlen=self.history_len)
        self.download_time_history = deque(
            [0] * self.history_len, maxlen=self.history_len
        )

        return self.get_state_for_decision(0)

    def step(self, action):
        k_i, speed_idx, x_i = action
        current_playback_speed = self.playback_speeds[speed_idx]
        chunk_idx = len(self.u_i)

        if chunk_idx >= self.num_chunks:
            last_valid_idx = self.num_chunks - 1
            if last_valid_idx < 0:
                return self.reset(), 0.0, True, {}
            current_state = self.get_state_for_decision(self.num_chunks)
            return current_state, 0.0, True, {}

        x_i = 0

        self.k_j.append(k_i)
        self.speed_idx_j.append(speed_idx)
        self.x_j.append(x_i)

        chunk_generation_time = self.generated_chunk_times.get(
            chunk_idx, (chunk_idx + 1) * self.t_i
        )
        prev_completion_time = 0.0
        if chunk_idx > 0:
            prev_idx = chunk_idx - 1
            prev_action_info = self.chunk_actions.get(prev_idx)
            if prev_action_info:
                prev_completion_time = self.actual_completion_times.get(prev_idx, 0.0)
                if prev_completion_time == float("inf"):
                    prev_completion_time = 0.0
        else:
            prev_completion_time = 0.0

        u_i = max(chunk_generation_time, prev_completion_time)
        if self.u_i:
            u_i = max(u_i, self.u_i[-1] + 1e-9)
        self.u_i.append(u_i)

        self.chunk_actions[chunk_idx] = {
            "k": k_i,
            "speed_idx": speed_idx,
            "speed": current_playback_speed,
            "x": x_i,
            "u": u_i,
        }

        l_i, completion_time = self._simulate_chunk_transmission(chunk_idx, k_i, u_i)
        if l_i != float("inf"):
            if chunk_idx not in self.received_chunks:
                self.received_chunks.append(chunk_idx)

        while len(self.l_i) <= chunk_idx:
            self.l_i.append(0.0)
        self.l_i[chunk_idx] = l_i
        self.actual_completion_times[chunk_idx] = completion_time

        chunk_size_bits = self.bitrate_map[k_i] * 1_000_000 * self.t_i
        throughput = chunk_size_bits / (l_i + 1e-9)
        self.throughput_history.append(throughput)
        self.download_time_history.append(l_i)

        p_i = float("inf")
        d_i = 0.0

        if l_i != float("inf"):
            ready_time = completion_time
            prev_played_idx = -1
            for j in range(chunk_idx - 1, -1, -1):
                action_info = self.chunk_actions.get(j)
                if action_info and j < len(self.p_i) and self.p_i[j] != float("inf"):
                    prev_played_idx = j
                    break

            if prev_played_idx != -1:
                prev_action_info = self.chunk_actions[prev_played_idx]
                prev_playback_speed = prev_action_info.get("speed", 1.0)
                prev_play_duration = self.t_i / prev_playback_speed
                prev_play_end_time = self.p_i[prev_played_idx] + prev_play_duration
                p_i = max(ready_time, prev_play_end_time)
                d_i = max(0, ready_time - prev_play_end_time)
            else:
                p_i = max(ready_time, self.t_buffer)
                d_i = max(0, ready_time - self.t_buffer)

        else:
            p_i = float("inf")
            d_i = float("inf")

        while len(self.p_i) <= chunk_idx:
            self.p_i.append(float("inf"))
        self.p_i[chunk_idx] = p_i
        while len(self.d_i) <= chunk_idx:
            self.d_i.append(0.0)
        self.d_i[chunk_idx] = d_i

        if p_i != float("inf"):
            play_duration = self.t_i / current_playback_speed
            self.chunk_play_end_times[chunk_idx] = p_i + play_duration

        tau_i = float("inf")
        if p_i != float("inf"):
            tau_i = p_i - chunk_idx * self.t_i

        while len(self.tau_i) <= chunk_idx:
            self.tau_i.append(float("inf"))
        self.tau_i[chunk_idx] = tau_i

        tau_i_plus_1 = float("inf")
        current_tau_i = self.tau_i[chunk_idx]
        current_d_i = self.d_i[chunk_idx]

        if current_tau_i != float("inf") and current_d_i != float("inf"):
            time_saved_or_lost = self.t_i - (self.t_i / current_playback_speed)
            tau_i_plus_1 = current_tau_i + max(0, current_d_i) - time_saved_or_lost

        last_complete_d_i = 0.0
        if chunk_idx > 0:
            last_played_idx = -1
            for j in range(chunk_idx - 1, -1, -1):
                action_info = self.chunk_actions.get(j)
                if (
                    action_info
                    and action_info.get("x", 0) == 0
                    and j < len(self.p_i)
                    and self.p_i[j] != float("inf")
                ):
                    last_played_idx = j
                    break
            if last_played_idx != -1 and last_played_idx < len(self.d_i):
                last_complete_d_i = self.d_i[last_played_idx]
                if last_complete_d_i == float("inf"):
                    last_complete_d_i = 0.0

        reward = self._get_reward(k_i, x_i, last_complete_d_i, tau_i_plus_1)

        self.last_quality = k_i

        self.current_chunk_idx += 1
        next_state = self.get_state_for_decision(self.current_chunk_idx)
        done = self.current_chunk_idx >= self.num_chunks
        return next_state, reward, done, {}

    def get_state_for_decision(self, target_chunk_idx):
        if target_chunk_idx >= self.num_chunks:
            return {
                "throughput_history": np.zeros(self.history_len, dtype=np.float32),
                "download_time_history": np.zeros(self.history_len, dtype=np.float32),
                "next_chunk_sizes": np.zeros(
                    len(self.quality_levels), dtype=np.float32
                ),
                "other_features": np.zeros(4, dtype=np.float32),
            }

        throughput_hist_norm = np.array(self.throughput_history) / 10_000_000
        download_time_hist_norm = np.array(self.download_time_history) / 10.0

        next_chunk_sizes = [
            (self.bitrate_map[q] * 1_000_000 * self.t_i) / 8
            for q in self.quality_levels
        ]
        next_chunk_sizes_norm = np.array(next_chunk_sizes) / 1_000_000

        chunk_generation_time = self.generated_chunk_times.get(
            target_chunk_idx, (target_chunk_idx + 1) * self.t_i
        )
        prev_completion = 0.0
        if target_chunk_idx > 0:
            prev_completion = self.actual_completion_times.get(
                target_chunk_idx - 1, 0.0
            )
            if prev_completion == float("inf"):
                prev_completion = self.u_i[-1] if self.u_i else 0.0

        u_i = max(chunk_generation_time, prev_completion)
        if self.u_i:
            u_i = max(u_i, self.u_i[-1] + 1e-9)

        n_i = -1
        for j in range(target_chunk_idx - 1, -1, -1):
            action_info = self.chunk_actions.get(j)
            if action_info:
                p_j = self.p_i[j]
                if p_j != float("inf") and p_j <= u_i:
                    n_i = j
                    break

        tau_i = self.t_buffer
        if n_i != -1:
            p_n_i = self.p_i[n_i]
            action_n = self.chunk_actions[n_i]
            v_n = action_n["speed"]

            sum_duration = 0.0
            for j in range(n_i):
                a_j = self.chunk_actions.get(j)
                if a_j and a_j.get("x", 0) == 0:
                    sum_duration += self.t_i / a_j["speed"]

            play_end_time_n = p_n_i + (self.t_i / v_n)
            current_stall = max(0.0, u_i - play_end_time_n)

            tau_i = p_n_i - sum_duration + current_stall
        else:
            tau_i = self.t_buffer

        remaining_buffer_time = self.calculate_remaining_play_time(
            u_i, target_chunk_idx
        )

        last_bitrate = self.bitrate_map[self.last_quality]

        chunks_remaining = self.num_chunks - target_chunk_idx

        safe_tau = tau_i if np.isfinite(tau_i) else 10.0
        safe_buffer = (
            remaining_buffer_time if np.isfinite(remaining_buffer_time) else 0.0
        )

        other_features = np.array(
            [
                safe_buffer / 10.0,
                safe_tau / 10.0,
                last_bitrate / 5.0,
                chunks_remaining / self.num_chunks,
            ],
            dtype=np.float32,
        )

        return {
            "throughput_history": throughput_hist_norm.astype(np.float32),
            "download_time_history": download_time_hist_norm.astype(np.float32),
            "next_chunk_sizes": next_chunk_sizes_norm.astype(np.float32),
            "other_features": other_features,
        }

    def _get_reward(self, k_i, x_i, last_complete_d_i, tau_i_plus_1):
        """Clip the level reward after stall, skip and delay penalties."""

        quality_reward = 0
        if x_i == 0:
            quality_reward = self.W1 * (k_i**2)

        stall_penalty = self.W2 * last_complete_d_i

        safe_tau = (
            tau_i_plus_1
            if (tau_i_plus_1 != float("inf") and tau_i_plus_1 > -100)
            else 10.0
        )
        delay_penalty = self.W_tau * (safe_tau - self.t_i * x_i) ** 2
        skip_penalty = self.W3 * x_i

        raw_reward = quality_reward - stall_penalty - delay_penalty - skip_penalty
        return max(min(raw_reward, 20), -20)
