from collections import deque

import numpy as np

from proposed.config.scenario import RATES
from proposed.environment.channel import WirelessChannel


class TCLiViEnv:
    """
    TCLivi Environment modified to support Unified Actions (Quality, Speed, Skip)
    and Unified Reward.
    """

    def __init__(
        self,
        num_chunks=300,
        t_buffer=4,
        t_i=2,
        W1=1.0,
        W2=30.0,
        W3=100.0,
        W_tau=0.5,
        history_len=10,
        verbose=False,
        snr_db=35.0,
    ):
        self.num_chunks, self.t_buffer, self.t_i = num_chunks, t_buffer, t_i

        self.quality_levels = list(range(1, 21))
        self.bitrate_map = dict(RATES)
        self.playback_speeds = [0.9, 1.0, 1.1]
        self.num_speed_levels = len(self.playback_speeds)

        self.W1, self.W2, self.W3, self.W_tau = W1, W2, W3, W_tau

        self.history_len = history_len
        self.num_history_features = 6
        self.chunk_history = deque(maxlen=self.history_len)

        self.channel_model = WirelessChannel(gamma_dB=snr_db)
        self.reset()

    def reset(self):
        self.interval_capacities, self.actual_completion_times, self.chunk_actions = (
            {},
            {},
            {},
        )
        self.generated_chunk_times = {
            i: (i + 1) * self.t_i for i in range(self.num_chunks)
        }

        self.u_i, self.p_i, self.d_i, self.l_i, self.tau_i = [], [], [], [], []
        self.k_j, self.speed_idx_j, self.x_j = [], [], []

        self.chunk_history.clear()
        for _ in range(self.history_len):
            self.chunk_history.append(
                np.zeros(self.num_history_features, dtype=np.float32)
            )

        self.state = np.array(self.chunk_history, dtype=np.float32)
        return self.state

    def _get_capacity_for_interval(self, i):
        if i < 0:
            return 0
        return self.interval_capacities.setdefault(
            i, self.channel_model.calculate_capacity(True)
        )

    def _simulate_chunk_transmission(self, chunk_idx, k_i, start_time):

        size_to_transmit = (self.bitrate_map[k_i] * 1_000_000 * self.t_i) / 8
        if size_to_transmit <= 1e-9:
            return 0.0, start_time

        transmitted_data, current_time, total_tx_time = 0.0, start_time, 0.0
        max_sim_time = start_time + 10 * self.num_chunks * self.t_i

        while transmitted_data < size_to_transmit and current_time < max_sim_time:
            interval_idx = int(current_time // self.t_i)
            capacity, interval_end_time = (
                self._get_capacity_for_interval(interval_idx),
                (interval_idx + 1) * self.t_i,
            )
            time_in_interval = interval_end_time - current_time
            if capacity <= 1e-9:
                total_tx_time += time_in_interval + 1e-9
                current_time += time_in_interval + 1e-9
                continue
            time_needed = (size_to_transmit - transmitted_data) / capacity
            time_this_interval = min(time_in_interval, time_needed)
            transmitted_data += capacity * time_this_interval
            total_tx_time += time_this_interval
            current_time += time_this_interval

        if current_time >= max_sim_time:
            return float("inf"), float("inf")
        return total_tx_time, start_time + total_tx_time

    def calculate_remaining_play_time(self, calculation_time, decision_chunk_idx):
        """Unified Buffer Calculation Logic"""
        remaining_current, future_buffered, playing_idx = 0.0, 0.0, -1

        for j in range(decision_chunk_idx):
            action_info = self.chunk_actions.get(j)
            if (
                action_info
                and action_info.get("x", 0) == 0
                and j < len(self.p_i)
                and self.p_i[j] != float("inf")
            ):
                play_start_time, chunk_speed = (
                    self.p_i[j],
                    action_info.get("speed", 1.0),
                )
                play_end_time = play_start_time + self.t_i / chunk_speed
                if play_start_time <= calculation_time < play_end_time:
                    remaining_current, playing_idx = (
                        max(0, play_end_time - calculation_time),
                        j,
                    )
                    break

        for j in range(playing_idx + 1, decision_chunk_idx):
            action_info = self.chunk_actions.get(j)

            if action_info and action_info.get("x", 0) == 0:
                if (
                    self.actual_completion_times.get(j, float("inf"))
                    <= calculation_time
                ):
                    if (
                        j < len(self.p_i) and self.p_i[j] > calculation_time
                    ) or j >= len(self.p_i):
                        future_buffered += self.t_i / action_info.get("speed", 1.0)
        return remaining_current + future_buffered

    def step(self, action_tuple):
        """
        Modified Step Function accepting (Quality, Speed, Skip)
        Aligned with Proposed Logic.
        """
        k_i, speed_idx, x_i = action_tuple
        current_playback_speed = self.playback_speeds[speed_idx]
        chunk_idx = len(self.u_i)

        if chunk_idx >= self.num_chunks:
            return self.reset(), 0.0, True, {}

        self.k_j.append(k_i)
        self.speed_idx_j.append(speed_idx)
        self.x_j.append(x_i)

        chunk_generation_time = self.generated_chunk_times.get(
            chunk_idx, (chunk_idx + 1) * self.t_i
        )
        prev_completion_time = 0.0
        if chunk_idx > 0:
            prev_info = self.chunk_actions.get(chunk_idx - 1)
            if prev_info and prev_info.get("x", 0) == 1:
                prev_completion_time = prev_info.get("u", 0.0)
            else:
                prev_completion_time = self.actual_completion_times.get(
                    chunk_idx - 1, 0.0
                )
                if prev_completion_time == float("inf"):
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

        l_i, completion_time = 0.0, u_i
        if x_i == 0:
            l_i, completion_time = self._simulate_chunk_transmission(
                chunk_idx, k_i, u_i
            )

        self.l_i.append(l_i)
        self.actual_completion_times[chunk_idx] = completion_time

        p_i, d_i = float("inf"), 0.0
        if x_i == 0 and l_i != float("inf"):
            ready_time = completion_time
            prev_played_idx = -1
            for j in range(chunk_idx - 1, -1, -1):
                a_info = self.chunk_actions.get(j)
                if (
                    a_info
                    and a_info.get("x", 0) == 0
                    and j < len(self.p_i)
                    and self.p_i[j] != float("inf")
                ):
                    prev_played_idx = j
                    break

            if prev_played_idx != -1:
                prev_end = (
                    self.p_i[prev_played_idx]
                    + self.t_i / self.chunk_actions[prev_played_idx]["speed"]
                )
                p_i = max(ready_time, prev_end)
                d_i = max(0, ready_time - prev_end)
            else:
                p_i = max(ready_time, self.t_buffer)
                d_i = max(0, ready_time - self.t_buffer)

        self.p_i.append(p_i)
        self.d_i.append(d_i)

        tau_i = float("inf")
        prev_tau = (
            self.tau_i[chunk_idx - 1]
            if chunk_idx > 0 and chunk_idx - 1 < len(self.tau_i)
            else self.t_buffer
        )

        if x_i == 0 and p_i != float("inf"):
            tau_i = p_i - chunk_idx * self.t_i
        elif x_i == 1:
            tau_i = prev_tau

        self.tau_i.append(tau_i)

        tau_i_plus_1 = float("inf")
        if x_i == 0 and tau_i != float("inf"):
            time_saved = self.t_i - (self.t_i / current_playback_speed)
            tau_i_plus_1 = tau_i + d_i - time_saved
        elif x_i == 1 and prev_tau != float("inf"):
            tau_i_plus_1 = prev_tau - self.t_i

        last_complete_d_i = 0.0
        if chunk_idx > 0:
            last_played = -1
            for j in range(chunk_idx - 1, -1, -1):
                if (
                    self.chunk_actions.get(j, {}).get("x", 0) == 0
                    and j < len(self.p_i)
                    and self.p_i[j] != float("inf")
                ):
                    last_played = j
                    break
            if last_played != -1 and last_played < len(self.d_i):
                last_complete_d_i = self.d_i[last_played]

        reward = self._get_reward(k_i, x_i, last_complete_d_i, tau_i_plus_1)

        buffer_val = self.calculate_remaining_play_time(u_i, chunk_idx + 1)

        history_entry = history_features(self, chunk_idx, k_i, buffer_val)
        self.chunk_history.append(history_entry)
        next_state = np.array(self.chunk_history, dtype=np.float32)

        done = chunk_idx >= self.num_chunks - 1
        return next_state, reward, done, {}

    def _get_reward(self, k_i, x_i, last_complete_d_i, tau_i_plus_1):
        """Unified Reward Function"""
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

    def get_average_quality(self):
        played = [
            self.k_j[i]
            for i in range(len(self.k_j))
            if self.x_j[i] == 0 and i < len(self.p_i) and self.p_i[i] != float("inf")
        ]
        return np.mean(played) if played else 0

    def get_total_stall_time(self):
        return sum([d for d in self.d_i if d != float("inf")])

    def get_average_speed(self):
        speeds = [self.playback_speeds[i] for i in self.speed_idx_j]
        return np.mean(speeds) if speeds else 1.0

    def get_average_tau(self):
        taus = [t for t in self.tau_i if t != float("inf")]
        return np.mean(taus) if taus else 0.0

    def get_skip_count(self):
        return sum(self.x_j)


def history_features(env, i, level, buffer):
    """Use identical normalization when evaluating a history policy on DASH."""

    def scale(value, denominator, fallback):
        return value / denominator if np.isfinite(value) else fallback

    return np.array(
        [
            scale(env.l_i[i], env.t_i, 2.0),
            RATES[level] / 4.219,
            scale(env.d_i[i], env.t_i, 1.0),
            buffer / env.t_buffer,
            scale(env.tau_i[i], env.t_buffer, 2.0),
            level / 20.0,
        ],
        dtype=np.float32,
    )
