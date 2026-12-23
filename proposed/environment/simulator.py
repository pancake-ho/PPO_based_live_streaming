"""One decision per generated chunk."""

import numpy as np

from proposed.config.scenario import BUFFER, CHUNKS, RATES, SNR

from .channel import WirelessChannel
from .playback import Playback


class StreamingEnv(Playback):
    """Observe latency and buffered seconds. Select representation ID, speed index and skip."""

    def __init__(
        self,
        num_chunks=CHUNKS,
        t_buffer=BUFFER,
        t_i=2,
        W1=1,
        W2=300,
        W3=100.0,
        W_tau=1.0,
        verbose=False,
        *,
        snr_db=SNR,
        rates=None,
        paired=False,
    ):
        if num_chunks < 1 or t_buffer <= 0 or t_i <= 0:
            raise ValueError("Expected positive chunks, buffer and duration")
        self.num_chunks, self.t_buffer, self.t_i = num_chunks, t_buffer, t_i
        self.W1, self.W2, self.W3, self.W_tau = W1, W2, W3, W_tau
        self.bitrate_map = dict(RATES if rates is None else rates)
        self.quality_levels = sorted(self.bitrate_map, key=self.bitrate_map.get)
        self.max_quality = max(self.quality_levels)
        self.playback_speeds = [0.9, 1.0, 1.1]
        self.num_speed_levels = 3
        self.paired = paired
        self.verbose = verbose
        self.channel_model = WirelessChannel(gamma_dB=snr_db)
        self.reset()

    def mean_bitrate(self):
        rates = [
            self.bitrate_map[k]
            for k, x, p in zip(self.k_j, self.x_j, self.p_i)
            if not x and np.isfinite(p)
        ]
        return float(np.mean(rates)) if rates else 0.0

    def reset(self):
        """Clear the episode timeline."""

        self._next_interval = 1
        self.interval_capacities = {}
        self.received_chunks = []
        self.played_chunks = []
        self.actual_completion_times = {}
        self.chunk_actions = {}
        self.generated_chunk_times = {}
        self.chunk_play_end_times = {}

        self.u_i = []
        self.p_i = []
        self.d_i = []
        self.tau_i = []
        self.k_j = []

        self.speed_idx_j = []
        self.l_i = []
        self.tau_history = [self.t_buffer]

        for i in range(self.num_chunks):
            self.generated_chunk_times[i] = (i + 1) * self.t_i

        self.x_j = []
        self.cumulative_skips = 0

        self.state = self.get_state_for_decision(0)
        return self.state

    def step(self, action):
        """Advance the timeline by one decision."""
        k_i, speed_idx, x_i = action
        if (
            k_i not in self.bitrate_map
            or speed_idx not in (0, 1, 2)
            or x_i not in (0, 1)
        ):
            raise ValueError(f"Invalid action {action}")
        current_playback_speed = self.playback_speeds[speed_idx]
        chunk_idx = len(self.u_i)

        if chunk_idx >= self.num_chunks:
            last_valid_idx = self.num_chunks - 1
            if last_valid_idx < 0:
                return self.reset(), 0.0, True, {}
            current_state = self.get_state_for_decision(self.num_chunks)
            return current_state, 0.0, True, {}

        self.k_j.append(k_i)
        self.speed_idx_j.append(speed_idx)
        self.x_j.append(x_i)

        if x_i == 1:
            self.cumulative_skips += 1

        chunk_generation_time = self.generated_chunk_times.get(
            chunk_idx, (chunk_idx + 1) * self.t_i
        )
        prev_completion_time = 0.0
        if chunk_idx > 0:
            prev_idx = chunk_idx - 1
            prev_action_info = self.chunk_actions.get(prev_idx)
            if prev_action_info:
                if prev_action_info.get("x", 0) == 1:
                    prev_completion_time = prev_action_info.get("u", 0.0)

                else:
                    prev_completion_time = self.actual_completion_times.get(
                        prev_idx, 0.0
                    )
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

        l_i = 0.0
        completion_time = u_i

        if x_i == 0:
            l_i, completion_time = self._simulate_chunk_transmission(
                chunk_idx, k_i, u_i
            )
            if l_i != float("inf"):
                if chunk_idx not in self.received_chunks:
                    self.received_chunks.append(chunk_idx)

        while len(self.l_i) <= chunk_idx:
            self.l_i.append(0.0)
        self.l_i[chunk_idx] = l_i
        self.actual_completion_times[chunk_idx] = completion_time

        p_i = float("inf")
        d_i = 0.0

        if x_i == 0 and l_i != float("inf"):
            ready_time = completion_time

            prev_played_idx = -1
            for j in range(chunk_idx - 1, -1, -1):
                action_info = self.chunk_actions.get(j)
                if (
                    action_info
                    and action_info.get("x", 0) == 0
                    and j < len(self.p_i)
                    and self.p_i[j] != float("inf")
                ):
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

        elif x_i == 1:
            p_i = float("inf")
            d_i = 0.0
        else:
            p_i = float("inf")
            d_i = float("inf")

        while len(self.p_i) <= chunk_idx:
            self.p_i.append(float("inf"))
        self.p_i[chunk_idx] = p_i
        while len(self.d_i) <= chunk_idx:
            self.d_i.append(0.0)
        self.d_i[chunk_idx] = d_i

        if x_i == 0 and p_i != float("inf"):
            play_duration = self.t_i / current_playback_speed
            self.chunk_play_end_times[chunk_idx] = p_i + play_duration

        tau_i = float("inf")

        if chunk_idx == 0:
            prev_tau = self.t_buffer
        elif (chunk_idx - 1) < len(self.tau_i):
            prev_tau = self.tau_i[chunk_idx - 1]
        else:
            prev_tau = self.t_buffer

        if x_i == 0 and p_i != float("inf"):
            tau_i = p_i - chunk_idx * self.t_i
        elif x_i == 1:
            tau_i = prev_tau

        while len(self.tau_i) <= chunk_idx:
            self.tau_i.append(float("inf"))
        self.tau_i[chunk_idx] = tau_i

        tau_i_plus_1 = float("inf")

        current_tau_i = self.tau_i[chunk_idx]
        current_d_i = self.d_i[chunk_idx]

        if x_i == 0:
            if current_tau_i != float("inf") and current_d_i != float("inf"):
                time_saved_or_lost = self.t_i - (self.t_i / current_playback_speed)

                tau_i_plus_1 = current_tau_i + max(0, current_d_i) - time_saved_or_lost

        elif x_i == 1:
            if prev_tau != float("inf"):
                tau_i_plus_1 = prev_tau - self.t_i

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

        next_chunk_idx = chunk_idx + 1
        next_state = self.get_state_for_decision(next_chunk_idx)
        done = chunk_idx >= self.num_chunks - 1

        return next_state, reward, done, {}

    def get_state_for_decision(self, target_chunk_idx):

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
            if action_info and action_info.get("x", 0) == 0:
                p_j = self.p_i[j]
                if p_j != float("inf") and p_j <= u_i:
                    n_i = j
                    break

        tau_i = self.t_buffer

        if n_i != -1:
            p_n_i = self.p_i[n_i]

            action_n = self.chunk_actions[n_i]
            v_n = action_n["speed"]
            eta_n = self.t_i

            sum_duration = 0.0
            for j in range(n_i):
                a_j = self.chunk_actions.get(j)
                if a_j and a_j.get("x", 0) == 0:
                    sum_duration += self.t_i / a_j["speed"]

            play_end_time_n = p_n_i + (eta_n / v_n)
            current_stall = max(0.0, u_i - play_end_time_n)

            tau_i = p_n_i - sum_duration + current_stall

        else:
            tau_i = self.t_buffer

        remaining_buffer_time = self.calculate_remaining_play_time(
            u_i, target_chunk_idx
        )

        safe_tau = tau_i if np.isfinite(tau_i) else 10.0
        safe_buffer = (
            remaining_buffer_time if np.isfinite(remaining_buffer_time) else 0.0
        )

        return np.array([safe_tau, safe_buffer], dtype=np.float32)

    def _get_reward(self, k_i, x_i, last_complete_d_i, tau_i_plus_1):
        """Clip the level reward after stall, skip and delay penalties."""
        quality_reward = 0
        if x_i == 0:
            quality_reward = self.W1 * (k_i**2)

        stall_penalty = self.W2 * last_complete_d_i

        delay_penalty = self.W_tau * (tau_i_plus_1 - self.t_i * x_i) ** 2

        skip_penalty = self.W3 * x_i

        raw_reward = quality_reward - delay_penalty - skip_penalty - stall_penalty
        reward = max(min(raw_reward, 20), -20)

        return reward
