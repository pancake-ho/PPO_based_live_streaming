"""Playback and transmission common to ALVS and joint PPO."""


class Playback:
    paired = False

    def calculate_remaining_play_time(self, calculation_time, decision_chunk_idx):
        """Count remaining playback seconds for received, non-skipped chunks."""
        remaining_current_chunk_time = 0.0
        future_buffered_time = 0.0
        currently_playing_chunk_idx = -1

        for j in range(decision_chunk_idx):
            action_info = self.chunk_actions.get(j)

            if (
                action_info
                and action_info.get("x", 0) == 0
                and j < len(self.p_i)
                and self.p_i[j] != float("inf")
            ):
                play_start_time = self.p_i[j]
                chunk_speed = action_info.get("speed", 1.0)
                play_duration = self.t_i / chunk_speed
                play_end_time = play_start_time + play_duration

                if play_start_time <= calculation_time < play_end_time:
                    remaining_current_chunk_time = max(
                        0, play_end_time - calculation_time
                    )
                    currently_playing_chunk_idx = j
                    break

        start_index_for_future = currently_playing_chunk_idx + 1
        for j in range(start_index_for_future, decision_chunk_idx):
            action_info = self.chunk_actions.get(j)

            if action_info and action_info.get("x", 0) == 0:
                completion_time = self.actual_completion_times.get(j, float("inf"))
                if completion_time <= calculation_time:
                    play_start = self.p_i[j] if j < len(self.p_i) else float("inf")
                    if play_start > calculation_time:
                        chunk_speed = action_info.get("speed", 1.0)
                        future_buffered_time += self.t_i / chunk_speed

        total_remaining_time = remaining_current_chunk_time + future_buffered_time
        return total_remaining_time

    def _get_capacity_for_interval(self, interval_index):
        """Reuse one capacity sample per channel interval, in bytes/s."""
        if interval_index < 0:
            return 0
        if self.paired and interval_index > 0:
            # Draw skipped intervals too so a gap cannot shift later draws.
            for i in range(self._next_interval, interval_index + 1):
                self.interval_capacities[i] = self.channel_model.calculate_capacity()
                self._next_interval = i + 1
        if interval_index not in self.interval_capacities:
            capacity = self.channel_model.calculate_capacity(regenerate_channel=True)
            self.interval_capacities[interval_index] = capacity

        return self.interval_capacities[interval_index]

    def _simulate_chunk_transmission(self, chunk_idx, k_i, start_time):
        """Integrate capacity over intervals until the chunk arrives."""
        bitrate_mbps = self.bitrate_map[k_i]

        size_to_transmit = (bitrate_mbps * 1_000_000 * self.t_i) / 8

        if size_to_transmit <= 1e-9:
            return 0.0, start_time

        transmitted_data = 0.0
        current_time = start_time
        total_transmission_time = 0.0

        max_simulation_time = start_time + 10 * self.num_chunks * self.t_i

        while (
            transmitted_data < size_to_transmit and current_time < max_simulation_time
        ):
            interval_idx = int(current_time // self.t_i)
            capacity = self._get_capacity_for_interval(interval_idx)

            interval_end_time = (interval_idx + 1) * self.t_i
            time_left_in_interval = interval_end_time - current_time

            if capacity <= 1e-9:
                time_step = time_left_in_interval + 1e-9
                total_transmission_time += time_step
                current_time += time_step
                continue

            data_needed = size_to_transmit - transmitted_data
            time_needed_at_current_capacity = data_needed / capacity

            time_spent_this_interval = min(
                time_left_in_interval, time_needed_at_current_capacity
            )

            data_transmitted_this_step = capacity * time_spent_this_interval

            transmitted_data += data_transmitted_this_step
            total_transmission_time += time_spent_this_interval
            current_time += time_spent_this_interval

            if transmitted_data >= size_to_transmit - 1e-9:
                break

        if current_time >= max_simulation_time and transmitted_data < size_to_transmit:
            return float("inf"), float("inf")

        completion_time = start_time + total_transmission_time

        return total_transmission_time, completion_time

    def get_skip_statistics(self):
        if not self.x_j:
            return 0, 0
        skipped = sum(self.x_j)
        num_processed = len(self.x_j)
        played = num_processed - skipped
        return skipped, played

    def get_average_speed(self):
        if not self.speed_idx_j:
            return 1.0
        actual_speeds = [self.playback_speeds[idx] for idx in self.speed_idx_j]
        return sum(actual_speeds) / len(actual_speeds)

    def get_average_quality(self):

        played_qualities = [
            self.k_j[i]
            for i in range(len(self.k_j))
            if i < len(self.x_j)
            and self.x_j[i] == 0
            and i < len(self.p_i)
            and self.p_i[i] != float("inf")
        ]
        if not played_qualities:
            return 0
        return sum(played_qualities) / len(played_qualities)

    def get_average_capacity(self):
        if not self.interval_capacities:
            return 0
        valid_capacities = [
            c
            for c in self.interval_capacities.values()
            if c is not None and c != float("inf")
        ]
        if not valid_capacities:
            return 0
        avg_bytes_per_sec = sum(valid_capacities) / len(valid_capacities)
        return (avg_bytes_per_sec * 8) / 1e6

    def get_average_tau_i(self):
        """Average finite playback delays in seconds."""
        if not self.tau_i:
            return 0.0
        valid_tau = [t for t in self.tau_i if t is not None and t != float("inf")]
        if not valid_tau:
            return 0.0
        avg = sum(valid_tau) / len(valid_tau)
        return avg

    def get_total_stall_time(self):
        """Sum finite stall durations in seconds."""
        if not self.d_i:
            return 0.0
        actual_stalls = [
            d for d in self.d_i if d is not None and d != float("inf") and d > 1e-9
        ]
        total = sum(actual_stalls)
        return total

    def get_average_d_i(self):
        if not self.d_i:
            return 0.0
        valid_d_values = [
            d for d in self.d_i if isinstance(d, (int, float)) and d != float("inf")
        ]
        if not valid_d_values:
            return 0.0
        return sum(valid_d_values) / len(valid_d_values)
