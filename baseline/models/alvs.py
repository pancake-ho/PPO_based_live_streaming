import torch
from torch import nn

from proposed.config.policy import QUALITY_LEVELS, SPEED_LEVELS


class Actor(nn.Module):
    def __init__(self):
        super(Actor, self).__init__()

        self.cnn = nn.Sequential(
            nn.Conv1d(in_channels=3, out_channels=128, kernel_size=4), nn.ReLU()
        )

        self.mlp = nn.Sequential(nn.Linear(2176 + 4, 128), nn.ReLU())
        self.quality_head = nn.Linear(128, QUALITY_LEVELS)
        self.speed_head = nn.Linear(128, SPEED_LEVELS)

    def forward(self, state_dict):

        throughput = state_dict["throughput_history"].unsqueeze(1)
        download_time = state_dict["download_time_history"].unsqueeze(1)

        chunk_sizes = state_dict["next_chunk_sizes"].unsqueeze(1)

        target_len = chunk_sizes.size(2)
        current_len = throughput.size(2)
        padding = target_len - current_len

        throughput_padded = nn.functional.pad(throughput, (0, padding))
        download_time_padded = nn.functional.pad(download_time, (0, padding))

        cnn_input = torch.cat(
            [throughput_padded, download_time_padded, chunk_sizes], dim=1
        )

        cnn_output = self.cnn(cnn_input)
        cnn_output_flat = cnn_output.view(cnn_output.size(0), -1)

        other_features = state_dict["other_features"]
        combined_features = torch.cat([cnn_output_flat, other_features], dim=1)

        base = self.mlp(combined_features)
        return self.quality_head(base), self.speed_head(base)


class Critic(nn.Module):
    def __init__(self):
        super(Critic, self).__init__()

        self.cnn = nn.Sequential(
            nn.Conv1d(in_channels=3, out_channels=128, kernel_size=4), nn.ReLU()
        )
        self.mlp = nn.Sequential(nn.Linear(2176 + 4, 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(self, state_dict):

        throughput = state_dict["throughput_history"].unsqueeze(1)
        download_time = state_dict["download_time_history"].unsqueeze(1)
        chunk_sizes = state_dict["next_chunk_sizes"].unsqueeze(1)

        target_len = chunk_sizes.size(2)
        current_len = throughput.size(2)
        padding = target_len - current_len

        throughput_padded = nn.functional.pad(throughput, (0, padding))
        download_time_padded = nn.functional.pad(download_time, (0, padding))

        cnn_input = torch.cat(
            [throughput_padded, download_time_padded, chunk_sizes], dim=1
        )

        cnn_output = self.cnn(cnn_input)
        cnn_output_flat = cnn_output.view(cnn_output.size(0), -1)

        other_features = state_dict["other_features"]
        combined_features = torch.cat([cnn_output_flat, other_features], dim=1)

        return self.mlp(combined_features)
