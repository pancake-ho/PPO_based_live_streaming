import torch
from torch import nn

from baseline.config.settings import NUM_FEATURES, TCLIVI_HISTORY
from proposed.config.policy import QUALITY_LEVELS, SKIP_OPTIONS, SPEED_LEVELS


class Actor(nn.Module):
    """
    TCLivi Actor modified to have Multi-Head Output (Quality, Speed, Skip)
    while keeping the Convolutional History Input structure.
    """

    def __init__(self):
        super(Actor, self).__init__()

        self.conv1 = nn.Conv1d(NUM_FEATURES, 32, 3)
        self.flatten_size = 32 * (TCLIVI_HISTORY - 2)
        self.fc1 = nn.Linear(self.flatten_size, 128)
        self.fc2 = nn.Linear(128, 256)

        self.quality_head = nn.Linear(256, QUALITY_LEVELS)
        self.speed_head = nn.Linear(256, SPEED_LEVELS)
        self.skip_head = nn.Linear(256, SKIP_OPTIONS)

    def forward(self, state):

        x = torch.relu(self.conv1(state.permute(0, 2, 1))).reshape(
            -1, self.flatten_size
        )
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))

        q_probs = torch.softmax(self.quality_head(x), dim=-1)
        s_probs = torch.softmax(self.speed_head(x), dim=-1)
        x_probs = torch.softmax(self.skip_head(x), dim=-1)
        return q_probs, s_probs, x_probs


class Critic(nn.Module):
    """Critic remains largely similar, just updated hidden layers"""

    def __init__(self):
        super(Critic, self).__init__()
        self.conv1 = nn.Conv1d(NUM_FEATURES, 32, 3)
        self.flatten_size = 32 * (TCLIVI_HISTORY - 2)
        self.fc1 = nn.Linear(self.flatten_size, 128)
        self.fc2 = nn.Linear(128, 256)
        self.out = nn.Linear(256, 1)

    def forward(self, state):
        x = torch.relu(self.conv1(state.permute(0, 2, 1))).reshape(
            -1, self.flatten_size
        )
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.out(x)


class TargetBufferActor(nn.Module):
    def __init__(self):
        super(TargetBufferActor, self).__init__()
        self.conv1 = nn.Conv1d(6, 32, 3)
        self.flatten_size = 32 * (48 - 3 + 1)
        self.fc1 = nn.Linear(self.flatten_size, 128)
        self.fc2 = nn.Linear(128, 40)

    def forward(self, state):
        x = torch.relu(self.conv1(state.permute(0, 2, 1))).reshape(
            -1, self.flatten_size
        )
        x = torch.relu(self.fc1(x))
        return torch.softmax(self.fc2(x), dim=-1)
