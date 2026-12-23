import torch
from torch import nn

from proposed.config.policy import QUALITY_LEVELS, SKIP_OPTIONS, SPEED_LEVELS, STATE_DIM


class Actor(nn.Module):
    """Actor 신경망: 상태를 받아 품질, 속도, 스킵에 대한 행동 확률을 출력합니다."""

    def __init__(self):
        super(Actor, self).__init__()
        self.base = nn.Sequential(
            nn.Linear(STATE_DIM, 128), nn.ReLU(), nn.Linear(128, 256), nn.ReLU()
        )
        self.quality_head = nn.Sequential(
            nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, QUALITY_LEVELS)
        )
        self.speed_head = nn.Sequential(
            nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, SPEED_LEVELS)
        )
        self.skip_head = nn.Sequential(
            nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, SKIP_OPTIONS)
        )

    def forward(self, state):
        if not isinstance(state, torch.Tensor):
            state = torch.FloatTensor(state).to(next(self.parameters()).device)
        if state.dim() == 1:
            state = state.unsqueeze(0)
        base_features = self.base(state)

        quality_probs = torch.softmax(self.quality_head(base_features), dim=-1)
        speed_probs = torch.softmax(self.speed_head(base_features), dim=-1)
        skip_probs = torch.softmax(self.skip_head(base_features), dim=-1)
        return quality_probs, speed_probs, skip_probs


class Critic(nn.Module):
    """Critic 신경망: 상태의 가치를 추정합니다."""

    def __init__(self):
        super(Critic, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(STATE_DIM, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )

    def forward(self, state):
        if not isinstance(state, torch.Tensor):
            state = torch.FloatTensor(state).to(next(self.parameters()).device)
        if state.dim() == 1:
            state = state.unsqueeze(0)
        return self.network(state)
