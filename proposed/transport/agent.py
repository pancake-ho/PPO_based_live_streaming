"""Optional inference with the original four-rate GStreamer actor."""

from typing import Tuple

import torch
from torch import nn

from proposed.evaluation.policy import load_actor

from .config import PPO, VIDEO


class ActorNetworkCombined(nn.Module):
    def __init__(self):
        super(ActorNetworkCombined, self).__init__()
        self.base = nn.Sequential(
            nn.Linear(PPO.STATE_DIM, 32), nn.ReLU(), nn.Linear(32, 64), nn.ReLU()
        )
        self.quality_head = nn.Sequential(
            nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, PPO.QUALITY_LEVELS)
        )
        self.speed_head = nn.Sequential(
            nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, PPO.SPEED_LEVELS)
        )
        self.skip_head = nn.Sequential(
            nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, PPO.SKIP_OPTIONS)
        )

    def forward(
        self, state: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not isinstance(state, torch.Tensor):
            state = torch.FloatTensor(state).to(next(self.parameters()).device)
        if state.dim() == 1:
            state = state.unsqueeze(0)

        base_features = self.base(state)
        quality_probs = torch.softmax(self.quality_head(base_features), dim=-1)
        speed_probs = torch.softmax(self.speed_head(base_features), dim=-1)
        skip_probs = torch.softmax(self.skip_head(base_features), dim=-1)
        return quality_probs, speed_probs, skip_probs


class ReceiverPolicy:
    def __init__(self, path):
        self.model = load_actor(ActorNetworkCombined(), path, "cpu")
        self.rates = VIDEO.BIT_RATES_KBPS

    @torch.no_grad()
    def decide(self, tau: float, buffer: float):
        q, v, x = self.model([tau, buffer])
        return int(q.argmax()) + 1, int(v.argmax()), int(x.argmax())
