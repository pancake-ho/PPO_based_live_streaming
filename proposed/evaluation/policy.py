"""Greedy inference with a raw state dict or a checkpoint with an actor key."""

import torch

from proposed.environment.dash import nearest_rep
from proposed.models.policy import Actor


def load_actor(model, path, device):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(payload.get("actor", payload), strict=True)
    return model.to(device).eval()


class PPOPolicy:
    def __init__(self, path, device, method="proposed"):
        self.actor = load_actor(Actor(), path, device)
        self.method = method

    def reset(self):
        pass

    @torch.no_grad()
    def act(self, state, env):
        quality, speed, skip = self.actor(state)
        return (
            nearest_rep(int(quality.argmax()) + 1, env.bitrate_map),
            int(speed.argmax()) if self.method == "proposed" else 1,
            0 if self.method == "bitrate" else int(skip.argmax()),
        )
