import numpy as np
import torch
from torch import nn, optim
from torch.distributions import Categorical

from proposed.config.policy import (
    BATCH_SIZE,
    CLIP_EPSILON,
    ENTROPY_COEF,
    EPOCHS,
    GAMMA,
    LAMBDA,
    LEARNING_RATE,
)
from proposed.models.policy import Actor, Critic


class PPO:
    """Joint PPO and its fixed-action ablations."""

    def __init__(self, mode: str = "proposed", device="cpu"):
        if mode not in ("proposed", "bitrate", "skip"):
            raise ValueError(mode)
        self.device = torch.device(device)
        self.actor = Actor().to(self.device)
        self.critic = Critic().to(self.device)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=LEARNING_RATE)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=LEARNING_RATE)

        self.mode = mode

        self.learn_speed = mode == "proposed"
        self.learn_skip = mode != "bitrate"
        self.clear_memory()

    def select_action(self, state):
        with torch.no_grad():
            quality_probs, speed_probs, skip_probs = self.actor(state)
            value = self.critic(state)

            quality_dist = Categorical(quality_probs)
            quality_action = quality_dist.sample()
            log_prob_quality = quality_dist.log_prob(quality_action)

            if self.learn_speed:
                speed_dist = Categorical(speed_probs)
                speed_action = speed_dist.sample()
                log_prob_speed = speed_dist.log_prob(speed_action)
                speed_idx = speed_action.item()
            else:
                speed_idx = 1
                log_prob_speed = torch.tensor(0.0).to(self.device)

            if self.learn_skip:
                skip_dist = Categorical(skip_probs)
                skip_action = skip_dist.sample()
                log_prob_skip = skip_dist.log_prob(skip_action)
                skip_value = skip_action.item()
            else:
                skip_value = 0
                log_prob_skip = torch.tensor(0.0).to(self.device)

        action = (quality_action.item() + 1, speed_idx, skip_value)
        return (
            action,
            log_prob_quality.item(),
            log_prob_speed.item(),
            log_prob_skip.item(),
            value.item(),
        )

    def store_experience(
        self,
        state,
        action,
        reward,
        next_state,
        done,
        log_prob_quality,
        log_prob_speed,
        log_prob_skip,
        value,
    ):
        self.states.append(state)
        self.actions_quality.append(action[0] - 1)
        self.actions_speed.append(action[1])
        self.actions_skip.append(action[2])
        self.rewards.append(reward)
        self.next_states.append(next_state)
        self.dones.append(done)
        self.log_probs_quality.append(log_prob_quality)
        self.log_probs_speed.append(log_prob_speed)
        self.log_probs_skip.append(log_prob_skip)
        self.values.append(value)

    def clear_memory(self):
        self.states = []
        self.actions_quality = []
        self.actions_speed = []
        self.actions_skip = []
        self.rewards = []
        self.next_states = []
        self.dones = []
        self.log_probs_quality = []
        self.log_probs_speed = []
        self.log_probs_skip = []
        self.values = []

    def compute_returns_and_advantages(self):
        rewards = torch.tensor(self.rewards, dtype=torch.float32).to(self.device)
        dones = torch.tensor(self.dones, dtype=torch.float32).to(self.device)
        values = torch.tensor(self.values, dtype=torch.float32).to(self.device)

        with torch.no_grad():
            last_state_tensor = torch.FloatTensor(self.next_states[-1]).to(self.device)
            last_value = self.critic(last_state_tensor).item()

        returns, advantages = torch.zeros_like(rewards), torch.zeros_like(rewards)
        last_gae_lam = 0

        for t in reversed(range(len(rewards))):
            # Preserve the original experiment’s next-step terminal mask.
            next_non_terminal = (
                1.0 - dones[t] if t == len(rewards) - 1 else 1.0 - dones[t + 1]
            )
            next_values = last_value if t == len(rewards) - 1 else values[t + 1]

            delta = rewards[t] + GAMMA * next_values * next_non_terminal - values[t]
            last_gae_lam = delta + GAMMA * LAMBDA * next_non_terminal * last_gae_lam
            advantages[t] = last_gae_lam
            returns[t] = advantages[t] + values[t]

        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        return returns, advantages

    def update(self):
        returns, advantages = self.compute_returns_and_advantages()

        states = torch.FloatTensor(np.array(self.states)).to(self.device)
        actions_quality = torch.LongTensor(self.actions_quality).to(self.device)
        actions_speed = torch.LongTensor(self.actions_speed).to(self.device)
        actions_skip = torch.LongTensor(self.actions_skip).to(self.device)

        old_log_probs_quality = torch.FloatTensor(self.log_probs_quality).to(
            self.device
        )
        old_log_probs_speed = torch.FloatTensor(self.log_probs_speed).to(self.device)
        old_log_probs_skip = torch.FloatTensor(self.log_probs_skip).to(self.device)

        old_log_probs = old_log_probs_quality
        if self.learn_speed:
            old_log_probs += old_log_probs_speed
        if self.learn_skip:
            old_log_probs += old_log_probs_skip

        for _ in range(EPOCHS):
            num_samples = len(self.states)
            indices = np.arange(num_samples)
            np.random.shuffle(indices)

            for start in range(0, len(self.states), BATCH_SIZE):
                end = start + BATCH_SIZE
                batch_indices = indices[start:end]

                batch_states = states[batch_indices]
                batch_actions_quality = actions_quality[batch_indices]
                batch_actions_speed = actions_speed[batch_indices]
                batch_actions_skip = actions_skip[batch_indices]
                batch_old_log_probs = old_log_probs[batch_indices]
                batch_returns = returns[batch_indices]
                batch_advantages = advantages[batch_indices]

                q_probs, s_probs, sk_probs = self.actor(batch_states)
                value_predictions = self.critic(batch_states).squeeze(-1)

                q_dist = Categorical(q_probs)
                new_log_probs_quality = q_dist.log_prob(batch_actions_quality)
                entropy = q_dist.entropy()

                new_log_probs = new_log_probs_quality

                if self.learn_speed:
                    s_dist = Categorical(s_probs)
                    new_log_probs += s_dist.log_prob(batch_actions_speed)
                    entropy = entropy + s_dist.entropy()

                if self.learn_skip:
                    sk_dist = Categorical(sk_probs)
                    new_log_probs += sk_dist.log_prob(batch_actions_skip)
                    entropy = entropy + sk_dist.entropy()

                entropy = entropy.mean()

                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = (
                    torch.clamp(ratio, 1.0 - CLIP_EPSILON, 1.0 + CLIP_EPSILON)
                    * batch_advantages
                )
                actor_loss = -torch.min(surr1, surr2).mean() - ENTROPY_COEF * entropy
                critic_loss = nn.MSELoss()(value_predictions, batch_returns)

                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
                self.actor_optimizer.step()

                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
                self.critic_optimizer.step()
