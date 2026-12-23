import numpy as np
import torch
from torch import nn, optim
from torch.distributions import Categorical

from baseline.models.tclivi import Actor, Critic
from proposed.config.policy import (
    BATCH_SIZE,
    CLIP_EPSILON,
    ENTROPY_COEF,
    EPOCHS,
    GAMMA,
    LAMBDA,
    LEARNING_RATE,
)


class TCLiViPPO:
    def __init__(self, device="cpu"):
        self.device = torch.device(device)
        self.actor = Actor().to(self.device)
        self.critic = Critic().to(self.device)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=LEARNING_RATE)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=LEARNING_RATE)
        self.clear_memory()

    def clear_memory(self):
        self.states, self.next_states, self.dones, self.rewards, self.values = (
            [],
            [],
            [],
            [],
            [],
        )
        self.actions_q, self.actions_s, self.actions_x = [], [], []
        self.log_probs_q, self.log_probs_s, self.log_probs_x = [], [], []

    def select_action(self, state):
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_probs, s_probs, x_probs = self.actor(state_tensor)

            dist_q, dist_s, dist_x = (
                Categorical(q_probs),
                Categorical(s_probs),
                Categorical(x_probs),
            )
            action_q, action_s, action_x = (
                dist_q.sample(),
                dist_s.sample(),
                dist_x.sample(),
            )

            value = self.critic(state_tensor)

        actions = (action_q.item() + 1, action_s.item(), action_x.item())
        log_probs = (
            dist_q.log_prob(action_q).item(),
            dist_s.log_prob(action_s).item(),
            dist_x.log_prob(action_x).item(),
        )
        return actions, log_probs, value.item()

    def store_experience(
        self, state, action_tuple, reward, next_state, done, log_prob_tuple, value
    ):
        self.states.append(state)
        self.actions_q.append(action_tuple[0] - 1)
        self.actions_s.append(action_tuple[1])
        self.actions_x.append(action_tuple[2])
        self.rewards.append(reward)
        self.next_states.append(next_state)
        self.dones.append(done)
        self.log_probs_q.append(log_prob_tuple[0])
        self.log_probs_s.append(log_prob_tuple[1])
        self.log_probs_x.append(log_prob_tuple[2])
        self.values.append(value)

    def update(self):
        states = torch.FloatTensor(np.array(self.states)).to(self.device)
        actions_q = torch.LongTensor(self.actions_q).to(self.device)
        actions_s = torch.LongTensor(self.actions_s).to(self.device)
        actions_x = torch.LongTensor(self.actions_x).to(self.device)
        rewards = torch.FloatTensor(self.rewards).to(self.device)
        dones = torch.FloatTensor(self.dones).to(self.device)
        values = torch.FloatTensor(self.values).to(self.device)

        old_log_probs = (
            torch.FloatTensor(self.log_probs_q).to(self.device)
            + torch.FloatTensor(self.log_probs_s).to(self.device)
            + torch.FloatTensor(self.log_probs_x).to(self.device)
        )

        with torch.no_grad():
            last_val = self.critic(
                torch.FloatTensor(self.next_states[-1]).unsqueeze(0).to(self.device)
            ).item()
        advantages = torch.zeros_like(rewards).to(self.device)
        last_gae = 0
        for t in reversed(range(len(rewards))):
            next_val = values[t + 1] if t < len(rewards) - 1 else last_val
            delta = rewards[t] + GAMMA * next_val * (1 - dones[t]) - values[t]
            last_gae = delta + GAMMA * LAMBDA * (1 - dones[t]) * last_gae
            advantages[t] = last_gae
        returns = advantages + values
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        for _ in range(EPOCHS):
            indices = np.arange(len(self.states))
            np.random.shuffle(indices)
            for start in range(0, len(self.states), BATCH_SIZE):
                idx = indices[start : start + BATCH_SIZE]

                q_probs, s_probs, x_probs = self.actor(states[idx])
                dist_q, dist_s, dist_x = (
                    Categorical(q_probs),
                    Categorical(s_probs),
                    Categorical(x_probs),
                )

                new_lp = (
                    dist_q.log_prob(actions_q[idx])
                    + dist_s.log_prob(actions_s[idx])
                    + dist_x.log_prob(actions_x[idx])
                )
                entropy = (
                    dist_q.entropy() + dist_s.entropy() + dist_x.entropy()
                ).mean()

                ratio = torch.exp(new_lp - old_log_probs[idx])
                surr1 = ratio * advantages[idx]
                surr2 = (
                    torch.clamp(ratio, 1 - CLIP_EPSILON, 1 + CLIP_EPSILON)
                    * advantages[idx]
                )

                actor_loss = -torch.min(surr1, surr2).mean() - ENTROPY_COEF * entropy
                critic_loss = nn.MSELoss()(
                    self.critic(states[idx]).squeeze(-1), returns[idx]
                )

                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                self.actor_optimizer.step()
                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                self.critic_optimizer.step()
        self.clear_memory()


def build_history_policy(args):
    from baseline.config.settings import TCLIVI_HISTORY
    from baseline.environment.tclivi import TCLiViEnv

    env = TCLiViEnv(
        num_chunks=args.chunks,
        t_buffer=args.buffer,
        snr_db=args.snr,
        history_len=TCLIVI_HISTORY,
    )
    return env, TCLiViPPO(args.device)
