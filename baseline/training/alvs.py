"""Asynchronous actor-critic workers with shared CPU parameters."""

import csv
from queue import Empty

import numpy as np
import torch
import torch.multiprocessing as mp
from torch import nn, optim
from torch.distributions import Categorical

from baseline.config.settings import (
    ENTROPY_BETA,
    GAMMA,
    LEARNING_RATE,
    UPDATE_GLOBAL_ITER,
)
from baseline.environment.alvs import ALVSEnv
from baseline.models.alvs import Actor, Critic
from proposed.config.scenario import TRAIN_REWARD
from proposed.run.runtime import seed_all
from proposed.training.train import save_pair


class Worker:
    def __init__(
        self,
        g_actor,
        g_critic,
        g_optimizer,
        g_ep,
        worker_id,
        logging_queue,
        optimizer_lock,
        args,
    ):

        self.g_actor, self.g_critic, self.g_optimizer = g_actor, g_critic, g_optimizer
        self.g_ep, self.worker_id, self.logging_queue = g_ep, worker_id, logging_queue
        self.optimizer_lock = optimizer_lock

        self.args = args

    def run(self):
        device = self.args.device
        seed_all(self.args.seed + self.worker_id)
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            self.l_actor, self.l_critic = Actor(), Critic()
        self.env = ALVSEnv(
            num_chunks=self.args.chunks,
            t_buffer=self.args.buffer,
            snr_db=self.args.snr,
            **TRAIN_REWARD,
        )
        try:
            self.l_actor.to(device)
            self.l_critic.to(device)
            total_step = 1

            while True:
                with self.g_ep.get_lock():
                    if self.g_ep.value >= self.args.episodes:
                        return
                    self.g_ep.value += 1
                    episode = self.g_ep.value
                state = self.env.reset()

                buffer_s, buffer_a_q, buffer_a_s, buffer_r = [], [], [], []
                ep_r = 0.0

                self.l_actor.load_state_dict(self.g_actor.state_dict())
                self.l_critic.load_state_dict(self.g_critic.state_dict())

                for t in range(self.env.num_chunks):
                    state_tensor_dict = {
                        k: torch.tensor(v, dtype=torch.float32).unsqueeze(0).to(device)
                        for k, v in state.items()
                    }

                    with torch.no_grad():
                        q_logits, s_logits = self.l_actor(state_tensor_dict)

                    q_probs, s_probs = (
                        torch.softmax(q_logits, -1),
                        torch.softmax(s_logits, -1),
                    )
                    q_action, s_action = (
                        Categorical(q_probs).sample().item(),
                        Categorical(s_probs).sample().item(),
                    )
                    action_for_env = (q_action + 1, s_action, 0)

                    next_state, reward, done, _ = self.env.step(action_for_env)
                    ep_r += reward
                    buffer_s.append(state)
                    buffer_a_q.append(q_action)
                    buffer_a_s.append(s_action)
                    buffer_r.append(reward)

                    if total_step % UPDATE_GLOBAL_ITER == 0 or done:
                        self.push_and_pull(
                            done, next_state, buffer_s, buffer_a_q, buffer_a_s, buffer_r
                        )
                        buffer_s, buffer_a_q, buffer_a_s, buffer_r = [], [], [], []

                        self.l_actor.load_state_dict(self.g_actor.state_dict())
                        self.l_critic.load_state_dict(self.g_critic.state_dict())

                    state = next_state
                    total_step += 1

                    if done:
                        log_data = {
                            "episode": episode,
                            "return": ep_r,
                            "chunks": t + 1,
                            "skipped": self.env.get_skip_statistics()[0],
                            "stall_s": self.env.get_total_stall_time(),
                            "speed": self.env.get_average_speed(),
                            "quality_level": self.env.get_average_quality(),
                        }
                        self.logging_queue.put(log_data)
                        break
        finally:
            self.logging_queue.put(None)

    def push_and_pull(
        self, done, next_state, buffer_s, buffer_a_q, buffer_a_s, buffer_r
    ):

        device = self.args.device
        with torch.no_grad():
            if done:
                R = 0.0
            else:
                next_state_tensor_dict = {
                    k: torch.tensor(v, dtype=torch.float32).unsqueeze(0).to(device)
                    for k, v in next_state.items()
                }
                R = self.l_critic(next_state_tensor_dict).item()

        buffer_v_target = []
        for r in buffer_r[::-1]:
            R = r + GAMMA * R
            buffer_v_target.append(R)
        buffer_v_target.reverse()

        states_dict = {
            key: torch.tensor(
                np.array([d[key] for d in buffer_s]), dtype=torch.float32
            ).to(device)
            for key in buffer_s[0]
        }
        actions_q = torch.LongTensor(buffer_a_q).to(device)
        actions_s = torch.LongTensor(buffer_a_s).to(device)
        v_targets = torch.FloatTensor(buffer_v_target).to(device)

        values = self.l_critic(states_dict).squeeze(-1)
        advantage = (v_targets - values).detach()

        q_logits, s_logits = self.l_actor(states_dict)

        q_dist = Categorical(torch.softmax(q_logits, dim=-1))
        s_dist = Categorical(torch.softmax(s_logits, dim=-1))

        entropy = (q_dist.entropy() + s_dist.entropy()).mean()
        log_probs = q_dist.log_prob(actions_q) + s_dist.log_prob(actions_s)

        actor_loss = -(log_probs * advantage).mean() - ENTROPY_BETA * entropy
        critic_loss = nn.MSELoss()(values, v_targets)
        total_loss = actor_loss + critic_loss

        self.l_actor.zero_grad()
        self.l_critic.zero_grad()

        total_loss.backward()

        with self.optimizer_lock:
            for lp, gp in zip(self.l_actor.parameters(), self.g_actor.parameters()):
                gp.grad = lp.grad.cpu()
            for lp, gp in zip(self.l_critic.parameters(), self.g_critic.parameters()):
                gp.grad = lp.grad.cpu()

            self.g_optimizer.step()


def train(args, out):
    ctx = mp.get_context("spawn")
    actor, critic = Actor().share_memory(), Critic().share_memory()
    optimizer = optim.Adam(
        [*actor.parameters(), *critic.parameters()], lr=LEARNING_RATE
    )
    count, queue, lock = ctx.Value("i", 0), ctx.Queue(), ctx.Lock()
    workers = [
        ctx.Process(
            target=Worker(actor, critic, optimizer, count, i, queue, lock, args).run
        )
        for i in range(min(args.workers, args.episodes))
    ]
    finished = completed = 0
    try:
        for worker in workers:
            worker.start()
        with (out / "training.csv").open("x", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "episode",
                    "return",
                    "chunks",
                    "skipped",
                    "stall_s",
                    "speed",
                    "quality_level",
                ],
            )
            writer.writeheader()
            while finished < len(workers):
                try:
                    row = queue.get(timeout=2)
                except Empty:
                    if any(w.exitcode not in (None, 0) for w in workers):
                        raise RuntimeError("ALVS worker failed")
                    continue
                if row is None:
                    finished += 1
                    continue
                completed += 1
                writer.writerow(row)
                if completed % args.save_every == 0:
                    with lock:
                        save_pair(out, actor, critic, completed)
        for worker in workers:
            worker.join()
        if completed != args.episodes or any(w.exitcode for w in workers):
            raise RuntimeError("Incomplete ALVS training")
        save_pair(out, actor, critic, None)
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
                worker.join()
        queue.close()
