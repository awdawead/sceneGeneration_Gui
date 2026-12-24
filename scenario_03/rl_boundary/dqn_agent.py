"""Small masked DQN implementation for scenario 03."""

import random
from collections import deque

import torch
from torch import nn


def network(inputs=6, outputs=6, hidden=(64, 64)):
    layers = []
    for width in hidden:
        layers.extend((nn.Linear(inputs, width), nn.ReLU()))
        inputs = width
    layers.append(nn.Linear(inputs, outputs))
    return nn.Sequential(*layers)


def masked_values(values, mask):
    return values.masked_fill(~mask, -torch.inf)


@torch.no_grad()
def choose(env, state, model, epsilon=0.0, device="cpu", rng=None):
    valid = env.get_valid_actions(state)
    if not valid:
        return None
    rng = rng or random
    if epsilon > 0 and rng.random() < epsilon:
        return rng.choice(valid)
    observation = torch.tensor(env.get_observation(state), dtype=torch.float32, device=device)
    mask = torch.tensor(env.get_action_mask(state), dtype=torch.bool, device=device)
    return int(masked_values(model(observation), mask).argmax().item())


class Agent:
    def __init__(self, env, *, hidden=(64, 64), learning_rate=1e-3, gamma=0.95, batch_size=32, replay_capacity=5000, device="cpu"):
        self.device = device
        self.gamma = gamma
        self.batch_size = batch_size
        self.online = network(env.state_dim, env.num_actions, hidden).to(device)
        self.target = network(env.state_dim, env.num_actions, hidden).to(device)
        self.target.load_state_dict(self.online.state_dict())
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=learning_rate)
        self.buffer = deque(maxlen=replay_capacity)

    def update(self):
        if len(self.buffer) < self.batch_size:
            return None
        batch = random.sample(self.buffer, self.batch_size)
        observations, actions, rewards, next_observations, dones, masks = zip(*batch)
        x = torch.tensor(observations, dtype=torch.float32, device=self.device)
        action = torch.tensor(actions, dtype=torch.long, device=self.device)
        reward = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        y = torch.tensor(next_observations, dtype=torch.float32, device=self.device)
        done = torch.tensor(dones, dtype=torch.bool, device=self.device)
        mask = torch.tensor(masks, dtype=torch.bool, device=self.device)
        with torch.no_grad():
            next_q = masked_values(self.target(y), mask).amax(1)
            expected = reward + self.gamma * next_q.masked_fill(done | ~mask.any(1), 0.0)
        current = self.online(x).gather(1, action[:, None]).squeeze(1)
        loss = nn.functional.smooth_l1_loss(current, expected)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 5.0)
        self.optimizer.step()
        return float(loss.item())

