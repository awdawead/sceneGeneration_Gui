import random
from collections import deque

import torch
from torch import nn


def network(inputs, outputs, hidden):
    layers = []
    for width in hidden:
        layers.extend([nn.Linear(inputs, width), nn.ReLU()])
        inputs = width
    return nn.Sequential(*layers, nn.Linear(inputs, outputs))


def masked(q, mask):
    return q.masked_fill(~mask, -torch.inf)


def targets(reward, done, q, mask, gamma):
    best = masked(q, mask).amax(1)
    return reward + gamma * best.masked_fill(done | ~mask.any(1), 0)


@torch.no_grad()
def choose(env, state, model, epsilon, device):
    actions = env.get_valid_actions(state)
    if not actions:
        return None
    if epsilon and random.random() < epsilon:
        return random.choice(actions)
    x = torch.tensor(env.get_normalized_state(state), device=device)
    mask = torch.tensor(env.get_action_mask(state), device=device)
    return masked(model(x), mask).argmax().item()


class Agent:
    def __init__(self, env, config):
        self.cfg = config
        self.device = config["device"]
        self.online = network(env.dimension, env.num_actions, config["hidden_layers"]).to(self.device)
        self.target = network(env.dimension, env.num_actions, config["hidden_layers"]).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=config["learning_rate"])
        self.buffer = deque(maxlen=config["replay_buffer_size"])

    def update(self):
        batch = random.sample(self.buffer, self.cfg["batch_size"])
        x, a, r, y, done, mask = [torch.tensor(column, device=self.device) for column in zip(*batch)]
        with torch.no_grad():
            expected = targets(r, done, self.target(y), mask, self.cfg["gamma"])
        q = self.online(x).gather(1, a[:, None]).squeeze(1)
        loss = nn.functional.smooth_l1_loss(q, expected)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), self.cfg["max_grad_norm"], error_if_nonfinite=True)
        self.optimizer.step()
        return loss.item(), q.detach().abs().max().item()
