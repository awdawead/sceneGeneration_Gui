"""DQN with a replayable nine-action mask for UUV Stage 1."""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.buffers import ReplayBuffer
import torch
from torch.nn import functional as F


ACTION_COUNT = 9
STATE_SIZE = 54


class MaskedObservation(gym.ObservationWrapper):
    """Snapshot the current mask after each reset and step, including endings."""

    def __init__(self, env):
        super().__init__(env)
        if (env.observation_space.shape != (STATE_SIZE,) or
                env.action_space != spaces.Discrete(ACTION_COUNT)):
            raise ValueError("Expected the default 54-value UUV state and nine actions")
        if env.config.oracle_budget < 2 or np.prod(env.shape) < 2:
            raise ValueError("MaskedDQN requires at least two cells and budget >= 2")
        self.observation_space = spaces.Box(
            np.r_[env.observation_space.low, np.zeros(ACTION_COUNT, dtype=np.float32)],
            np.r_[env.observation_space.high, np.ones(ACTION_COUNT, dtype=np.float32)],
            dtype=np.float32,
        )

    def observation(self, observation):
        return np.concatenate((observation, self.env.action_masks())).astype(np.float32)


def _torch_mask(observations):
    return observations[..., -ACTION_COUNT:] > 0.5


def _masked_q(q_values, masks):
    if not masks.any(dim=-1).all():
        raise ValueError("A live state must have at least one legal action")
    return q_values.masked_fill(~masks, -torch.inf)


class UUVMaskedDQN(DQN):
    def _setup_model(self):
        if self.n_steps != 1 or self.replay_buffer_class not in (None, ReplayBuffer):
            raise ValueError("UUVMaskedDQN requires one-step SB3 ReplayBuffer")
        # Oracle and decision limits are task endings, including Gym truncations.
        self.replay_buffer_kwargs["handle_timeout_termination"] = False
        super()._setup_model()
        if (self.observation_space.shape != (STATE_SIZE + ACTION_COUNT,) or
                self.action_space != spaces.Discrete(ACTION_COUNT)):
            raise ValueError("UUVMaskedDQN expects a MaskedObservation environment")

    def _random_actions(self, observation):
        masks = np.atleast_2d(observation)[..., -ACTION_COUNT:] > 0.5
        if not masks.any(axis=-1).all():
            raise ValueError("A live state must have at least one legal action")
        rng = self.action_space.np_random
        return np.asarray([rng.choice(np.flatnonzero(mask)) for mask in masks], dtype=np.int64)

    def predict(self, observation, state=None, episode_start=None, deterministic=False):
        vectorized = self.policy.is_vectorized_observation(observation)
        if not deterministic and self.action_space.np_random.random() < self.exploration_rate:
            actions = self._random_actions(observation)
        else:
            self.policy.set_training_mode(False)
            tensor, _ = self.policy.obs_to_tensor(observation)
            with torch.no_grad():
                q_values = _masked_q(self.q_net(tensor), _torch_mask(tensor))
                actions = q_values.argmax(dim=-1).cpu().numpy()
        return (actions if vectorized else np.asarray(actions[0])), state

    def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
        if self.num_timesteps < learning_starts:
            actions = self._random_actions(self._last_obs)
        else:
            actions, _ = self.predict(self._last_obs)
        actions = np.asarray(actions, dtype=np.int64).reshape(n_envs)
        return actions, actions.copy()

    @torch.no_grad()
    def bellman_targets(self, rewards, next_observations, dones):
        targets = rewards.clone()
        live = ~dones.reshape(-1).bool()
        if live.any():
            next_live = next_observations[live]
            next_q = _masked_q(self.q_net_target(next_live), _torch_mask(next_live))
            targets[live] += self.gamma * next_q.max(dim=1, keepdim=True).values
        return targets

    def train(self, gradient_steps, batch_size=100):
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        losses = []
        for _ in range(gradient_steps):
            batch = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            actions = batch.actions.long()
            if not _torch_mask(batch.observations).gather(1, actions).all():
                raise RuntimeError("Replay contains an illegal UUV action")
            targets = self.bellman_targets(batch.rewards, batch.next_observations, batch.dones)
            current = self.q_net(batch.observations).gather(1, actions)
            loss = F.smooth_l1_loss(current, targets)
            self.policy.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()
            losses.append(loss.item())
        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        if losses:
            self.logger.record("train/loss", float(np.mean(losses)))
