"""Deployment copy of the original UUV Stage 2 search core."""

import numpy as np

from ...agents.uuv_masked_dqn import MaskedObservation
from ...envs.uuv_query_env import UUVQueryEnv
from ...envs.uuv_rl_env import UUVRLEnv

STRATEGIES = ("frozen_masked_dqn", "random_legal")
RANDOM_POLICY_SEED = 20261202
SEED_FIELDS = (
    "strategy", "episode", "zero_row", "zero_col", "one_row", "one_col",
    "zero_speed_kn", "zero_release_time_s", "one_speed_kn", "one_release_time_s",
    "cumulative_oracle_calls",
)


class SharedOracle:
    """Run-local Oracle cache used on every episode-local miss."""

    def __init__(self, grid, budget):
        if budget < 1:
            raise ValueError("Global Oracle budget must be positive")
        self.budget = budget
        self._lookup = UUVQueryEnv(grid)._oracle
        self._cache = {}
        self.cross_episode_hits = 0

    @property
    def calls(self):
        return len(self._cache)

    @property
    def remaining(self):
        return self.budget - self.calls

    def query(self, position):
        # UUVQueryEnv clears its own cache at reset and intercepts local hits.
        if position in self._cache:
            self.cross_episode_hits += 1
            return self._cache[position]
        if self.remaining <= 0:
            raise RuntimeError("Attempted a new Oracle query after global exhaustion")
        label = int(self._lookup(position))
        self._cache[position] = label
        return label


class GlobalBudgetEnv(UUVRLEnv):
    """Preserve Stage 1 observations, rewards and local boundary confirmation."""

    def __init__(self, grid, config, shared):
        super().__init__(grid, config)
        self.shared = shared
        self._queries._oracle = shared.query

    def _remaining(self):
        # Used by Stage 1's mask and before every refinement midpoint.
        return min(super()._remaining(), self.shared.remaining)

    def reset(self, *, seed=None, options=None):
        if self.shared.remaining == 0:
            raise RuntimeError("Cannot reset with an exhausted global budget")
        observation, info = super().reset(seed=seed, options=options)
        if self.shared.remaining == 0:
            self._done = True
            info["termination_reason"] = "global_oracle_budget"
        return observation, info

    def step(self, action):
        observation, reward, terminated, truncated, info = super().step(action)
        if self.shared.remaining == 0 and not info["success"]:
            info["termination_reason"] = "global_oracle_budget"
            terminated, truncated = False, True
        return observation, reward, terminated, truncated, info


def choose_action(strategy, model, rng, observation, mask):
    legal = np.flatnonzero(mask)
    if not legal.size:
        raise RuntimeError("Cannot select an action from an empty mask")
    if strategy == "frozen_masked_dqn":
        action, _ = model.predict(observation, deterministic=True)
        return int(action)
    return int(rng.choice(legal))


def run_search(grid, config, strategy, model, starts, budget, seed):
    shared = SharedOracle(grid, budget)
    episodes, seeds = [], []
    discovered = set()
    local_hits = successful = duplicates = 0
    with MaskedObservation(GlobalBudgetEnv(grid, config, shared)) as env:
        for episode, start in enumerate(starts, 1):
            if shared.remaining == 0:
                break
            before_calls, before_hits = shared.calls, shared.cross_episode_hits
            episode_seed = seed + episode - 1
            rng = np.random.default_rng(np.random.SeedSequence([RANDOM_POLICY_SEED, seed, episode]))
            observation, info = env.reset(seed=episode_seed, options={"start_position": start})
            invalid = 0
            while shared.remaining:
                action = choose_action(strategy, model, rng, observation, info["action_mask"])
                observation, _, terminated, truncated, info = env.step(action)
                invalid += int(info["invalid_action"])
                if terminated or truncated:
                    break

            new_seed = False
            if info["success"]:
                successful += 1
                zero, one = info["boundary"]
                key = (*zero, *one)
                new_seed = key not in discovered
                if new_seed:
                    discovered.add(key)
                    seeds.append(dict(zip(SEED_FIELDS, (
                        strategy, episode, *key,
                        float(grid.speed_list[zero[1]]), float(grid.release_time_list[zero[0]]),
                        float(grid.speed_list[one[1]]), float(grid.release_time_list[one[0]]),
                        shared.calls,
                    ))))
                else:
                    duplicates += 1
            requests = info["query_requests"]
            actual_calls = shared.calls - before_calls
            cross_hits = shared.cross_episode_hits - before_hits
            local_hits += info["cache_hits"]
            if requests != actual_calls + cross_hits + info["cache_hits"]:
                raise RuntimeError("Query accounting does not reconcile")
            episodes.append({
                "strategy": strategy, "episode": episode, "episode_seed": episode_seed,
                "start_row": start[0], "start_col": start[1],
                "decision_count": info["decision_count"], "query_requests": requests,
                "episode_unique_queries": info["unique_queries"], "actual_oracle_calls": actual_calls,
                "cross_episode_cache_hits": cross_hits, "episode_local_cache_hits": info["cache_hits"],
                "cumulative_oracle_calls": shared.calls, "success": info["success"],
                "boundary_zero": info["boundary"][0] if info["success"] else None,
                "boundary_one": info["boundary"][1] if info["success"] else None,
                "new_seed": new_seed, "invalid_actions": invalid,
                "termination_reason": info["termination_reason"],
            })
    return episodes, seeds, {
        "strategy": strategy, "episodes": len(episodes), "actual_oracle_calls": shared.calls,
        "query_requests": sum(row["query_requests"] for row in episodes),
        "cross_episode_cache_hits": shared.cross_episode_hits, "episode_local_cache_hits": local_hits,
        "successful_episodes": successful, "distinct_boundary_pairs": len(discovered),
        "duplicate_boundary_pairs": duplicates,
        "oracle_calls_at_new_seeds": [row["cumulative_oracle_calls"] for row in seeds],
        "invalid_actions": sum(row["invalid_actions"] for row in episodes),
        "stop_reason": "global_oracle_budget" if shared.remaining == 0 else "episode_limit",
    }
