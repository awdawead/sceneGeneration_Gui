"""Greedy DQN boundary search for scenario 03."""

import argparse
import json
from pathlib import Path

import torch

from ..domain import SEARCH_CONFIG
from .environment import ScenarioThreeEnvironment
from .evaluate_dqn import _state_record, load_model
from .train_dqn import DEFAULT_OUT, _settings


@torch.no_grad()
def _choose_unvisited(env, state, model, visited):
    """Choose the highest-Q legal action that does not revisit a state.

    The original six-action mask remains authoritative.  A visited-state
    filter is applied only after the legal actions have been obtained; if all
    legal actions revisit a state, the original legal action set is restored.
    """
    valid_actions = env.get_valid_actions(state)
    if not valid_actions:
        return None
    fresh_actions = [
        action for action in valid_actions
        if env.next_state(state, action) not in visited
    ]
    candidates = fresh_actions or list(valid_actions)
    observation = torch.tensor(env.get_observation(state), dtype=torch.float32)
    values = model(observation)
    return max(candidates, key=lambda action: float(values[action].item()))


def search(model_path, *, config=SEARCH_CONFIG, data=None, seed=42, max_steps=100, start_state=None,
           target_label=None, domain=None):
    _, space_config = _settings(config)
    env = ScenarioThreeEnvironment(data_path=data, config_path=space_config, search_config_path=config,
                                   seed=seed, target_label=target_label, domain=domain)
    model, _ = load_model(model_path)
    state = env.reset(start_state)
    start = state
    trajectory = [state]
    visited = {state}
    queried = {state}
    masked_action_count = 0
    illegal_action_attempts = 0
    boundary = None
    steps = 0
    while steps < max_steps:
        boundary = env.boundary_pair(state)
        if boundary:
            target, opposite = boundary
            queried.add(opposite)
            break
        masked_action_count += env.num_actions - len(env.get_valid_actions(state))
        action = _choose_unvisited(env, state, model, visited)
        if action is None:
            break
        if not env.get_action_mask(state)[action]:
            illegal_action_attempts += 1
            break
        state = env.next_state(state, action)
        trajectory.append(state)
        visited.add(state)
        queried.add(state)
        steps += 1
    success = boundary is not None
    result = {
        "target_label": env.target_label,
        "success": success,
        "steps": len(trajectory) - 1,
        "unique_queried_states": len(queried),
        "query_count": len(queried),
        "start_state": _state_record(env, start),
        "boundary_pair": {
            "target_side": _state_record(env, boundary[0]),
            "opposite_side": _state_record(env, boundary[1]),
            "labels": [env.get_label(boundary[0]), env.get_label(boundary[1])],
        } if success else None,
        "trajectory": [_state_record(env, item) for item in trajectory],
        "illegal_action_attempts": illegal_action_attempts,
        "masked_action_count": masked_action_count,
        "model_path": str(Path(model_path).resolve()),
    }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=SEARCH_CONFIG)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--start-state", type=int, nargs=3)
    parser.add_argument("--target-label", type=int, choices=(0, 1))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT / "boundary_search.json")
    args = parser.parse_args()
    result = search(args.model, config=args.config, data=args.data, seed=args.seed, max_steps=args.max_steps, start_state=args.start_state, target_label=args.target_label)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

