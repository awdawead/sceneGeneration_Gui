"""Evaluate a scenario-03 DQN and save a complete JSON report."""

import argparse
import json
import random
from pathlib import Path

import torch

from .dqn_agent import choose, network
from .environment import ScenarioThreeEnvironment
from .train_dqn import DEFAULT_OUT, _settings
from ..domain import SEARCH_CONFIG


def load_model(model_path):
    saved = torch.load(Path(model_path), map_location="cpu", weights_only=True)
    hidden = tuple(saved.get("hidden_layers", (64, 64)))
    model = network(6, 6, hidden)
    model.load_state_dict(saved.get("online", saved.get("model_state")))
    model.eval()
    return model, saved


def evaluate(model_path, *, config=SEARCH_CONFIG, data=None, episodes=10, max_steps=100, seed=42, target_label=None):
    search, space_config = _settings(config)
    env = ScenarioThreeEnvironment(data_path=data, config_path=space_config, search_config_path=config, seed=seed, target_label=target_label)
    model, saved = load_model(model_path)
    rng = random.Random(seed)
    records = []
    masked_total = 0
    illegal_attempts = 0
    for episode in range(episodes):
        state = env.reset()
        start = state
        trajectory = [state]
        queried = {state}
        success_pair = env.boundary_pair(state)
        steps = 0
        while success_pair is None and steps < max_steps:
            masked_total += env.num_actions - len(env.get_valid_actions(state))
            action = choose(env, state, model, 0.0, rng=rng)
            if action is None:
                break
            next_state, _, _, info = env.step(action)
            if info.get("invalid_action"):
                illegal_attempts += 1
                break
            state = next_state
            queried.add(state)
            trajectory.append(state)
            steps += 1
            success_pair = env.boundary_pair(state)
        if success_pair:
            target_state, opposite_state = success_pair
            pair = {
                "target_side": _state_record(env, target_state),
                "opposite_side": _state_record(env, opposite_state),
            }
        else:
            pair = None
        records.append({
            "episode": episode + 1, "success": bool(success_pair), "steps": steps,
            "unique_queried_states": len(queried), "boundary_pair": pair,
            "start_state": _state_record(env, start), "trajectory": [list(item) for item in trajectory],
        })
    success_count = sum(item["success"] for item in records)
    report = {
        "target_label": env.target_label,
        "success": success_count > 0,
        "success_count": success_count,
        "failure_count": episodes - success_count,
        "episodes": episodes,
        "steps": [item["steps"] for item in records],
        "unique_queried_states": [item["unique_queried_states"] for item in records],
        "boundary_pair": next((item["boundary_pair"] for item in records if item["boundary_pair"]), None),
        "start_state": records[0]["start_state"] if records else None,
        "illegal_action_attempts": illegal_attempts,
        "masked_action_count": masked_total,
        "model_path": str(Path(model_path).resolve()),
        "episodes_detail": records,
        "state_dim": 6,
        "action_dim": 6,
        "model_target_label": saved.get("target_label"),
    }
    return report


def _state_record(env, state):
    return {
        "state_index": list(state),
        "point_ids": list(env.domain.state_to_position_ids(state)),
        "coordinates": list(env.domain.state_to_coordinates(state)),
        "label": env.get_label(state),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=SEARCH_CONFIG)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target-label", type=int, choices=(0, 1))
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT / "evaluation_report.json")
    args = parser.parse_args()
    report = evaluate(args.model, config=args.config, data=args.data, episodes=args.episodes, max_steps=args.steps, seed=args.seed, target_label=args.target_label)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

