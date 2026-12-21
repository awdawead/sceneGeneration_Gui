import argparse
import json
import random
import statistics
from pathlib import Path

import torch
from ..paths import OUTPUT_ROOT, search_inputs

if __package__:
    from .environment import BoundaryEnvironment, ROOT
    from .dqn_agent import choose, network
else:
    from environment import BoundaryEnvironment, ROOT
    from dqn_agent import choose, network


def resolve_target_boundary(env, state):
    state = tuple(state)
    current_label = env.get_label(state)
    for neighbor in env.get_neighbors(state):
        neighbor = tuple(neighbor)
        neighbor_label = env.get_label(neighbor)
        if current_label == env.target_label and neighbor_label != env.target_label:
            return state
        if current_label != env.target_label and neighbor_label == env.target_label:
            return neighbor
    return None


def evaluate(model, episodes, limit, seed, device):
    env = BoundaryEnvironment(seed=seed)
    rng = random.Random(seed)
    lengths, visits, found = [], [], set()
    for _ in range(episodes):
        state = env.reset()
        seen = {state}
        for step in range(limit + 1):
            target_state = resolve_target_boundary(env, state)
            if target_state is not None:
                lengths.append(step)
                found.add(target_state)
                break
            if step == limit:
                break
            if model is None:
                actions = env.get_valid_actions(state)
                action = rng.choice(actions) if actions else None
            else:
                action = choose(env, state, model, 0, device)
            if action is None:
                break
            state = env.next_state(state, action)
            seen.add(state)
        visits.append(len(seen))
    initial = lengths.count(0)
    moved = [n for n in lengths if n]
    return dict(episodes=episodes, max_steps=limit, seed=seed, target_label=env.target_label,
                success_count=len(lengths), failure_count=episodes-len(lengths),
                boundary_find_rate=len(lengths)/episodes,
                mean_steps_success=statistics.mean(lengths) if lengths else None,
                median_steps_success=statistics.median(lengths) if lengths else None,
                min_steps_success=min(lengths, default=None), max_steps_success=max(lengths, default=None),
                mean_unique_states_visited=statistics.mean(visits),
                unique_target_boundary_points_found=len(found), initial_boundary_success_count=initial,
                success_rate_excluding_initial_boundary=len(moved)/(episodes-initial) if episodes>initial else None,
                mean_steps_excluding_initial_boundary=statistics.mean(moved) if moved else None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=search_inputs()["model"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    saved = torch.load(args.model, map_location="cpu", weights_only=True)
    cfg = saved["config"]
    env = BoundaryEnvironment()
    columns = [v["source_column"] for v in saved["decision_space_config"]["variables"]]
    if columns != [v["source_column"] for v in env.variables] or env.target_label != saved["decision_space_config"]["target_label"]:
        raise ValueError("Variable order or target label mismatch")
    model = network(env.dimension, env.num_actions, cfg["hidden_layers"])
    model.load_state_dict(saved["online"])
    model.eval()
    params = cfg["evaluation_episodes"], cfg["max_steps_per_episode"], cfg["evaluation_seed"], "cpu"
    result = evaluate(model, *params)
    result.update(epsilon=0, model=args.model.name, episode=saved["episode"])
    comparison = {"dqn": result, "random": evaluate(None, *params)}
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    for name, data in (("dqn_evaluation_report", result), ("dqn_vs_random_report", comparison)):
        (OUTPUT_ROOT / (name + ".json")).write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(json.dumps(comparison, indent=2))


if __name__ == "__main__":
    main()
