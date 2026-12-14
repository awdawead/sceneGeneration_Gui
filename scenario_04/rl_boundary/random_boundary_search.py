"""Reproducible random-walk baseline using environment boundary checks."""
import argparse
import json
import random
import statistics
from pathlib import Path
from ..paths import OUTPUT_ROOT

if __package__:
    from .environment import BoundaryEnvironment, ROOT
else:
    from environment import BoundaryEnvironment, ROOT


def run_search(env, episodes, max_steps, seed):
    rng = random.Random(seed)
    success_steps, visited_counts, found = [], [], set()
    for _ in range(episodes):
        state = env.reset()
        visited = {state}
        steps = 0
        while not env.is_target_boundary(state) and steps < max_steps:
            actions = env.get_valid_actions(state)
            if not actions:
                break
            state = env.next_state(state, rng.choice(actions))
            steps += 1
            visited.add(state)
        if env.is_target_boundary(state):
            success_steps.append(steps)
            found.add(state)
        visited_counts.append(len(visited))
    successes = len(success_steps)
    return {
        "episodes": episodes, "max_steps": max_steps, "seed": seed,
        "target_label": env.target_label, "success_count": successes,
        "failure_count": episodes - successes, "boundary_find_rate": successes / episodes,
        "mean_steps_success": statistics.mean(success_steps) if successes else None,
        "median_steps_success": statistics.median(success_steps) if successes else None,
        "min_steps_success": min(success_steps, default=None),
        "max_steps_success": max(success_steps, default=None),
        "mean_unique_states_visited": statistics.mean(visited_counts),
        "unique_target_boundary_points_found": len(found),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT / "random_boundary_search_report.json")
    args = parser.parse_args()
    if args.episodes < 1 or args.max_steps < 0:
        parser.error("episodes must be positive and max-steps nonnegative")
    report = run_search(BoundaryEnvironment(seed=args.seed), args.episodes, args.max_steps, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(report, indent=2)
    args.output.write_text(content + "\n", encoding="utf-8")
    print(content)


if __name__ == "__main__":
    main()
