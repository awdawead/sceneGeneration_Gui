"""Run from project root: python -m app.integrations.scenario_four."""
import argparse
import json

from .runner import ScenarioFourRunner


def main():
    parser = argparse.ArgumentParser(description="场景4：五维强化学习初值生成与种子填充")
    parser.add_argument("--mode", choices=("seed", "full", "fill"), default="full")
    parser.add_argument("--seed-file")
    parser.add_argument("--random-seed", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--max-iterations", type=int)
    parser.add_argument("--max-no-improvement", type=int)
    parser.add_argument("--max-queries", type=int)
    args = parser.parse_args()
    overrides = {key: getattr(args, key) for key in
                 ("max_iterations", "max_no_improvement", "max_queries")
                 if getattr(args, key) is not None}
    runner = ScenarioFourRunner()
    try:
        result = runner.run(args.mode, seed_file=args.seed_file, random_seed=args.random_seed,
                            max_steps=args.max_steps, filling_overrides=overrides)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"场景4运行失败：{exc}\n")
    print(json.dumps(dict(scenario_id=4, boundary_found=result["boundary"]["success"],
                          dqn_steps=result["boundary"]["steps"], filling=result["filling"],
                          output_directory=result["output_directory"]), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
