"""Run scenario 03 Seed Filling from a DQN boundary-search result."""

import argparse
import json
from pathlib import Path

from ..domain import CONFIG, SEARCH_CONFIG, ScenarioThreeDomain
from .search import fill, load_boundary_seed, write_outputs


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "assets/configs/seed_filling_config.json"
DEFAULT_BOUNDARY = ROOT / "assets/baseline_proxy/boundary_search.json"
DEFAULT_OUTPUT = ROOT / "assets/baseline_proxy/seed_filling"


def run(*, boundary_path=DEFAULT_BOUNDARY, config_path=DEFAULT_CONFIG, output_dir=DEFAULT_OUTPUT, target_label=None):
    config = json.loads(Path(config_path).read_text(encoding="utf-8-sig"))
    target = config["target_label"] if target_label is None else target_label
    if target not in (0, 1):
        raise ValueError("target_label 必须为0或1")
    domain = ScenarioThreeDomain(CONFIG)
    seed, boundary = load_boundary_seed(boundary_path, target)
    result = fill(
        domain,
        seed,
        target_label=target,
        max_queries=config["max_queries"],
        max_iterations=config["max_iterations"],
        boundary=boundary,
        seed_id=config.get("seed_id", "boundary_target_1"),
    )
    csv_path, report_path = write_outputs(result, domain, output_dir, boundary_path=boundary_path)
    return dict(result, critical_scenarios_path=str(csv_path), report_path=str(report_path))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--boundary", type=Path, default=DEFAULT_BOUNDARY)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--target-label", type=int, choices=(0, 1))
    args = parser.parse_args()
    print(json.dumps(run(boundary_path=args.boundary, config_path=args.config, output_dir=args.output_dir, target_label=args.target_label), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

