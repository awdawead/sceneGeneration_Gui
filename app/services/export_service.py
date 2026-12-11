"""Persist independent seed-selection and filling records."""

import csv
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from app.core.models import ExperimentConfig, ScenarioConfig, SearchPoint, SeedPoint
from .animation_service import export_demo_animation
from .result_summary import effective_initials, discovered_scenes, discovery_round, summarize, APPLICATION_NAME
from app.core.models import ExperimentSnapshot

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def make_run_dir(scenario_id: int, root: Path | None = None) -> Path:
    base = root if root is not None else PROJECT_ROOT / "outputs"
    path = base / f"scenario_{scenario_id:02d}" / f"run_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def export_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    names = fieldnames or (list(rows[0]) if rows else [])
    if not names:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)


def export_results(
    run_dir: Path, config: ExperimentConfig, seeds: list[SeedPoint],
    results: list[SearchPoint], scenario_config: ScenarioConfig | None = None,
    metadata: dict | None = None,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "application_name": APPLICATION_NAME,
        "stage": "seed_and_filling" if (metadata or {}).get("optimization_executed") else "rl_seed_selection",
        "random_seed": config.random_seed,
        "objective_direction": config.direction.value,
        "oracle_budget": config.max_evaluations, "max_decisions": config.search_iterations,
        "filling_max_iterations": config.filling_max_iterations,
        "filling_max_no_improvement": config.filling_max_no_improvement,
        "scenario": asdict(scenario_config) if scenario_config else None,
    }
    (run_dir / "config.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    import math
    shape = (metadata or {}).get("grid_shape", [])
    summary = summarize(ExperimentSnapshot(results=results, seeds=seeds),
                        math.prod(shape) if shape else 0, config.evaluation_mode)
    # Use the configured mesh shape when available, never the original table's size.
    if scenario_config:
        from app.core.decision_grid import DecisionGrid
        summary = summarize(ExperimentSnapshot(results=results, seeds=seeds),
                            len(DecisionGrid.from_parameters({key: getattr(scenario_config, key)
                                for key in ("a_min", "a_max", "a_step", "b_min", "b_max", "b_step")}).points),
                            config.evaluation_mode)
    exported_metadata = dict(metadata or {}, display_statistics=asdict(summary))
    (run_dir / "run_metadata.json").write_text(json.dumps(exported_metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    seed_rows = [
        {"a": p.a, "b": p.b, "binary_result": int(p.score), "grid_row": p.grid_row,
         "grid_col": p.grid_col, "query": p.iteration, "confirmed": p.confirmed, "source": p.source}
        for p in seeds
    ]
    export_csv(run_dir / "seed_points.csv", seed_rows,
               ["a", "b", "binary_result", "grid_row", "grid_col", "query", "confirmed", "source"])
    def query_row(p):
        return {
            "query": p.iteration, "a": p.a, "b": p.b, "binary_result": int(p.target_value),
            "grid_row": p.grid_row, "grid_col": p.grid_col, "decision": p.decision,
            "action": p.action, "kind": p.kind, "cache_hit": p.cache_hit,
            "confirmed_seed": p.confirmed_seed, "elapsed_ms": p.elapsed_ms,
            "stage": p.stage, "is_critical": p.is_critical,
        }
    seed_results = [p for p in results if p.stage == "seed_selection"]
    filling_results = [p for p in results if p.stage == "seed_filling"]
    names = list(query_row(SearchPoint(0, 0, 0, 0, 0, False)))
    export_csv(run_dir / "optimization_process.csv", [query_row(p) for p in results], names)
    export_csv(run_dir / "initial_values.csv", [
        {"a": p.a, "b": p.b, "binary_result": p.score,
         "discovery_round": discovery_round(p, results), "confirmed": p.confirmed, "source": p.source}
        for p in effective_initials(seeds, config.evaluation_mode)],
        ["a", "b", "binary_result", "discovery_round", "confirmed", "source"])
    export_csv(run_dir / "critical_scenarios.csv", [query_row(p) for p in discovered_scenes(results)], names)
    query_rows = [
        {"query": p.iteration, "a": p.a, "b": p.b, "binary_result": int(p.target_value),
         "grid_row": p.grid_row, "grid_col": p.grid_col, "decision": p.decision,
         "action": p.action, "kind": p.kind, "cache_hit": p.cache_hit,
         "confirmed_seed": p.confirmed_seed, "elapsed_ms": p.elapsed_ms}
        for p in seed_results
    ]
    export_csv(run_dir / "query_trajectory.csv", query_rows,
               ["query", "a", "b", "binary_result", "grid_row", "grid_col", "decision",
                "action", "kind", "cache_hit", "confirmed_seed", "elapsed_ms"])
    bounds = (scenario_config.a_min, scenario_config.a_max, scenario_config.b_min, scenario_config.b_max) if scenario_config else (0, 2700, 2, 5)
    target = 1 if config.direction.value == "最大化" else 0
    filling_seeds = filling_results[:1] or next(([p] for p in seeds if p.confirmed and p.score == target), [])
    export_demo_animation(run_dir / "seed_selection.gif", seed_results,
                          "Initial value generation - chronological query path", bounds=bounds,
                          show_path=True)
    if (metadata or {}).get("optimization_executed"):
        names = list(query_row(SearchPoint(0, 0, 0, 0, 0, False)))
        export_csv(run_dir / "search_results.csv", [query_row(p) for p in filling_results], names)
        critical = discovered_scenes(results)
        export_demo_animation(run_dir / "search_process.gif", filling_results,
                              "Seed filling scenario optimization", bounds=bounds, seeds=filling_seeds, by_round=True)
        if critical:
            export_demo_animation(run_dir / "critical_scenarios.gif", critical,
                                  "Discovered critical scenes", bounds=bounds)
