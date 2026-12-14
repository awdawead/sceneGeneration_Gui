import csv
import hashlib
import json
from pathlib import Path

import pytest

from app.integrations.scenario_four.paths import ASSET_ROOT, PROJECT_ROOT
from app.integrations.scenario_four.runner import ScenarioFourRunner
from app.integrations.scenario_four.seed_filling.search import search
from app.scenarios.registry import build_registry


def test_assets_are_local_and_scene_one_remains_independent():
    runner = ScenarioFourRunner()
    description = runner.describe()
    assert description["scenario_id"] == 4
    assert description["dimension"] == 5
    assert description["shape"] == [6, 5, 7, 12, 12]
    assert description["frontend_connected"] is True
    assert ASSET_ROOT.is_relative_to(PROJECT_ROOT)
    baseline = json.loads((ASSET_ROOT / "baseline_v1/baseline_summary.json").read_text())
    assert hashlib.sha256((ASSET_ROOT / "baseline_v1/dqn_best.pt").read_bytes()).hexdigest() == baseline["sha256"]["dqn_best.pt"]
    registry = build_registry()
    assert registry[1].config.implemented
    assert not registry[4].config.implemented  # Legacy two-variable controller excludes the separate 5D page.


def test_real_model_full_run_and_separate_fill_export(tmp_path):
    runner = ScenarioFourRunner()
    data = ASSET_ROOT / "data/processed/decision_space.csv"
    original_hash = hashlib.sha256(data.read_bytes()).digest()
    result = runner.run(output_root=tmp_path, filling_overrides={"max_iterations": 12})
    boundary = result["boundary"]
    assert boundary["success"] is True
    assert boundary["steps"] == 3
    assert boundary["state_index"] == [4, 0, 5, 9, 0]
    assert boundary["boundary_pair"]["is_adjacent"] is True
    history = result["filling_history"]
    assert history[0]["state"] == tuple(boundary["state_index"])
    assert len({e["state"] for e in history}) == len(history)
    assert result["filling"]["iterations"] == 12
    folder = Path(result["output_directory"])
    with (folder / "filling/trajectory.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len(history)
    assert all(f"i{i}" in rows[0] for i in range(1, 6))
    assert all(v["source_column"] in rows[0] for v in runner.describe()["variables"])
    replay = runner.run("fill", seed_file=folder / "boundary_seed.json", export=False,
                        filling_overrides={"max_iterations": 12})
    assert replay["filling_history"] == history
    assert replay["output_directory"] is None
    assert hashlib.sha256(data.read_bytes()).digest() == original_hash


def test_failed_dqn_keeps_skip_behavior_without_random_seed(monkeypatch):
    record = dict(source="dqn", task_id="interference_boundary_search",
                  decision_space_shape=[6, 5, 7, 12, 12], success=False,
                  boundary_pair=None, is_boundary=False, state_index=None, label=None)
    monkeypatch.setattr("app.integrations.scenario_four.runner.find_boundary", lambda **kw: record)
    result = ScenarioFourRunner().run(export=False)
    assert result["filling"]["status"] == "skipped"
    assert result["filling"]["termination_reason"] == "dqn_no_boundary"
    assert result["filling_history"] == []


def test_invalid_request_does_not_silently_run_another_mode():
    runner = ScenarioFourRunner()
    with pytest.raises(ValueError, match="mode"):
        runner.run("unknown", export=False)
    with pytest.raises(ValueError, match="seed_file"):
        runner.run("fill", export=False)


def test_filling_query_budget_and_unsupported_target():
    runner = ScenarioFourRunner()
    result = runner.run(export=False, filling_overrides={"max_queries": 2})
    assert result["filling"]["query_count"] == 2
    assert result["filling"]["termination_reason"] == "max_queries"
    cfg = json.loads((ASSET_ROOT / "configs/seed_filling_config.json").read_text())
    with pytest.raises(ValueError):
        search(None, [], dict(cfg, target_label=0))
