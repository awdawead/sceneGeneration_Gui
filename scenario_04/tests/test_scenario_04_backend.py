import csv
import hashlib
import json
from pathlib import Path

import pytest

from scenario_04.domain import default_domain
from scenario_04.paths import ASSET_ROOT, SCENARIO_ROOT
from scenario_04.runner import ScenarioFourRunner
from scenario_04.seed_filling.search import search


def test_assets_are_local_to_scenario_04():
    runner = ScenarioFourRunner()
    description = runner.describe()
    assert description["scenario_id"] == 4
    assert description["dimension"] == 5
    assert description["shape"] == [6, 5, 7, 12, 12]
    assert description["frontend_connected"] is True
    assert ASSET_ROOT.is_relative_to(SCENARIO_ROOT)
    baseline = json.loads((ASSET_ROOT / "baseline_v1/baseline_summary.json").read_text())
    assert hashlib.sha256((ASSET_ROOT / "baseline_v1/dqn_best.pt").read_bytes()).hexdigest() == baseline["sha256"]["dqn_best.pt"]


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


def test_unsuccessful_dqn_uses_a_feasible_random_seed_even_if_its_label_is_zero(monkeypatch):
    record = dict(source="dqn", task_id="interference_boundary_search",
                  decision_space_shape=[6, 5, 7, 12, 12], success=False,
                  boundary_pair=None, is_boundary=False, state_index=None, label=None,
                  termination_reason="no_boundary")
    monkeypatch.setattr("scenario_04.runner.find_boundary",
                        lambda **kw: dict(record, selected_axis_indices=kw["environment"].selected_axes))
    runner = ScenarioFourRunner()
    domain = default_domain(runner.describe())
    domain[0] = dict(minimum=8, maximum=16, step=4)
    result = runner.run(export=False, domain=domain, random_seed=25, filling_overrides={"max_iterations": 5})
    history = result["filling_history"]
    filling = result["filling"]
    assert result["boundary"]["success"] is False
    assert filling["seed_source"] == "random_grid"
    assert filling["supplied_seed_count"] == 0
    assert history[0]["state"] == (4, 3, 2, 4, 4)
    assert history[0]["source"] == "random_initial" and history[0]["label"] == 0
    assert history[1]["source"] == "global"
    assert all(event["state"][0] in {0, 2, 4} for event in history)
    assert filling["query_count"] == len(history) > 1
    assert filling["new_critical_count"] == filling["label_1_count"]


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
        search(None, [], dict(cfg, target_label=2))


def test_zero_target_and_combined_export(tmp_path):
    runner = ScenarioFourRunner()
    result = runner.run(output_root=tmp_path, random_seed=42,
                        filling_overrides={"target_label": 0, "max_iterations": 50})
    boundary, history = result["boundary"], result["filling_history"]
    assert boundary["label"] == history[0]["label"] == 0
    assert tuple(boundary["state_index"]) == history[0]["state"]
    assert result["filling"]["label_0_count"] == result["filling"]["critical_scene_count"]
    folder = Path(result["output_directory"])
    for filename, events in (("critical_scenes.csv", boundary["label_reads"] + history),
                             ("filling/filling_critical_scenes.csv", history)):
        expected = {tuple(e["state"]) for e in events if e["label"] == 0}
        with (folder / filename).open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == len(expected) > 0
        assert all(row["label"] == "0" for row in rows)
        assert {tuple(int(row[f"i{i}"]) for i in range(1, 6)) for row in rows} == expected

