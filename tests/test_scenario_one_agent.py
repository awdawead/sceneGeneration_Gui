"""Exercise the actual local model against the scenario-1 CSV oracle."""

import csv
from threading import Event

import pytest

from app.core.models import ExperimentConfig
from app.integrations.case2_agent import Case2AgentRunner
from app.scenarios.scenario_one import load_truth
from app.services.csv_dataset import load_csv_dataset
from app.services.export_service import export_results


def test_invalid_black_box_coordinates():
    table = load_truth()
    for a, b in ((1, 2), (0, 2.01), (2720, 2)):
        with pytest.raises(KeyError):
            table.query(a, b)


def test_incomplete_csv_rejected(tmp_path):
    path = tmp_path / "incomplete.csv"
    path.write_text("scenario_id,a,b,binary_result\n1,0,2,0\n1,20,2,1\n1,0,2.1,0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="缺少网格节点"):
        load_csv_dataset(path)


def test_actual_frozen_agent_queries_csv_and_confirms_pair(monkeypatch):
    runner = Case2AgentRunner()
    # Check every oracle read uses the lookup API, not pre-scanned labels.
    from app.services.csv_dataset import CsvGridDataset
    original = CsvGridDataset.query
    reads = []

    def lookup(self, a, b):
        label = original(self, a, b)
        reads.append((a, b, label))
        return label

    monkeypatch.setattr(CsvGridDataset, "query", lookup)
    config = ExperimentConfig(max_evaluations=200, search_iterations=200)
    seed_signals, query_signals = [], []
    seeds, events = runner.run(1, config, Event(), Event(),
                               lambda i, p: seed_signals.append(p),
                               lambda i, p: query_signals.append(p))
    assert reads
    assert len(reads) == runner.last_metadata["oracle_calls"]
    assert [(p.a, p.b, int(p.target_value)) for p in events if not p.cache_hit] == reads
    assert len(query_signals) == len(events)
    assert runner.last_metadata["termination_reason"] == "boundary_found"
    assert len(seeds) == len(seed_signals) == 2
    assert {p.score for p in seeds} == {0, 1}
    assert abs(seeds[0].grid_row - seeds[1].grid_row) + abs(seeds[0].grid_col - seeds[1].grid_col) == 1
    assert all(any(e.a == s.a and e.b == s.b for e in events) for s in seeds)
    assert not any(e.is_critical for e in events)
    assert runner.last_metadata["optimization_executed"] is False


def test_budget_exhaustion_has_no_false_seeds(tmp_path):
    runner = Case2AgentRunner()
    config = ExperimentConfig(max_evaluations=2, search_iterations=1)
    seeds, events = runner.run(1, config, Event(), Event(), lambda *_: None, lambda *_: None)
    assert runner.last_metadata["oracle_calls"] <= 2
    if not runner.last_metadata["success"]:
        assert seeds == []
        export_results(tmp_path, config, seeds, events, metadata=runner.last_metadata)
        with (tmp_path / "seed_points.csv").open(encoding="utf-8-sig") as stream:
            assert list(csv.DictReader(stream)) == []


def test_stop_keeps_queries_and_other_scenarios_rejected():
    runner = Case2AgentRunner()
    stop = Event()
    def on_query(*_):
        stop.set()
    seeds, events = runner.run(1, ExperimentConfig(), Event(), stop, lambda *_: None, on_query)
    assert seeds == [] and len(events) == 1
    assert runner.last_metadata["termination_reason"] == "stopped"
    with pytest.raises(ValueError, match="仅允许用于场景1"):
        runner.run(2, ExperimentConfig(), Event(), Event(), lambda *_: None, lambda *_: None)
