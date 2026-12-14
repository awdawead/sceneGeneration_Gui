import csv
import json

import pytest

from scenario_04.paths import CONVERSION_CONFIG, SCENARIO_ROOT, SEARCH_CONFIG, search_inputs
from scenario_04.preprocessing.convert_simulation_data import convert
from scenario_04.runner import ScenarioFourRunner


def test_converted_data_is_selected_as_a_pair_and_runs_both_stages(tmp_path, monkeypatch):
    input_dir = tmp_path / "事件 样本"
    input_dir.mkdir()
    config = json.loads(CONVERSION_CONFIG.read_text(encoding="utf-8"))
    for index, distance in enumerate(config["expected_detection_distances"]):
        event = "当前工作阶段为过靶" if index % 2 else "未过靶"
        (input_dir / f"任务_带_下划线_7_102.9_102.1_24.5_{distance}.csv").write_text(
            f"事件内容,备注\n{event},过靶\n", encoding="gb18030"
        )
    monkeypatch.chdir(tmp_path)
    default = search_inputs()
    assert default["decision_space"].is_relative_to(SCENARIO_ROOT)
    run, report = convert(config, input_dir, tmp_path / "runs")
    assert report["conversion_passed"]
    assert report["label_1_count"] == report["label_0_count"] == 3
    search_config = json.loads(SEARCH_CONFIG.read_text(encoding="utf-8-sig"))
    search_config["simulation_run"] = str(run)
    search_config["search"].update(start_mode="fixed", start_state=[1, 0, 0, 0, 0])
    config_path = tmp_path / "search.json"
    config_path.write_text(json.dumps(search_config), encoding="utf-8")
    runner = ScenarioFourRunner(search_config=config_path)
    assert runner.describe()["shape"] == [6, 1, 1, 1, 1]
    result = runner.run(export=False)
    assert result["boundary"]["success"]
    assert result["filling"]["query_count"] == 6
    assert result["metadata"]["inputs"]["decision_space"]["path"] == str(run / "decision_space.csv")


def test_bad_rows_and_missing_combinations_block_dataset_activation(tmp_path):
    config = json.loads(CONVERSION_CONFIG.read_text(encoding="utf-8"))
    config["expected_detection_distances"] = [500]
    input_dir = tmp_path / "source"
    input_dir.mkdir()
    for speed, lon in ((7, 102.1), (9, 102.1), (7, 102.2)):
        (input_dir / f"任务_{speed}_102.9_{lon}_24.5_500.csv").write_text(
            "时间,事件内容\n1,正常\n", encoding="utf-8")
    (input_dir / "任务_9_102.9_102.2_24.5_500.csv").write_text(
        "时间,事件内容\n1\n", encoding="utf-8")
    run, report = convert(config, input_dir, tmp_path / "runs")
    assert not report["conversion_passed"]
    assert report["missing_count"] == 1
    assert "wrong field count" in (run / "conversion_errors.csv").read_text(encoding="utf-8")
    with (run / "missing_states.csv").open(encoding="utf-8", newline="") as file:
        missing = list(csv.DictReader(file))
    assert missing[0]["source_speed_knot"] == "9.0"
    assert missing[0]["source_lon"] == "102.2"
    assert not (run / "decision_space.csv").exists()
    config_path = tmp_path / "search.json"
    config_path.write_text(json.dumps({"simulation_run": str(run)}), encoding="utf-8")
    with pytest.raises(ValueError, match="未通过转换校验"):
        search_inputs(config_path)
