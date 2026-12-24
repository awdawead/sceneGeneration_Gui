import json

import pytest
from PyQt6.QtWidgets import QApplication, QMessageBox

from scenario_03.ui import scenario_03_page as ui


@pytest.fixture
def page(monkeypatch, tmp_path):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    monkeypatch.setattr(ui, "LOG_PATH", tmp_path / "scene3_experiments.log")
    app = QApplication.instance() or QApplication([])
    widget = ui.ScenarioThreePage()
    monkeypatch.setattr(ui, "ROOT", tmp_path)
    yield widget
    widget.close()
    widget.deleteLater()
    app.processEvents()


def test_ranges_preserve_pairs_and_original_indices(page, monkeypatch):
    notices = []
    monkeypatch.setattr(QMessageBox, "warning", lambda _, title, text: notices.append(text))
    assert page.tabs.tabText(1) == "技术指标"
    assert page.target_combo.currentText() == "结果 1（成功）"
    assert len(page.domain_inputs) == 6
    assert page.total == 32 * 31 * 30
    row = page.domain_inputs[0]
    row["minimum"].setValue(102.86603725)
    assert not any(b.isEnabled() for b in (page.trial_button, page.seed_button, page.start_button))
    assert page.apply_domain()
    assert page.domain.position_indices[0] == tuple(range(3, 20))
    assert page.total == 17 * 31 * 30
    assert page.single_boxes[0].currentData() == 3
    page.single_boxes[0].setCurrentIndex(1)
    page.trial_button.click()
    assert page.visual_state[0] == 4
    assert page.metrics[10].text() == "1"
    assert page.trial_result.text() == f"结果：{page.domain.label(page.visual_state)}"
    page.display_combo.setCurrentIndex(0)
    assert len(list(page.truth_plot._visible_points())) == 17
    assert "17 个点" in page.truth_summary.text()

    domain = page.domain
    row["minimum"].setValue(103)
    assert not page.apply_domain() and notices
    assert page.domain is domain
    page.reset()
    assert page.domain is page.full_domain
    assert page.total == 32 * 31 * 30
    assert page.start_button.isEnabled() and page.visual_state == [0, 1, 2]
    page.target_combo.setCurrentIndex(page.target_combo.findData(0))
    assert "失败率" in page.truth_summary.text()
    assert page.metrics[1].text() == str(page.total - page.ones)
    assert page.metric_labels[2][0].text() == "失败率真值"
    page.search_plot.observed.update({(0, 1, 2): 0, (0, 1, 3): 0, (0, 1, 4): 1})
    page._update_progress()
    assert page.metrics[3].text() == "2"


def test_catalog_step_and_overlap(page):
    domain = page.full_domain
    settings = domain.default_ranges()
    settings[0].update(maximum=102.86603725, step=0.00098755)
    # P04 and P20 share the last longitude, but have distinct latitudes.
    assert domain.restricted(settings).position_indices[0] == (0, 1, 2, 3, 19)
    settings[1]["minimum"] = 24.61
    assert domain.restricted(settings).position_indices[0] == (0, 1, 2, 3)
    settings[0]["step"] = 0.0005
    with pytest.raises(ValueError, match="间隔"):
        domain.restricted(settings)
    settings = domain.default_ranges()
    for row in (0, 2):
        settings[row]["maximum"] = settings[row]["minimum"]
    with pytest.raises(ValueError, match="重叠"):
        domain.restricted(settings)
    settings[1]["maximum"] = settings[1]["minimum"]
    with pytest.raises(ValueError, match="配对"):
        domain.restricted(settings)


def test_restricted_search_fill_and_log(page):
    page.domain_inputs[0]["minimum"].setValue(102.86603725)
    assert page.apply_domain()
    page.iterations_spin.setValue(2)
    page.start()
    assert not page.parameters.isEnabled()
    page.worker_thread.join(timeout=20)
    assert not page.worker_thread.is_alive()
    worker = page.worker
    page._run_worker()
    assert page.status.text() == "已完成", worker.error or page.log_page.editor.toPlainText()
    assert page.seed_table.rowCount() == 1
    assert page.fill_button.isEnabled()
    assert 0 < len(worker.result["filling"]["history"]) <= 2
    assert worker.result["filling"]["termination_reason"] == "iteration_limit"
    assert page.search_plot.observed
    assert all(s in page.domain.state_labels for s in page.search_plot.observed)
    effective = json.loads((page.run_dir / "effective_config.json").read_text(encoding="utf-8"))
    assert effective["valid_scenarios"] == page.total
    assert effective["position_indices"][0] == list(range(3, 20))
    assert effective["filling_max_iterations"] == 2
    page.log_page.clear_button.click()
    assert page.log_page.editor.toPlainText() == ""
    page.log_page.reload_button.click()
    history = page.log_page.editor.toPlainText()
    assert all(word in history for word in ("本轮配置", "六维取值域", "算法参数", "本轮实验结果"))
    page.domain_inputs[0]["minimum"].setValue(102.8630746)
    assert not page.fill_button.isEnabled()
    assert page.apply_domain() and page.cached_boundary is None
    assert not page.search_plot.observed and page.process_table.rowCount() == 0


def test_single_rl_seed_reaches_all_successes_on_reference_grid(page, monkeypatch):
    calls = []
    original_search = ui.search

    def track_search(*args, **kwargs):
        calls.append(kwargs["seed"])
        return original_search(*args, **kwargs)

    monkeypatch.setattr(ui, "search", track_search)
    page.start()
    page.worker_thread.join(timeout=20)
    worker = page.worker
    assert not page.worker_thread.is_alive()
    page._run_worker()
    assert page.status.text() == "已完成", worker.error or page.log_page.editor.toPlainText()
    assert calls == [40] and page.seed_table.rowCount() == 1
    result = worker.result["filling"]
    assert result["seed_count"] == 1 and result["orders_hit"] == 6
    assert result["termination_reason"] == "no_improvement"
    expected = {s for s, label in page.domain.state_labels.items() if label == 1}
    assert set(result["critical_states"]) == expected
    assert page.critical_table.rowCount() == len(expected)
    assert page.metrics[5].text() == "0.00%"
    assert len(page.search_plot.observed) == page.boundary_calls + page.filling_calls
    assert 0 < page.filling_calls < page.budget_spin.value()
    assert "停止原因" in page.log_page.editor.toPlainText()
