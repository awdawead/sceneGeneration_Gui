from __future__ import annotations

import time
import logging
from threading import Event

from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot

from app.core.models import ExperimentConfig, SearchPoint, SeedPoint
from app.integrations.case2_agent import Case2AgentRunner
from app.scenarios.base import BaseScenario
from app.algorithms.seed_filling import SeedFillingRunner


class ExperimentWorker(QObject):
    seed_progress = pyqtSignal(int, object)
    search_progress = pyqtSignal(int, object)
    frame_ready = pyqtSignal(object)
    saved = pyqtSignal(str)
    phase_changed = pyqtSignal(str)
    completed = pyqtSignal(object, object, object)
    failed = pyqtSignal(str)

    def __init__(self, scenario: BaseScenario, config: ExperimentConfig, pause: Event, stop: Event,
                 mode="seed", initial_seeds=None, seed_metadata=None, previous_results=None) -> None:
        super().__init__()
        self.scenario, self.config, self.pause, self.stop = scenario, config, pause, stop
        self.mode = mode
        self.initial_seeds = list(initial_seeds or [])
        self.animate = False
        self._frame = []
        self._next_frame = 0.0
        self.seed_metadata = dict(seed_metadata or {})
        self.previous_results = list(previous_results or [])

    def _progress(self, iteration, point):
        if not self.animate:
            self.search_progress.emit(iteration, point)
            return
        self._frame.append((iteration, point))
        if point.stage != "seed_filling" or iteration == 0 or len(self._frame) >= 32 or time.monotonic() >= self._next_frame:
            self._flush_frame()

    def _flush_frame(self):
        if self._frame:
            self.stop.wait(max(0, self._next_frame - time.monotonic()))
            self.frame_ready.emit(self._frame)
            self._frame = []
            self._next_frame = time.monotonic() + 0.04

    @pyqtSlot(object)
    def save(self, export):
        try:
            export()
            self.saved.emit("试验结果已保存")
        except Exception:
            logging.exception("Experiment export failed")
            self.saved.emit("自动保存失败，当前结果仍保留，可重试导出")

    @pyqtSlot()
    def run(self) -> None:
        try:
            if not self.scenario.config.implemented or self.scenario.config.scenario_id != 1:
                raise ValueError("当前场景尚未配置算法")
            if self.mode == "fill":
                seeds, results, metadata = self.initial_seeds, self.previous_results, self.seed_metadata
            else:
                self.phase_changed.emit("seed")
                runner = Case2AgentRunner()
                seeds, results = runner.run(
                    1, self.config, self.pause, self.stop,
                    lambda i, p: self.seed_progress.emit(i, p),
                    self._progress,
                    decision_grid=self.scenario.decision_grid,
                )
                metadata = runner.last_metadata
            metadata = dict(metadata)
            if (self.mode in ("full", "fill") and not self.stop.is_set()
                    and metadata.get("termination_reason") != "stopped"):
                if metadata.get("decision_grid") != self.scenario.decision_grid.parameters:
                    raise ValueError("决策网格已变化，请重新确认初始种子")
                self.phase_changed.emit("fill")
                filler = SeedFillingRunner()
                filling_results = filler.run(
                    self.config, seeds, self.pause, self.stop,
                    self._progress, metadata.get("csv_sha256"),
                    decision_grid=self.scenario.decision_grid,
                    allow_random_initial=True,
                )
                if filler.initial_seed is not None and filler.initial_seed.source == "random_grid":
                    seeds = [p for p in seeds if p.source != "random_grid"] + [filler.initial_seed]
                    self.seed_progress.emit(len(seeds), filler.initial_seed)
                results = list(results) + filling_results
                metadata["seed_selection_reason"] = metadata.get("seed_selection_reason", metadata["termination_reason"])
                metadata["seed_filling"] = filler.last_metadata
                metadata["termination_reason"] = filler.last_metadata["termination_reason"]
                metadata["optimization_executed"] = True
            self._flush_frame()
            self.completed.emit(seeds, results, metadata)
        except Exception as exc:  # worker boundary: report to UI
            self._flush_frame()
            self.failed.emit(str(exc))

