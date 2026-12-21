"""Scenario-isolated seed selection and seed-filling workflow."""

import logging
import time
from threading import Event

from PyQt6.QtCore import QObject, QThread, pyqtSignal

from app.core.enums import EvaluationMode, RunState
from app.core.models import ExperimentConfig, ExperimentSnapshot, SearchPoint
from app.scenarios.registry import build_registry
from app.services.export_service import export_results, make_run_dir
from app.workers.experiment_worker import ExperimentWorker


class ExperimentController(QObject):
    snapshot_changed = pyqtSignal(object)
    log_message = pyqtSignal(str)
    state_changed = pyqtSignal(object)
    _save_requested = pyqtSignal(object)

    def __init__(self) -> None:
        super().__init__()
        self.scenarios = build_registry()
        self.current_id = 1
        self.configs = {
            sid: ExperimentConfig(evaluation_mode=EvaluationMode.BINARY,
                                  max_evaluations=200, search_iterations=200, seed_count=2)
            for sid in self.scenarios
        }
        self.config.max_evaluations = min(self.config.max_evaluations, len(self.scenario.decision_grid.points))
        self.snapshots = {sid: ExperimentSnapshot(total_iterations=cfg.max_evaluations)
                          for sid, cfg in self.configs.items()}
        self.thread = None
        self.worker = None
        self.pause_event, self.stop_event = Event(), Event()

    @property
    def config(self):
        return self.configs[self.current_id]

    @property
    def snapshot(self):
        return self.snapshots[self.current_id]

    @snapshot.setter
    def snapshot(self, value):
        self.snapshots[self.current_id] = value

    @property
    def scenario(self):
        return self.scenarios[self.current_id]

    @property
    def busy(self) -> bool:
        return self.thread is not None

    @property
    def can_start_filling(self) -> bool:
        # A completed, unsuccessful RL attempt may proceed with a random point.
        # Initial idle state, a failed task, or an explicitly stopped task may not.
        if self.busy or not self.scenario.config.implemented:
            return False
        from app.core.enums import ObjectiveDirection
        target = 1 if self.config.direction == ObjectiveDirection.MAXIMIZE else 0
        if any(p.confirmed and p.score == target and p.source == "reinforcement_learning"
               for p in self.snapshot.seeds):
            return True
        return (self.snapshot.state not in (RunState.ERROR, RunState.STOPPED)
                and bool(self.snapshot.seed_results)
                and bool(self.snapshot.metadata)
                and self.snapshot.metadata.get("termination_reason") != "stopped")

    def select_scenario(self, scenario_id: int) -> bool:
        if self.busy or scenario_id not in self.scenarios:
            return False
        self.current_id = scenario_id
        self.snapshot_changed.emit(self.snapshot)
        return True

    def apply_grid(self, grid: dict) -> bool:
        if self.busy or self.current_id != 1:
            return False
        changed = self.scenario.configure_grid(grid)
        if changed:
            self.reset()
            self.log_message.emit("二维决策网格已生成，请重新执行强化学习初值生成")
        return changed

    def query_trial(self, a, b):
        """Single-trial boundary: a future platform adapter implements target()."""
        if self.busy or not self.scenario.config.implemented:
            raise ValueError("当前场景暂不可执行单次试验")
        started = time.perf_counter()
        value = self.scenario.target(a, b)
        grid = self.scenario.decision_grid
        from app.core.enums import ObjectiveDirection
        from app.services.result_summary import DEMO_SOURCE
        point = SearchPoint(
            len(self.snapshot.results) + 1, a, b, value,
            value if self.config.direction == ObjectiveDirection.MAXIMIZE else 1-value,
            value == 1, source=DEMO_SOURCE,
            elapsed_ms=int((time.perf_counter()-started)*1000),
            grid_row=grid.axis_a.index(a), grid_col=grid.axis_b.index(b),
            kind="single_trial", stage="single_trial",
        )
        self.snapshot.results.append(point)
        self.snapshot_changed.emit(self.snapshot)
        return point

    def start(self, mode="seed") -> bool:
        if self.busy or not self.scenario.config.implemented:
            return False
        self.scenario.validate_evaluation_domain()
        if mode not in ("seed", "full", "fill"):
            raise ValueError("无效执行模式")
        if mode == "fill" and not self.can_start_filling:
            self.log_message.emit("请先执行强化学习初值生成")
            return False
        previous = self.snapshot
        if mode == "fill":
            self.snapshot = ExperimentSnapshot(
                state=RunState.SEARCH_RUNNING,
                total_iterations=self.config.filling_max_iterations,
                seeds=list(previous.seeds), seed_results=list(previous.seed_results),
                results=list(previous.seed_results), metadata=dict(previous.metadata), phase="fill",
            )
        else:
            self.snapshot = ExperimentSnapshot(
                state=RunState.SEED_RUNNING, total_iterations=self.config.max_evaluations,
            )
        self.pause_event.clear()
        self.stop_event.clear()
        self.thread = QThread(self)
        self.worker = ExperimentWorker(
            self.scenario, self.config, self.pause_event, self.stop_event, mode,
            self.snapshot.seeds, self.snapshot.metadata, self.snapshot.seed_results,
        )
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.seed_progress.connect(self._on_seed)
        self.worker.animate = True
        self.worker.frame_ready.connect(self._on_frame)
        self.worker.phase_changed.connect(self._on_phase)
        self.worker.completed.connect(self._on_completed)
        self.worker.failed.connect(self._on_failed)
        self._save_requested.connect(self.worker.save)
        self.worker.saved.connect(self._on_saved)
        self.worker.saved.connect(self.worker.deleteLater)
        self.worker.failed.connect(self.worker.deleteLater)
        self.worker.saved.connect(self.thread.quit)
        self.worker.failed.connect(self.thread.quit)
        self.thread.finished.connect(self._thread_finished)
        self.log_message.emit("开始种子填充场景优化" if mode == "fill" else "开始强化学习初值生成")
        self.snapshot_changed.emit(self.snapshot)
        self.thread.start()
        return True

    def pause(self) -> None:
        if self.busy and self.snapshot.state in (RunState.SEED_RUNNING, RunState.SEARCH_RUNNING):
            self.pause_event.set()
            self.snapshot.state = RunState.PAUSED
            self.state_changed.emit(self.snapshot)

    def resume(self) -> None:
        if self.busy and self.snapshot.state == RunState.PAUSED:
            self.pause_event.clear()
            self.snapshot.state = RunState.SEARCH_RUNNING if self.snapshot.phase == "fill" else RunState.SEED_RUNNING
            self.state_changed.emit(self.snapshot)

    def stop(self) -> None:
        if self.busy:
            self.stop_event.set()
            self.pause_event.clear()
            self.log_message.emit("正在停止，已完成的评估将保留")

    def reset(self) -> None:
        if self.busy:
            return
        self.snapshot = ExperimentSnapshot(total_iterations=self.config.max_evaluations)
        self.snapshot_changed.emit(self.snapshot)

    def _on_phase(self, phase) -> None:
        self.snapshot.phase = phase
        self.snapshot.total_iterations = self.config.filling_max_iterations if phase == "fill" else self.config.max_evaluations
        self.snapshot.current_iteration = 0
        if not self.pause_event.is_set():
            self.snapshot.state = RunState.SEARCH_RUNNING if phase == "fill" else RunState.SEED_RUNNING
        self.log_message.emit("种子填充场景优化中" if phase == "fill" else "强化学习初值生成中")
        self.snapshot_changed.emit(self.snapshot)

    def _on_seed(self, iteration, point) -> None:
        if point.source == "random_grid":
            self.snapshot.seeds = [p for p in self.snapshot.seeds if p.source != "random_grid"]
        self.snapshot.seeds.append(point)
        self.snapshot_changed.emit(self.snapshot)

    def _on_frame(self, frame) -> None:
        for iteration, point in frame:
            self._on_query(iteration, point)
        self.snapshot_changed.emit(self.snapshot)

    def _on_query(self, iteration, point) -> None:
        self.snapshot.results.append(point)
        if point.stage == "seed_filling":
            if point.kind == "random_initial":
                self.log_message.emit(f"强化学习未找到可用初值，已从当前决策网格随机选择初始点（{point.a:g}, {point.b:g}）")
            self.snapshot.filling_results.append(point)
            self.snapshot.current_round = max(1, iteration)
            self.snapshot.current_iteration = self.snapshot.current_round
        else:
            self.snapshot.seed_results.append(point)
            self.snapshot.current_iteration = len({
                (p.grid_row, p.grid_col) for p in self.snapshot.seed_results
            })
        self.snapshot.score = point.score
        self.snapshot.best_score = max(self.snapshot.best_score, point.score)

    def _on_completed(self, seeds, results, metadata) -> None:
        self.snapshot.seeds, self.snapshot.results = seeds, results
        self.snapshot.seed_results = [p for p in results if p.stage == "seed_selection"]
        self.snapshot.filling_results = [p for p in results if p.stage == "seed_filling"]
        self.snapshot.metadata = metadata
        reason = metadata["termination_reason"]
        if reason == "stopped" or self.stop_event.is_set():
            self.snapshot.state = RunState.STOPPED
        elif metadata.get("optimization_executed"):
            self.snapshot.state = RunState.COMPLETED
        elif seeds:
            self.snapshot.state = RunState.SEED_READY
        else:
            self.snapshot.state = RunState.COMPLETED
        messages = {
            "boundary_found": "强化学习初值生成已完成", "max_iterations": "种子填充已达到迭代上限",
            "max_no_improvement": "连续多轮未发现新增目标节点，种子填充结束",
            "all_cells_evaluated": "已完成全部网格评估", "oracle_budget": "种子确认评估预算已耗尽",
            "decision_limit": "种子确认决策次数已到限", "no_legal_actions": "没有可用的后续动作",
            "stopped": "任务已停止",
        }
        self.log_message.emit(messages.get(reason, "试验已结束"))
        sid, config, scenario_config = self.current_id, self.config, self.scenario.config
        self._save_requested.emit(lambda: export_results(
            make_run_dir(sid), config, seeds, results, scenario_config, metadata))
        self.snapshot_changed.emit(self.snapshot)
        self.state_changed.emit(self.snapshot)

    def _on_saved(self, message):
        self.log_message.emit(message)

    def _on_failed(self, message) -> None:
        self.snapshot.state = RunState.ERROR
        logging.error("Experiment worker failed: %s", message)
        self.log_message.emit("任务执行失败，请检查数据配置和算法运行记录")
        self.state_changed.emit(self.snapshot)

    def _thread_finished(self) -> None:
        self.thread.deleteLater()
        self.thread = None
        self.worker = None
        self.state_changed.emit(self.snapshot)
