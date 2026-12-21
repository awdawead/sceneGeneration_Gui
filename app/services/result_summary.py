"""Shared display and export rules; original algorithm records stay intact."""

from dataclasses import dataclass

from app.core.enums import EvaluationMode

APPLICATION_NAME = "测试场景优化模块"
DEMO_SOURCE = "演示评价接口（固定测试数据），尚未连接数字推演仿真平台"


def effective_initials(seeds, mode=EvaluationMode.BINARY):
    return [p for p in seeds if p.confirmed and (mode != EvaluationMode.BINARY or p.score == 1)]


def discovered_scenes(results):
    first = {}
    for point in results:
        if point.is_critical:
            first.setdefault((point.a, point.b), point)
    return list(first.values())


def discovery_round(seed, history):
    stage = "seed_filling" if seed.source == "random_grid" else "seed_selection"
    return next((p.decision for p in history
                 if p.iteration == seed.iteration and (p.a, p.b) == (seed.a, seed.b)
                 and p.stage == stage), None)


@dataclass(frozen=True)
class ResultSummary:
    trial_count: int
    initial_count: int
    critical_count: int
    total: int

    @property
    def ratio_text(self):
        return f"{self.trial_count / self.total:.1%}" if self.total > 0 else "--"


def summarize(snapshot, total, mode=EvaluationMode.BINARY):
    # Each non-cached request really calls the evaluation interface. Cross-stage
    # re-evaluation is a new trial; never cap the resulting ratio at 100%.
    return ResultSummary(sum(not p.cache_hit for p in snapshot.results),
                         len(effective_initials(snapshot.seeds, mode)),
                         len(discovered_scenes(snapshot.results)), total)


def trial_description(value):
    meaning = "关键场景" if value == 1 else "非关键场景" if value == 0 else "未定义的评价结果"
    return f"{meaning}；0：试验失败；1：试验成功"
