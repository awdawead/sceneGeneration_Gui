"""Restrict existing grid nodes without renumbering the trained model's inputs."""
from bisect import bisect_left
import math

from .rl_boundary.environment import BoundaryEnvironment
from app.services.scenario_labels import variable_label


VARIABLE_NAMES = (
    f"{variable_label(4, 'source_level', '声源级')}(dB)",
    f"{variable_label(4, 'source_speed', '声源速度')}(kn)",
    f"{variable_label(4, 'source_longitude', '声源经度')}(°)",
    f"{variable_label(4, 'source_latitude', '声源纬度')}(°)",
    f"{variable_label(4, 'waypoint_longitude', '航路点经度')}(°)",
)


def default_domain(space):
    settings = []
    for variable in space["variables"]:
        axis = variable["values"]
        step = axis[1]-axis[0] if len(axis) > 1 else 0
        if any(not math.isclose(b-a, step, rel_tol=1e-8, abs_tol=1e-10) for a, b in zip(axis, axis[1:])):
            step = 0  # Keep nonuniform samples, including the short terminal interval.
        settings.append(dict(minimum=axis[0], maximum=axis[-1], step=step))
    return settings


def select_axes(space, domain=None):
    if domain is None:
        return [list(range(len(v["values"]))) for v in space["variables"]]
    if len(domain) != space["dimension"]:
        raise ValueError("取值域维数不匹配")
    result = []
    for name, variable, setting in zip(VARIABLE_NAMES, space["variables"], domain):
        low, high, step = (setting[k] for k in ("minimum", "maximum", "step"))
        if not all(math.isfinite(v) for v in (low, high, step)) or step < 0 or high < low:
            raise ValueError(f"{name}：请检查范围和间隔")
        values = variable["values"]
        if step == 0:
            endpoints = [min(range(len(values)), key=lambda i: abs(values[i]-v)) for v in (low, high)]
            if any(abs(values[i]-v) > 1e-9 for i, v in zip(endpoints, (low, high))):
                raise ValueError(f"{name}：范围端点没有对应的试验结果")
            result.append(list(range(endpoints[0], endpoints[1]+1)))
            continue
        span = (high-low)/step
        if span > len(variable["values"]):
            raise ValueError(f"{name}：间隔过小，生成节点没有对应的试验结果")
        if not math.isclose(span, round(span), abs_tol=1e-6):
            raise ValueError(f"{name}：范围差值需要能被间隔整除，且节点须有评价结果")
        indices = []
        for n in range(round(span)+1):
            value = low+n*step
            index = min(range(len(values)), key=lambda i: abs(values[i]-value))
            if abs(values[index]-value) > 1e-9:
                raise ValueError(f"{name}：{value:.10f} 没有对应的试验结果，请选择原网格上的节点")
            indices.append(index)
        if len(set(indices)) != len(indices):
            raise ValueError(f"{name}：间隔过小，产生重复节点")
        result.append(indices)
    return result


class DecisionDomainEnvironment(BoundaryEnvironment):
    def __init__(self, data_path, config_path, *, domain=None, seed=None):
        super().__init__(data_path, config_path, seed=seed)
        self.selected_axes = select_axes(dict(variables=self.variables, dimension=self.dimension), domain)
        self._selected_sets = tuple(set(a) for a in self.selected_axes)
        self.valid_states = tuple(s for s in self.valid_states
                                  if all(i in selected for i, selected in zip(s, self._selected_sets)))
        if not self.valid_states:
            raise ValueError("当前取值域没有可评价节点")

    def is_valid_state(self, state):
        valid = super().is_valid_state(state)
        # Base construction calls this interface before restriction is installed.
        return valid and (not hasattr(self, "_selected_sets") or
                          all(i in selected for i, selected in zip(state, self._selected_sets)))

    def _candidate(self, state, action):
        axis, direction = self.decode_action(action)
        values = self.selected_axes[axis]
        position = bisect_left(values, state[axis]) + direction
        index = values[position] if 0 <= position < len(values) else -1
        return tuple(state[:axis]) + (index,) + tuple(state[axis+1:])
