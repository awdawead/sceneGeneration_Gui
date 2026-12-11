"""Decision coordinates, independent of the fixed evaluation dataset."""

import math
from dataclasses import dataclass, field
from decimal import Decimal

DEFAULT_GRID = dict(a_min=0.0, a_max=2700.0, a_step=20.0,
                    b_min=2.0, b_max=5.0, b_step=0.1)
MAX_GRID_POINTS = 100000


def axis_values(minimum: float, maximum: float, step: float) -> tuple[float, ...]:
    if not all(math.isfinite(v) for v in (minimum, maximum, step)):
        raise ValueError("范围和间隔必须为有限数值")
    if maximum <= minimum or step <= 0:
        raise ValueError("最大值必须大于最小值，间隔必须大于0")
    low, high, delta = (Decimal(str(v)) for v in (minimum, maximum, step))
    count = (high - low) / delta
    if count != count.to_integral_value():
        raise ValueError("最大值必须落在网格上，请使范围差值能够被间隔整除")
    if count >= MAX_GRID_POINTS:
        raise ValueError("网格过大，请增大间隔")
    return tuple(float(low + i * delta) for i in range(int(count) + 1))


@dataclass(frozen=True)
class DecisionGrid:
    axis_a: tuple[float, ...]
    axis_b: tuple[float, ...]
    points: tuple[tuple[float, float], ...] = field(init=False, repr=False)
    _point_set: frozenset = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if len(self.axis_a) * len(self.axis_b) > MAX_GRID_POINTS:
            raise ValueError(f"网格最多支持{MAX_GRID_POINTS}个节点，请增大间隔")
        points = tuple((a, b) for a in self.axis_a for b in self.axis_b)
        object.__setattr__(self, "points", points)
        object.__setattr__(self, "_point_set", frozenset((round(a, 10), round(b, 10)) for a, b in points))

    @classmethod
    def from_parameters(cls, parameters=None):
        grid = DEFAULT_GRID if parameters is None else parameters
        return cls(axis_values(grid["a_min"], grid["a_max"], grid["a_step"]),
                   axis_values(grid["b_min"], grid["b_max"], grid["b_step"]))

    @property
    def shape(self):
        return len(self.axis_a), len(self.axis_b)

    @property
    def parameters(self):
        return dict(a_min=self.axis_a[0], a_max=self.axis_a[-1],
                    a_step=round(self.axis_a[1] - self.axis_a[0], 10),
                    b_min=self.axis_b[0], b_max=self.axis_b[-1],
                    b_step=round(self.axis_b[1] - self.axis_b[0], 10))

    def contains(self, a, b):
        return (round(float(a), 10), round(float(b), 10)) in self._point_set

    def require_evaluation_points(self, available):
        missing = [point for point in self.points
                   if (round(point[0], 10), round(point[1], 10)) not in available]
        if missing:
            a, b = missing[0]
            raise ValueError(f"当前决策网格有{len(missing)}个节点没有对应的试验结果，例如(a={a:g}, b={b:g})。请调整网格参数；不会插值或补造结果。")
