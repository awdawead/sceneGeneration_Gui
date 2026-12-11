from app.scenarios.base import grid_axis
from app.scenarios.registry import build_registry


def test_only_scenario_one_uses_csv_black_box():
    registry = build_registry()
    assert list(registry) == [1, 2, 3, 4, 5]
    assert all(not registry[sid].config.implemented for sid in (2, 3, 4, 5))
    scenario = registry[1]
    assert scenario.target(0, 2) == scenario.dataset.query(0, 2)


def test_grid_axis_uses_configured_interval():
    assert grid_axis(0.0, 1.0, 0.25) == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert len(build_registry()[1].grid_points()) == 4216
