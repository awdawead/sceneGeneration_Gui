"""Generate and match the Scene 2 real-simulation decision grid."""

from __future__ import annotations

import math
import re
from pathlib import Path

EARTH_RADIUS_M = 6_378_137.0
COORDINATE_SUFFIX = re.compile(
    r"_(?P<longitude>[+-]?(?:\d+(?:\.\d*)?|\.\d+))_"
    r"(?P<latitude>[+-]?(?:\d+(?:\.\d*)?|\.\d+))$"
)


def _number(value, name):
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须为数字") from exc
    if not math.isfinite(result):
        raise ValueError(f"{name} 必须为有限数字")
    return result


def validate_config(config):
    decision = config.get("decision_space")
    if not isinstance(decision, dict):
        raise ValueError("缺少 decision_space 配置")
    values = {
        key: _number(decision.get(key), f"decision_space.{key}")
        for key in ("center_lon", "center_lat", "task_size_m", "object_radius_m", "grid_spacing_m")
    }
    if values["task_size_m"] <= 0 or values["grid_spacing_m"] <= 0:
        raise ValueError("task_size_m 和 grid_spacing_m 必须大于 0")
    limit = values["task_size_m"] / 2 - values["object_radius_m"]
    if limit < 0:
        raise ValueError("object_radius_m 不能大于任务区域半边长")
    count = limit * 2 / values["grid_spacing_m"]
    if not math.isclose(count, round(count), rel_tol=0, abs_tol=1e-9):
        raise ValueError("任务尺寸、对象半径和网格间隔无法生成整数网格")

    infeasible = config.get("infeasible_regions", {})
    try:
        outer_layers = int(infeasible.get("outer_boundary_layers", 0))
    except (TypeError, ValueError) as exc:
        raise ValueError("outer_boundary_layers 必须为非负整数") from exc
    if outer_layers < 0:
        raise ValueError("outer_boundary_layers 必须为非负整数")
    regions = infeasible.get("circles", [])
    if not isinstance(regions, list) or not regions:
        raise ValueError("至少需要配置一个不可行圆")
    circles = []
    for index, circle in enumerate(regions, 1):
        if not isinstance(circle, dict):
            raise ValueError(f"circle_{index} 配置必须为对象")
        circle_config = {
            "name": str(circle.get("name", f"circle_{index}")),
            "center_lon": _number(circle.get("center_lon"), f"circle_{index}.center_lon"),
            "center_lat": _number(circle.get("center_lat"), f"circle_{index}.center_lat"),
            "radius_m": _number(circle.get("radius_m"), f"circle_{index}.radius_m"),
        }
        local = circle.get("center_local_m")
        if not isinstance(local, dict):
            raise ValueError(f"{circle_config['name']} 缺少 center_local_m 局部米制圆心")
        circle_config["center_local_m"] = {
            "east": _number(local.get("east"), f"{circle_config['name']}.center_local_m.east"),
            "north": _number(local.get("north"), f"{circle_config['name']}.center_local_m.north"),
        }
        circles.append(circle_config)
        if circles[-1]["radius_m"] < 0:
            raise ValueError(f"circle_{index}.radius_m 不能为负数")
    matching = config.get("matching", {})
    max_distance = _number(matching.get("max_distance_m"), "matching.max_distance_m")
    if max_distance < 0:
        raise ValueError("matching.max_distance_m 不能为负数")
    return values, circles, max_distance, outer_layers


def local_to_lon_lat(east_m, north_m, center_lon, center_lat):
    """Convert local east/north metres to longitude/latitude for this small area."""
    latitude = center_lat + north_m / EARTH_RADIUS_M * 180 / math.pi
    longitude = center_lon + east_m / (
        EARTH_RADIUS_M * math.cos(math.radians(center_lat))
    ) * 180 / math.pi
    return longitude, latitude


def ground_distance_m(lon_a, lat_a, lon_b, lat_b):
    """Use a local equirectangular distance, adequate for this 600 m region."""
    mean_lat = math.radians((lat_a + lat_b) / 2)
    east = math.radians(lon_a - lon_b) * EARTH_RADIUS_M * math.cos(mean_lat)
    north = math.radians(lat_a - lat_b) * EARTH_RADIUS_M
    return math.hypot(east, north)


def build_grid(config):
    decision, circles, _, outer_layers = validate_config(config)
    limit = decision["task_size_m"] / 2 - decision["object_radius_m"]
    step = decision["grid_spacing_m"]
    count = int(round(limit * 2 / step)) + 1
    local_axis = [round(-limit + index * step, 12) for index in range(count)]
    nodes = []
    x_values, y_values = [], []
    for row, north in enumerate(local_axis):
        for column, east in enumerate(local_axis):
            lon, lat = local_to_lon_lat(
                east, north, decision["center_lon"], decision["center_lat"]
            )
            outer = (
                row < outer_layers
                or row >= count - outer_layers
                or column < outer_layers
                or column >= count - outer_layers
            )
            circle_hits = [
                (east - c["center_local_m"]["east"]) ** 2
                + (north - c["center_local_m"]["north"]) ** 2
                <= c["radius_m"] ** 2
                for c in circles
            ]
            infeasible = outer or any(circle_hits)
            nodes.append({
                "scenario_id": row * count + column,
                "x": lon,
                "y": lat,
                "east_m": east,
                "north_m": north,
                "feasible": not infeasible,
                "binary_result": None,
            })
            x_values.append(lon)
            y_values.append(lat)
    return nodes, sorted(set(x_values)), sorted(set(y_values)), local_axis


def parse_filename(path):
    """Parse the final ``_longitude_latitude`` pair from a CSV stem."""
    match = COORDINATE_SUFFIX.search(Path(path).stem)
    if not match:
        raise ValueError(f"文件名末尾未找到经度_纬度：{Path(path).name}")
    longitude = _number(match.group("longitude"), "文件名经度")
    latitude = _number(match.group("latitude"), "文件名纬度")
    if not -180 <= longitude <= 180 or not -90 <= latitude <= 90:
        raise ValueError(f"文件名坐标超出经纬度范围：{Path(path).name}")
    return longitude, latitude


def nearest_node(nodes, longitude, latitude, max_distance_m):
    candidates = [
        node for node in nodes
        if ground_distance_m(longitude, latitude, node["x"], node["y"]) <= max_distance_m
    ]
    if not candidates:
        return None
    distances = [ground_distance_m(longitude, latitude, n["x"], n["y"]) for n in candidates]
    best = min(distances)
    if sum(math.isclose(distance, best, rel_tol=0, abs_tol=1e-8) for distance in distances) > 1:
        raise ValueError("仿真文件点无法唯一匹配理论网格节点")
    return candidates[distances.index(best)]


def validate_real_config(config):
    """Validate the V2 filename-axis conversion configuration."""
    grid = config.get("grid")
    if not isinstance(grid, dict):
        raise ValueError("缺少 grid 配置")
    expected_nx = int(grid.get("expected_nx", 0))
    expected_ny = int(grid.get("expected_ny", 0))
    if expected_nx <= 0 or expected_ny <= 0:
        raise ValueError("expected_nx 和 expected_ny 必须为正整数")
    for key in ("longitude_min", "longitude_max", "latitude_min", "latitude_max"):
        _number(grid.get(key), f"grid.{key}")
    criteria = config.get("success_criteria")
    if not isinstance(criteria, dict):
        raise ValueError("缺少 success_criteria 配置")
    for key in ("time_column", "target_name_column"):
        if not isinstance(criteria.get(key), str) or not criteria[key]:
            raise ValueError(f"success_criteria.{key} 必须为非空文本")
    _number(criteria.get("time_limit_seconds"), "success_criteria.time_limit_seconds")
    targets = criteria.get("required_targets")
    if not isinstance(targets, list) or not targets or not all(isinstance(v, str) and v for v in targets):
        raise ValueError("success_criteria.required_targets 必须为非空文本列表")
    feasibility = config.get("feasibility", {})
    if not isinstance(feasibility, dict):
        raise ValueError("feasibility 配置必须为对象")
    regions = config.get("internal_infeasible_regions", {}).get("circles", [])
    if not isinstance(regions, list) or not regions:
        raise ValueError("至少需要配置一个内部不可行圆")
    circles = []
    for index, circle in enumerate(regions, 1):
        local_x = _number(circle.get("local_x_m"), f"circle_{index}.local_x_m")
        local_y = _number(circle.get("local_y_m"), f"circle_{index}.local_y_m")
        radius = _number(circle.get("radius_m"), f"circle_{index}.radius_m")
        if radius < 0:
            raise ValueError(f"circle_{index}.radius_m 不能为负数")
        circles.append({
            "name": str(circle.get("name", f"circle_{index}")),
            "local_x_m": local_x,
            "local_y_m": local_y,
            "radius_m": radius,
        })
    return expected_nx, expected_ny, criteria, feasibility, circles


def lon_lat_to_local(longitude, latitude, center_lon, center_lat):
    """Convert a real platform lon/lat axis to local east/north metres."""
    east = math.radians(longitude - center_lon) * EARTH_RADIUS_M * math.cos(math.radians(center_lat))
    north = math.radians(latitude - center_lat) * EARTH_RADIUS_M
    return east, north


def build_real_grid(longitudes, latitudes, config):
    """Build a rectangular real-platform grid from its actual coordinate axes."""
    expected_nx, expected_ny, _, feasibility, circles = validate_real_config(config)
    if len(longitudes) != expected_nx or len(latitudes) != expected_ny:
        raise ValueError(
            f"真实坐标轴数量不符：经度 {len(longitudes)}/{expected_nx}，纬度 {len(latitudes)}/{expected_ny}"
        )
    decision = config.get("decision_space", {})
    center_lon = _number(decision.get("center_lon"), "decision_space.center_lon")
    center_lat = _number(decision.get("center_lat"), "decision_space.center_lat")
    local_x = [lon_lat_to_local(value, center_lat, center_lon, center_lat)[0] for value in longitudes]
    local_y = [lon_lat_to_local(center_lon, value, center_lon, center_lat)[1] for value in latitudes]
    apply_circles = bool(feasibility.get("apply_internal_circles", True))
    outer_applied = bool(feasibility.get("outer_boundary_already_applied", False))
    outer_layers = 0 if outer_applied else int(feasibility.get("outer_boundary_layers", 1))
    nodes = []
    for iy, (latitude, north) in enumerate(zip(latitudes, local_y)):
        for ix, (longitude, east) in enumerate(zip(longitudes, local_x)):
            circle_hits = [
                (east - circle["local_x_m"]) ** 2 + (north - circle["local_y_m"]) ** 2
                <= circle["radius_m"] ** 2
                for circle in circles
            ]
            outer = (
                ix < outer_layers or ix >= expected_nx - outer_layers
                or iy < outer_layers or iy >= expected_ny - outer_layers
            )
            infeasible = (outer or any(circle_hits)) if apply_circles else outer
            nodes.append({
                "scenario_id": iy * expected_nx + ix,
                "ix": ix,
                "iy": iy,
                "x": longitude,
                "y": latitude,
                "east_m": east,
                "north_m": north,
                "feasible": not infeasible,
                "binary_result": None,
            })
    return nodes, local_x, local_y

