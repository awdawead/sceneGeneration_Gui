"""Persist independent seed-selection and filling records."""

import csv
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from app.core.models import ExperimentConfig, ScenarioConfig, SearchPoint, SeedPoint
from .animation_service import export_demo_animation
from .result_summary import effective_initials, discovered_scenes, discovery_round, summarize, APPLICATION_NAME
from app.core.models import ExperimentSnapshot

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _export_key_scene_validation_image(path: Path, points, bounds, markers,
                                       *, geographic=False, target_regions=()) -> None:
    """Save only key scenes with the requested validation points highlighted."""
    from PIL import Image, ImageDraw, ImageFont

    a_min, a_max, b_min, b_max = map(float, bounds)
    x_span = max(1e-12, a_max - a_min)
    y_span = max(1e-12, b_max - b_min)
    plot_width = 1100
    import math
    physical_x_span = x_span * math.cos(math.radians((b_min + b_max) / 2)) if geographic else x_span
    plot_height = max(360, round(plot_width * y_span / max(physical_x_span, 1e-12)))
    width, height = plot_width + (195 if geographic else 120), plot_height + 125
    image = Image.new("RGB", (width, height), "#061a2b")
    draw = ImageDraw.Draw(image)
    font_candidates = (
        Path(r"C:\Windows\Fonts\simsun.ttc"),
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
        Path(r"C:\Windows\Fonts\simsun.ttc"),
    )
    font_path = next((font for font in font_candidates if font.exists()), None)
    font = ImageFont.truetype(str(font_path), 18) if font_path else ImageFont.load_default()
    small_font = ImageFont.truetype(str(font_path), 15) if font_path else ImageFont.load_default()
    left, top = (145 if geographic else 75), 38
    right, bottom = left + plot_width, top + plot_height

    def mapped(a, b):
        return (
            left + int((float(a) - a_min) / x_span * plot_width),
            bottom - int((float(b) - b_min) / y_span * plot_height),
        )

    # Grid lines and five labeled major ticks follow the GUI plot.
    draw.rectangle((left, top, right, bottom), fill="#08283b", outline="#7c9bb0", width=1)
    grid_divisions = 80 if geographic else 40
    for step in range(grid_divisions + 1):
        fraction = step / grid_divisions
        x = left + plot_width * fraction
        y = top + plot_height * fraction
        if step % (grid_divisions // 4) == 0:
            draw.line((x, top, x, bottom), fill="#24536a", width=1)
            draw.line((left, y, right, y), fill="#24536a", width=1)
        else:
            for offset in range(0, plot_height, 5):
                draw.point((x, top + offset), fill="#35566b")
            for offset in range(0, plot_width, 5):
                draw.point((left + offset, y), fill="#35566b")
    for step in range(5):
        fraction = step / 4
        x = left + plot_width * fraction
        y = bottom - plot_height * fraction
        draw.line((x, bottom - 6, x, bottom), fill="#9bd7ee", width=1)
        draw.line((left, y, left + 6, y), fill="#9bd7ee", width=1)
        x_label = f"{a_min + x_span * fraction:.6f}" if geographic else f"{a_min + x_span * fraction:g}"
        y_label = f"{b_min + y_span * fraction:.6f}" if geographic else f"{b_min + y_span * fraction:.2f}"
        draw.text((x, bottom + 10), x_label,
                  fill="#9bd7ee", font=small_font, anchor="mt")
        draw.text((left - 10, y), y_label,
                  fill="#9bd7ee", font=small_font, anchor="rm")

    def star(x, y, radius=5, color="#347fe9"):
        vertices = []
        for index in range(10):
            angle = -math.pi / 2 + index * math.pi / 5
            r = radius if index % 2 == 0 else radius * 0.42
            vertices.append((x + r * math.cos(angle), y + r * math.sin(angle)))
        draw.polygon(vertices, fill=color)

    points = list(points)
    for point in points:
        x, y = mapped(point.a, point.b)
        if geographic:
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill="#347fe9")
        else:
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill="#c65380")

    # Physical target circles use the same local geographic projection as input.
    for region in target_regions:
        x, y = mapped(region["longitude"], region["latitude"])
        latitude = math.radians(region["latitude"])
        radius = region["radius_m"]
        rx = radius / (6371000 * math.cos(latitude)) * 180 / math.pi / x_span * plot_width
        ry = radius / 6371000 * 180 / math.pi / y_span * plot_height
        for angle in range(0, 360, 8):
            vertices = [(x + rx * math.cos(math.radians(a)),
                         y - ry * math.sin(math.radians(a)))
                        for a in range(angle, angle + 5)]
            draw.line(vertices, fill="#8bd8cb", width=2)
        draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill="#061a2b", outline="#8bd8cb", width=2)
        draw.line((x - 10, y, x + 10, y), fill="#8bd8cb", width=2)
        draw.line((x, y - 10, x, y + 10), fill="#8bd8cb", width=2)
        draw.text((x + 14, y - 12), region["label"], fill="#b8f0e5", font=small_font)

    # Numbered diamonds are cleaner than a large circle-and-cross over the mesh.
    for number, (a, b, label) in enumerate(markers, 1):
        if not (a_min <= a <= a_max and b_min <= b <= b_max):
            continue
        x, y = mapped(a, b)
        diamond = ((x, y - 11), (x + 11, y), (x, y + 11), (x - 11, y))
        if geographic:
            star(x, y, 14, "#ffd166")
        else:
            draw.polygon(diamond, fill="#f5ca73", outline="#704b16", width=2)
            draw.text((x, y), str(number), fill="#252525", font=small_font, anchor="mm")

    draw.text((left, 8), "纬度 (°)" if geographic else "速度 (kn)", fill="#90e6fa", font=font)
    draw.text((right, bottom + 40), "经度 (°)" if geographic else "释放时间 (s)", fill="#90e6fa", font=font, anchor="rt")

    # Choose an empty inset inside the axes, accounting for marker footprints.
    occupied = [mapped(p.a, p.b) for p in points]
    occupied += [mapped(a, b) for a, b, _ in markers]
    occupied += [mapped(r["longitude"], r["latitude"]) for r in target_regions]
    legend_width, legend_height = (510, 140 if target_regions else 96) if geographic else (300, 96)
    candidates = [(right - legend_width - 12, top + 12),
                  (right - legend_width - 12, bottom - legend_height - 12)]
    candidates += [(left + 12 + (plot_width - legend_width - 24) * i / 12,
                    top + 12 + (plot_height - legend_height - 24) * j / 8)
                   for j in range(9) for i in range(13)]
    def covered(candidate):
        x, y = candidate
        return sum(x - 12 <= px <= x + legend_width + 12
                   and y - 12 <= py <= y + legend_height + 12 for px, py in occupied)
    legend_left, legend_top = min(candidates, key=covered)
    draw.rectangle((legend_left, legend_top, legend_left + legend_width, legend_top + legend_height),
                   fill="#061a2b", outline="#7c9bb0", width=1)
    if geographic:
        draw.ellipse((legend_left + 14, legend_top + 16, legend_left + 22, legend_top + 24),
                     fill="#347fe9")
    else:
        draw.ellipse((legend_left + 14, legend_top + 16, legend_left + 22, legend_top + 24),
                     fill="#c65380")
    draw.text((legend_left + 32, legend_top + 10),
              f"已找到的关键场景（结果0）：{len(points)} 个" if geographic else "关键场景",
              fill="#e6f4ff", font=small_font)
    for number, (_, _, label) in enumerate(markers, 1):
        y = legend_top + 42 + (number - 1) * 22
        x = legend_left + 18
        if geographic:
            star(x, y, 9, "#ffd166")
        else:
            draw.polygon(((x, y - 7), (x + 7, y), (x, y + 7), (x - 7, y)),
                         fill="#f5ca73", outline="#704b16")
        draw.text((legend_left + 32, y - 9), label if geographic else f"{number}  {label}",
                  fill="#e6f4ff", font=small_font)
    if target_regions:
        y = legend_top + 74
        draw.ellipse((legend_left + 12, y - 5, legend_left + 24, y + 7),
                     outline="#8bd8cb", width=2)
        draw.text((legend_left + 32, y - 9), "静态目标1、2：圆心位置", fill="#e6f4ff", font=small_font)
        draw.line((legend_left + 10, y + 24, legend_left + 26, y + 24), fill="#8bd8cb", width=2)
        draw.text((legend_left + 32, y + 14), "圆形边界：配置的目标区域（半径100 m）",
                  fill="#e6f4ff", font=small_font)
    image.save(path, dpi=(300, 300))


def make_run_dir(scenario_id: int, root: Path | None = None) -> Path:
    base = root if root is not None else PROJECT_ROOT / "outputs"
    path = base / f"scenario_{scenario_id:02d}" / f"run_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def export_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    names = fieldnames or (list(rows[0]) if rows else [])
    if not names:
        return
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)


def export_results(
    run_dir: Path, config: ExperimentConfig, seeds: list[SeedPoint],
    results: list[SearchPoint], scenario_config: ScenarioConfig | None = None,
    metadata: dict | None = None,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "application_name": APPLICATION_NAME,
        "stage": "seed_and_filling" if (metadata or {}).get("optimization_executed") else "rl_seed_selection",
        "random_seed": config.random_seed,
        "objective_direction": config.direction.value,
        "oracle_budget": config.max_evaluations, "max_decisions": config.search_iterations,
        "filling_max_iterations": config.filling_max_iterations,
        "filling_max_no_improvement": config.filling_max_no_improvement,
        "scenario": asdict(scenario_config) if scenario_config else None,
    }
    (run_dir / "config.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    import math
    shape = (metadata or {}).get("grid_shape", [])
    summary = summarize(ExperimentSnapshot(results=results, seeds=seeds),
                        math.prod(shape) if shape else 0, config.evaluation_mode)
    # Use the configured mesh shape when available, never the original table's size.
    if scenario_config:
        from app.core.decision_grid import DecisionGrid
        summary = summarize(ExperimentSnapshot(results=results, seeds=seeds),
                            len(DecisionGrid.from_parameters({key: getattr(scenario_config, key)
                                for key in ("a_min", "a_max", "a_step", "b_min", "b_max", "b_step")}).points),
                            config.evaluation_mode)
    exported_metadata = dict(metadata or {}, display_statistics=asdict(summary))
    (run_dir / "run_metadata.json").write_text(json.dumps(exported_metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    seed_rows = [
        {"a": p.a, "b": p.b, "binary_result": int(p.score), "grid_row": p.grid_row,
         "grid_col": p.grid_col, "query": p.iteration, "confirmed": p.confirmed, "source": p.source}
        for p in seeds
    ]
    export_csv(run_dir / "seed_points.csv", seed_rows,
               ["a", "b", "binary_result", "grid_row", "grid_col", "query", "confirmed", "source"])
    def query_row(p):
        return {
            "query": p.iteration, "a": p.a, "b": p.b, "binary_result": int(p.target_value),
            "grid_row": p.grid_row, "grid_col": p.grid_col, "decision": p.decision,
            "action": p.action, "kind": p.kind, "cache_hit": p.cache_hit,
            "confirmed_seed": p.confirmed_seed, "elapsed_ms": p.elapsed_ms,
            "stage": p.stage, "is_critical": p.is_critical,
        }
    seed_results = [p for p in results if p.stage == "seed_selection"]
    filling_results = [p for p in results if p.stage == "seed_filling"]
    names = list(query_row(SearchPoint(0, 0, 0, 0, 0, False)))
    export_csv(run_dir / "optimization_process.csv", [query_row(p) for p in results], names)
    export_csv(run_dir / "initial_values.csv", [
        {"a": p.a, "b": p.b, "binary_result": p.score,
         "discovery_round": discovery_round(p, results), "confirmed": p.confirmed, "source": p.source}
        for p in effective_initials(seeds, config.evaluation_mode)],
        ["a", "b", "binary_result", "discovery_round", "confirmed", "source"])
    export_csv(run_dir / "critical_scenarios.csv", [query_row(p) for p in discovered_scenes(results)], names)
    query_rows = [
        {"query": p.iteration, "a": p.a, "b": p.b, "binary_result": int(p.target_value),
         "grid_row": p.grid_row, "grid_col": p.grid_col, "decision": p.decision,
         "action": p.action, "kind": p.kind, "cache_hit": p.cache_hit,
         "confirmed_seed": p.confirmed_seed, "elapsed_ms": p.elapsed_ms}
        for p in seed_results
    ]
    export_csv(run_dir / "query_trajectory.csv", query_rows,
               ["query", "a", "b", "binary_result", "grid_row", "grid_col", "decision",
                "action", "kind", "cache_hit", "confirmed_seed", "elapsed_ms"])
    bounds = (scenario_config.a_min, scenario_config.a_max, scenario_config.b_min, scenario_config.b_max) if scenario_config else (0, 2700, 2, 5)
    target = 1 if config.direction.value == "最大化" else 0
    filling_seeds = filling_results[:1] or next(([p] for p in seeds if p.confirmed and p.score == target), [])
    export_demo_animation(run_dir / "seed_selection.gif", seed_results,
                          "Initial value generation - chronological query path", bounds=bounds,
                          show_path=True)
    if (metadata or {}).get("optimization_executed"):
        names = list(query_row(SearchPoint(0, 0, 0, 0, 0, False)))
        export_csv(run_dir / "search_results.csv", [query_row(p) for p in filling_results], names)
        critical = discovered_scenes(results)
        export_demo_animation(run_dir / "search_process.gif", filling_results,
                              "Seed filling scenario optimization", bounds=bounds, seeds=filling_seeds, by_round=True)
        if critical:
            export_demo_animation(run_dir / "critical_scenarios.gif", critical,
                                  "Discovered critical scenes", bounds=bounds)
        _export_key_scene_validation_image(
            run_dir / "critical_scenes_only_validation.png",
            critical,
            bounds,
            [(600, 3, "验证点：3 kn，600 s"),
             (600, 4, "验证点：4 kn，600 s")],
        )
