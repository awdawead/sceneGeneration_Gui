#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CSV-only Seed Filling search."""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import numpy as np

from csv_black_box import load_csv_black_box


def _write_visualization(output, inputs, history, critical_count):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows, cols = inputs.oracle.shape
    total = rows * cols
    labels = np.asarray([event["label"] for event in history], dtype=np.int8)
    speeds = np.asarray([event["speed_mps"] for event in history], dtype=float)
    releases = np.asarray([event["release_time_s"] for event in history], dtype=float)
    probability = critical_count / total if total else 0.0
    figure, (scatter, bars) = plt.subplots(
        1, 2, figsize=(13, 5.5), layout="constrained"
    )
    for label, color, title in ((0, "#3776d6", "Label 0"),
                                (1, "#e43d30", "Label 1")):
        selected = labels == label
        if np.any(selected):
            scatter.scatter(
                speeds[selected], releases[selected], s=30, c=color,
                alpha=0.82, edgecolors="white", linewidths=0.3, label=title,
            )
    selected = labels == 1
    if np.any(selected):
        scatter.scatter(
            speeds[selected], releases[selected], s=85, facecolors="none",
            edgecolors="#7a1020", linewidths=1.5, label="Critical scenes",
        )
    scatter.set(title="CSV Seed Filling evaluated points",
                xlabel="Speed (m/s)", ylabel="Release time (s)")
    scatter.grid(alpha=0.25)
    scatter.legend(loc="best")
    names = ("All scenes", "Evaluated", "Critical")
    values = (total, len(history), critical_count)
    bars.bar(names, values, color=("#8c8c8c", "#3776d6", "#e43d30"))
    bars.set_title(f"Critical / all scenes = {probability:.4%}")
    bars.set_ylabel("Scene count")
    bars.grid(axis="y", alpha=0.25)
    bars.text(2, critical_count, f"{critical_count}/{total}",
              ha="center", va="bottom")
    figure.savefig(output / "search_summary.png", dpi=170)
    plt.close(figure)

    critical_figure, critical_axis = plt.subplots(figsize=(7, 5.5), layout="constrained")
    critical_selected = labels == 1
    if np.any(critical_selected):
        critical_axis.scatter(
            speeds[critical_selected], releases[critical_selected],
            s=70, c="#e43d30", edgecolors="#7a1020", linewidths=0.8,
        )
    else:
        critical_axis.text(
            0.5, 0.5, "No critical scenes found",
            transform=critical_axis.transAxes, ha="center", va="center",
        )
    critical_axis.set(
        title=f"Critical scenes (Label 1): {critical_count}",
        xlabel="Speed (m/s)", ylabel="Release time (s)",
    )
    critical_axis.grid(alpha=0.25)
    critical_figure.savefig(output / "critical_scenes.png", dpi=170)
    plt.close(critical_figure)


def _write_search_gif(output, inputs, history, total):
    """Write one animation frame for each search round."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    rounds = sorted({int(event["round"]) for event in history})
    figure, axis = plt.subplots(figsize=(8.5, 6), layout="constrained")
    speed_axis = np.asarray(inputs.oracle.speed_mps, dtype=float)
    release_axis = np.asarray(inputs.oracle.release_time_s, dtype=float)
    x_margin = max((speed_axis.max() - speed_axis.min()) * 0.03, 0.01)
    y_margin = max((release_axis.max() - release_axis.min()) * 0.03, 1.0)
    axis.set_xlim(speed_axis.min() - x_margin, speed_axis.max() + x_margin)
    axis.set_ylim(release_axis.min() - y_margin, release_axis.max() + y_margin)
    axis.set_xlabel("Speed (m/s)")
    axis.set_ylabel("Release time (s)")
    axis.grid(alpha=0.25)

    def draw(frame_index):
        axis.clear()
        axis.set_xlim(speed_axis.min() - x_margin, speed_axis.max() + x_margin)
        axis.set_ylim(release_axis.min() - y_margin, release_axis.max() + y_margin)
        axis.set_xlabel("Speed (m/s)")
        axis.set_ylabel("Release time (s)")
        axis.grid(alpha=0.25)
        round_number = rounds[frame_index]
        visible = [event for event in history
                   if int(event["round"]) <= round_number]
        for label, color, title in ((0, "#3776d6", "Label 0"),
                                    (1, "#e43d30", "Label 1")):
            points = [event for event in visible if int(event["label"]) == label]
            if points:
                axis.scatter([event["speed_mps"] for event in points],
                             [event["release_time_s"] for event in points],
                             s=38, c=color, alpha=0.86, edgecolors="white",
                             linewidths=0.35, label=title)
        critical_points = [event for event in visible
                           if int(event["label"]) == 1]
        if critical_points:
            axis.scatter([event["speed_mps"] for event in critical_points],
                         [event["release_time_s"] for event in critical_points],
                         s=105, facecolors="none", edgecolors="#7a1020",
                         linewidths=1.4, label="Critical scenes")
        critical_count = len(critical_points)
        probability = critical_count / total if total else 0.0
        axis.set_title(
            f"Seed Filling search — iteration {frame_index + 1} | "
            f"evaluated {len(visible)}/{total} | critical {critical_count} "
            f"({probability:.4%})"
        )
        if round_number == rounds[-1]:
            axis.text(0.99, 0.02, "final frame", transform=axis.transAxes,
                      ha="right", va="bottom", fontsize=9)
        axis.legend(loc="best")
        return axis.collections

    # Render frames directly through Pillow.  This avoids Matplotlib's strict
    # Path.resolve call, which can reject Chinese or sandboxed Windows paths.
    frames = []
    for frame_index in range(len(rounds)):
        draw(frame_index)
        figure.canvas.draw()
        width, height = figure.canvas.get_width_height()
        frame = Image.frombytes(
            "RGBA", (width, height), figure.canvas.buffer_rgba()
        ).convert("RGB")
        frames.append(frame)
    frames[0].save(
        output / "search_progress.gif", save_all=True,
        append_images=frames[1:], duration=500, loop=0, optimize=False,
    )
    plt.close(figure)
    return len(rounds)


def run_csv_seed_filling(inputs, output_dir=None, initial_seed=None):
    """Run binary Seed Filling using config max_iterations and max_no_improvement."""
    limits = inputs.effective_config["search_config"]
    max_iterations = limits["max_iterations"]
    max_no_improvement = limits["max_no_improvement"]
    rng = np.random.RandomState(inputs.random_seed)
    rows, cols = inputs.oracle.shape
    total = rows * cols
    evaluated, critical, history = set(), set(), []

    def key(row, col):
        return row * cols + col

    def position(value):
        return divmod(value, cols)

    def neighbors(value):
        row, col = position(value)
        for drow, dcol in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            new_row, new_col = row + drow, col + dcol
            if 0 <= new_row < rows and 0 <= new_col < cols:
                yield key(new_row, new_col)

    def random_unseen():
        candidates = [value for value in range(total) if value not in evaluated]
        return None if not candidates else candidates[int(rng.randint(len(candidates)))]

    seed = initial_seed
    if seed is None and inputs.agent_result and inputs.agent_result.success:
        point = next(point for point in inputs.agent_result.boundary if point.label == 1)
        seed = point.row, point.col
    if seed is None:
        seed = position(random_unseen())
    if (not isinstance(seed, (tuple, list)) or len(seed) != 2
            or any(type(value) is not int for value in seed)):
        raise TypeError("initial_seed must be a (row, col) integer pair")
    if not (0 <= seed[0] < rows and 0 <= seed[1] < cols):
        raise IndexError("initial_seed is outside the CSV grid")

    def evaluate(candidate, round_number, source):
        row, col = position(candidate)
        label = inputs.oracle.query(row, col)
        evaluated.add(candidate)
        if label == 1:
            critical.add(candidate)
        history.append({
            "query": len(history) + 1, "row": row, "col": col,
            "release_time_s": inputs.oracle.release_time_s[row],
            "speed_mps": inputs.oracle.speed_mps[col], "label": label,
            "round": round_number, "source": source,
        })

    evaluate(key(*seed), 0, "initial_seed")
    rounds = 1
    no_improvement = 0 if history[-1]["label"] == 1 else 1
    termination = None
    while rounds < max_iterations and len(evaluated) < total:
        candidates = []
        for center in sorted(critical):
            for candidate in neighbors(center):
                if candidate not in evaluated and candidate not in candidates:
                    candidates.append(candidate)
                if len(candidates) == 3:
                    break
            if len(candidates) == 3:
                break
        random_candidate = random_unseen()
        if random_candidate is not None and random_candidate not in candidates:
            candidates.append(random_candidate)
        if not candidates:
            termination = "all_cells_evaluated"
            break
        rounds += 1
        previous_critical_count = len(critical)
        for offset, candidate in enumerate(candidates[:4]):
            evaluate(candidate, rounds, "local_expansion" if offset < 3 else "global_random")
        no_improvement = no_improvement + 1 if len(critical) == previous_critical_count else 0
        if no_improvement >= max_no_improvement:
            termination = "max_no_improvement"
            break
    if termination is None:
        termination = "all_cells_evaluated" if len(evaluated) == total else "max_iterations"

    if output_dir is None:
        output = (
            Path(__file__).resolve().parent / "output" /
            f"csv_seed_filling_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}"
        )
    else:
        output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=False)
    with (output / "trajectory.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    critical_fields = (
        "query", "row", "col", "release_time_s", "speed_mps",
        "label", "round", "source",
    )
    with (output / "critical_scenes.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=critical_fields)
        writer.writeheader()
        writer.writerows(
            event for event in history if event["label"] == 1
        )
    result = {
        "map_source": "engineering_csv", "shape": [rows, cols],
        "total_scene_count": total, "evaluated_scene_count": len(history),
        "critical_scene_count": len(critical),
        "success_count": len(critical),
        "critical_scene_probability": len(critical) / total if total else 0.0,
        "query_count": len(history), "unique_query_count": inputs.oracle.unique_query_count,
        "termination_reason": termination, "iterations": rounds,
        "max_iterations": max_iterations, "max_no_improvement": max_no_improvement,
        "initial_seed": list(seed),
        "gif_frame_count": len({int(event["round"]) for event in history}),
    }
    (output / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    metadata = {
        "effective_config": inputs.effective_config, "random_seed": inputs.random_seed,
        "initial_seed": list(seed), "termination_reason": termination,
        "binary_metrics_only": True,
    }
    (output / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _write_visualization(output, inputs, history, len(critical))
    _write_search_gif(output, inputs, history, total)
    return result


def run_seed_filling(inputs, output_dir=None, initial_seed=None):
    """Compatibility alias for the CSV-only entry point."""
    return run_csv_seed_filling(inputs, output_dir, initial_seed)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv-black-box", action="store_true",
                        help="Retained for command-line compatibility.")
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--seed-row", type=int)
    parser.add_argument("--seed-col", type=int)
    args = parser.parse_args(argv)
    if (args.seed_row is None) != (args.seed_col is None):
        parser.error("--seed-row and --seed-col must be supplied together")
    inputs = load_csv_black_box(args.config)
    seed = None if args.seed_row is None else (args.seed_row, args.seed_col)
    result = run_csv_seed_filling(inputs, args.output_dir, seed)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    main()
