import argparse
import csv
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from .inputs import load_inputs
from .search import search
from ..paths import FILLING_CONFIG, OUTPUT_ROOT


def write_results(folder, env, result, history, metadata):
    indices = [f"i{i+1}" for i in range(env.dimension)]
    columns = [v["source_column"] for v in env.variables]
    fields = ["query", "round", "source", *indices, *columns, "label", "actual_query",
              "cache_hit", "seed_validation", "new_critical"]
    if len(set(fields)) != len(fields):
        raise ValueError("Physical column conflicts with trajectory fields")
    folder.mkdir(parents=True, exist_ok=False)
    for filename, critical_only in (("trajectory.csv", False), ("filling_critical_scenes.csv", True)):
        with (folder / filename).open("x", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for event in history:
                if critical_only and event["label"] != result["target_label"]:
                    continue
                row = event.copy()
                state = row.pop("state")
                row.update(zip(indices, state))
                row.update(env.get_physical_values(state))
                writer.writerow(row)
    for filename, obj in (("run_metadata.json", metadata), ("result.json", result)):
        (folder / filename).write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf8")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=FILLING_CONFIG)
    parser.add_argument("--seed-file", type=Path)
    args = parser.parse_args(argv)
    started = datetime.now().astimezone()
    start = time.perf_counter()
    env, seeds, cfg, paths, record = load_inputs(args.config, args.seed_file)
    sources = {k: dict(path=str(p.resolve()), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
               for k, p in paths.items()}
    stopped = record.get("termination_reason") == "stopped"
    result, history = search(env, seeds, cfg, origin="dqn",
                             checkpoint=(lambda: False) if stopped else None,
                             allow_random_initial=not stopped and record["success"] is False)
    folder = OUTPUT_ROOT / "seed_filling" / f"run_{started:%Y%m%d_%H%M%S}_{uuid4().hex[:8]}"
    metadata = dict(effective_config=cfg, inputs=sources, task_id=record["task_id"],
                    model_version=record["model_version"], dqn_summary=record.get("search_summary"),
                    started_at=started.isoformat(), elapsed_before_export_s=time.perf_counter()-start,
                    rng="numpy.random.RandomState", neighbor_order="last axis first, + then -")
    write_results(folder, env, result, history, metadata)
    print(folder)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
