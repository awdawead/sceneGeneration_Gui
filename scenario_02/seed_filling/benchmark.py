"""Paired runs: same boundary and randomized unseen order per seed."""

import argparse
from statistics import mean
from ..domain import Domain, ROOT, FILL, read, save
from ..runner import metrics
from ..rl_boundary.environment import Environment
from ..rl_boundary.search_boundary import network, load_weights, search
from .search import fill


def compare():
    d = Domain()
    model = load_weights(ROOT / d.cfg["model_path"], network())
    seeds = [42, 101, 202, 303, 404, 505, 606, 707, 808, 909]
    boundaries = {s: search(Environment(d, s), model) for s in seeds}
    results = []
    for g in (1, 2, 4, 6):
        for patience in (20, 50, 100):
            runs = []
            for seed, b in boundaries.items():
                cfg = dict(
                    read(FILL),
                    target_label=0,
                    global_samples_per_iteration=g,
                    max_no_improvement=patience,
                    random_seed=seed,
                )
                f = fill(d, b, cfg)
                runs.append(dict(seed=seed, **metrics(d, b, f)))
            summary = dict(
                global_samples=g,
                patience=patience,
                calls=mean(r["actual_queries"] for r in runs),
                coverage=mean(r["coverage"] for r in runs),
                worst=min(r["coverage"] for r in runs),
            )
            print(
                g,
                patience,
                round(summary["calls"], 1),
                round(summary["coverage"], 4),
                round(summary["worst"], 4),
            )
            results.append(dict(**summary, runs=runs))
    return dict(data_sha256=d.sha, config=read(FILL), results=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    save(p.parse_args().out, compare())
