"""Regenerate scenario 1's two connected target regions; previous data is backed up."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.services.truth_generation import DEFAULT_GRID, TRUTH_PATH, generate_truth


def generate(overwrite=False, **grid):
    return generate_truth(grid or DEFAULT_GRID, overwrite=overwrite)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true")
    for name, value in DEFAULT_GRID.items():
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=value)
    args = vars(parser.parse_args())
    metadata = generate(**args)
    print(TRUTH_PATH)
    print(f"{metadata['shape']}: ones={metadata['ones']}, ratio={metadata['actual_ratio']:.6%}")
