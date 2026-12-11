"""Load and validate the numeric grid stored in a MATLAB v7.3 file."""

from dataclasses import dataclass
from pathlib import Path
import hashlib

import numpy as np


DEFAULT_MAP = Path(__file__).resolve().parents[1] / "data" / "raw" / "batch_summary.mat"


@dataclass(frozen=True)
class UUVMap:
    success_matrix: np.ndarray
    speed_list: np.ndarray  # kn
    release_time_list: np.ndarray  # s
    completed_matrix: np.ndarray | None
    failure_count: int
    success_count: int
    sha256: str


def _axis(dataset) -> np.ndarray:
    values = np.asarray(dataset[()], dtype=np.float64)
    if values.ndim == 2 and 1 in values.shape:
        values = values.squeeze(axis=0 if values.shape[0] == 1 else 1)
    if (values.ndim != 1 or not values.size or not np.isfinite(values).all()
            or not (np.diff(values) > 0).all()):
        raise ValueError(f"{dataset.name} must be a finite, increasing vector")
    return values


def _binary_matrix(dataset, shape: tuple[int, int]) -> np.ndarray:
    raw = dataset[()]
    if raw.shape != shape[::-1]:
        raise ValueError(
            f"{dataset.name} HDF5 shape {raw.shape} does not match "
            f"MATLAB v7.3 reversed axis lengths {shape[::-1]}"
        )
    if not np.isin(raw, (0, 1)).all():
        raise ValueError(f"{dataset.name} contains non-binary labels")
    return np.ascontiguousarray(raw.T, dtype=np.uint8)


def _check_count(mat, name: str, expected: int) -> None:
    if name in mat:
        value = mat[name][()]
        if value.size != 1 or value.item() != expected:
            raise ValueError(f"{name} disagrees with expected count {expected}")


def load_uuv_map(path: str | Path = DEFAULT_MAP) -> UUVMap:
    """Read the file without modifying it and normalize to [release, speed]."""
    try:
        import h5py
    except ModuleNotFoundError as exc:
        if exc.name != "h5py":
            raise
        raise ModuleNotFoundError("MATLAB v7.3 loading requires h5py") from exc

    path = Path(path)
    with path.open("rb") as source:
        if not source.read(116).startswith(b"MATLAB 7.3 MAT-file"):
            raise ValueError("Expected a MATLAB v7.3 MAT-file")
        source.seek(0)
        digest = hashlib.sha256()
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
        source.seek(0)
        with h5py.File(source, "r") as mat:
            speed = _axis(mat["speed_list"])
            release = _axis(mat["release_time_list"])
            shape = (release.size, speed.size)
            labels = _binary_matrix(mat["success_matrix"], shape)
            completed = None
            if "completed_matrix" in mat:
                completed = _binary_matrix(mat["completed_matrix"], shape)
                if not completed.all():
                    raise ValueError("completed_matrix contains unfinished simulations")
            elif "completed_count" not in mat:
                raise ValueError("No completion matrix or count to verify simulation coverage")

            ones = int(np.count_nonzero(labels))
            zeros = labels.size - ones
            for name, expected in (
                ("n_release", shape[0]), ("n_speed", shape[1]),
                ("total_scenes", labels.size), ("completed_count", labels.size),
                ("unevaluated_count", 0), ("success_count", ones),
                ("failure_count", zeros),
            ):
                _check_count(mat, name, expected)

    for array in (labels, speed, release, completed):
        if array is not None:
            array.setflags(write=False)
    return UUVMap(labels, speed, release, completed, zeros, ones, digest.hexdigest())
