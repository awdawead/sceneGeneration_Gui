from pathlib import Path

from app.services.csv_dataset import load_csv_dataset


def test_csv_dataset_lookup():
    dataset = load_csv_dataset(Path("data/scene_datasets/scenario_01.csv"))
    assert dataset.shape == (136, 31)
    assert len(dataset.values) == 4216
    assert (dataset.axis_a[0], dataset.axis_a[-1]) == (0, 2700)
    assert (dataset.axis_b[0], dataset.axis_b[-1]) == (2, 5)
    assert dataset.query(dataset.axis_a[0], dataset.axis_b[0]) in (0, 1)
