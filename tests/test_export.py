from pathlib import Path

from app.services.export_service import export_results
from app.core.models import ExperimentConfig, SearchPoint, SeedPoint


def test_export_creates_expected_files(tmp_path: Path):
    export_results(tmp_path, ExperimentConfig(), [SeedPoint(1, 1, 0.8)], [SearchPoint(1, 1, 1, 0.8, 0.8, False)])
    assert (tmp_path / "config.json").exists()
    assert (tmp_path / "query_trajectory.csv").exists()
    assert (tmp_path / "seed_selection.gif").exists()
    assert not (tmp_path / "search_process.gif").exists()
