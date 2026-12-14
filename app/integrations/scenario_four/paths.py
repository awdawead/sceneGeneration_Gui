"""Project-relative resources; never import code from the delivery folder."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
ASSET_ROOT = PROJECT_ROOT / "data" / "scenario_four"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "scenario_four"
