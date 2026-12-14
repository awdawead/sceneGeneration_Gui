"""Resolve resources relative to the directory copied for scenario 04."""

import json
from pathlib import Path

SCENARIO_ROOT = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def resolve_path(value, base=SCENARIO_ROOT):
    return (base / Path(value).expanduser()).resolve()


_paths = read_json(SCENARIO_ROOT / "paths.json")
ASSET_ROOT = resolve_path(_paths["asset_root"])
OUTPUT_ROOT = resolve_path(_paths["output_dir"])
SEARCH_CONFIG = resolve_path(_paths["search_config"], ASSET_ROOT)
FILLING_CONFIG = resolve_path(_paths["filling_config"], ASSET_ROOT)
CONVERSION_CONFIG = resolve_path(_paths["conversion_config"], ASSET_ROOT)
BASELINE_DIR = resolve_path(_paths["baseline_dir"], ASSET_ROOT)
TRAINING_CONFIG = resolve_path(_paths["training_config"], ASSET_ROOT)
TRAINING_MODELS_DIR = resolve_path(_paths["training_models_dir"], ASSET_ROOT)
TRAINING_LOG = resolve_path(_paths["training_log"], ASSET_ROOT)


def search_inputs(config=None):
    """Resolve the model and a matching pair of active dataset files."""
    cfg = read_json(config or SEARCH_CONFIG)
    if cfg.get("simulation_run"):
        folder = resolve_path(cfg["simulation_run"])
        if not read_json(folder / "conversion_report.json").get("conversion_passed"):
            raise ValueError(f"该仿真数据目录未通过转换校验：{folder}")
        data, space = folder / "decision_space.csv", folder / "decision_space_config.json"
    else:
        data = resolve_path(cfg["decision_space_path"], ASSET_ROOT)
        space = resolve_path(cfg["decision_space_config_path"], ASSET_ROOT)
    return dict(decision_space=data, space_config=space,
                model=resolve_path(cfg["model_path"], ASSET_ROOT))
