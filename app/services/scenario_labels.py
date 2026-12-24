"""Centralized scenario names and user-facing entity/variable labels."""

import json
from functools import lru_cache
from pathlib import Path


CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "scenario_labels.json"


@lru_cache(maxsize=1)
def _config():
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8-sig"))


def _scenario(scenario_id):
    return _config().get("scenarios", {}).get(str(scenario_id), {})


def scenario_name(scenario_id, default=None):
    return _scenario(scenario_id).get("name", default or f"场景{scenario_id}")


def scenario_title(scenario_id, default=""):
    return _scenario(scenario_id).get("title", default)


def variable_label(scenario_id, key, default=None):
    return _scenario(scenario_id).get("variables", {}).get(key, default or key)


def entity_label(scenario_id, key, default=None):
    return _scenario(scenario_id).get("entities", {}).get(key, default or key)
