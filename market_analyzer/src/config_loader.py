"""
Cargador centralizado de configuración.
Lee assets.yaml y parameters.yaml y los expone como objetos Python.
"""
import logging
import os
from pathlib import Path
from typing import Any, Dict

import yaml

logger = logging.getLogger(__name__)

CONFIG_DIR = Path(__file__).parent.parent / "config"


def _load_yaml(filename: str) -> Dict[str, Any]:
    path = CONFIG_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_assets() -> Dict[str, Any]:
    return _load_yaml("assets.yaml")


def get_params() -> Dict[str, Any]:
    return _load_yaml("parameters.yaml")


def get_all_tickers() -> list:
    """Retorna lista plana de todos los tickers configurados."""
    assets = get_assets()
    tickers = []
    for category in assets.values():
        if isinstance(category, dict):
            for subcategory in category.values():
                if isinstance(subcategory, list):
                    for item in subcategory:
                        if isinstance(item, dict) and "ticker" in item:
                            tickers.append(item["ticker"])
        elif isinstance(category, list):
            for item in category:
                if isinstance(item, dict) and "ticker" in item:
                    tickers.append(item["ticker"])
    return list(dict.fromkeys(tickers))  # deduplicate preserving order


def get_tickers_by_category(category: str) -> list:
    """Retorna tickers de una categoría específica."""
    assets = get_assets()
    result = []
    cat = assets.get(category, {})
    if isinstance(cat, list):
        return [item["ticker"] for item in cat if "ticker" in item]
    if isinstance(cat, dict):
        for sub in cat.values():
            if isinstance(sub, list):
                result.extend(item["ticker"] for item in sub if "ticker" in item)
    return result
