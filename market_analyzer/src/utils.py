"""
utils.py - Funciones utilitarias compartidas.
Centraliza operaciones comunes para evitar duplicacion y errores.
"""
from typing import Any, Optional
import numpy as np
import pandas as pd


def safe_last(series: pd.Series, default: Any = None) -> Any:
    """
    Accede al ultimo valor de una Serie de forma segura.
    Evita IndexError cuando la serie esta vacia o tiene NaN.
    """
    if series is None or len(series) == 0:
        return default
    val = series.dropna()
    if len(val) == 0:
        return default
    return val.iloc[-1]


def safe_float(value: Any, default: float = 0.0) -> float:
    """Convierte a float de forma segura."""
    try:
        result = float(value)
        if np.isnan(result) or np.isinf(result):
            return default
        return result
    except (TypeError, ValueError):
        return default


def safe_div(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Division segura que evita ZeroDivisionError."""
    if denominator == 0 or np.isnan(denominator):
        return default
    return numerator / denominator


def validate_dataframe(df: pd.DataFrame, required_cols: list, min_rows: int = 20) -> tuple:
    """
    Valida que un DataFrame tiene las columnas y filas necesarias.
    
    Returns:
        (is_valid: bool, error_message: str)
    """
    if df is None or df.empty:
        return False, "DataFrame vacio"
    if len(df) < min_rows:
        return False, f"Datos insuficientes: {len(df)} filas (minimo {min_rows})"
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        return False, f"Columnas faltantes: {missing}"
    return True, ""


def pct_change_safe(series: pd.Series, periods: int = 1) -> pd.Series:
    """pct_change con manejo de division por cero."""
    return series.pct_change(periods).replace([np.inf, -np.inf], np.nan)
