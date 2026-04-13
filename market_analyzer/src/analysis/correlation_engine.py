"""
Motor de correlaciones entre activos.
Calcula correlaciones rolling y detecta cambios de régimen en correlaciones.
"""
from typing import Dict, Optional

import numpy as np
import pandas as pd

from src.logger import get_logger

logger = get_logger(__name__)


def compute_correlation_matrix(
    returns_matrix: pd.DataFrame,
    window: int = 60,
    method: str = "pearson",
) -> pd.DataFrame:
    """
    Calcula la matriz de correlación rolling sobre la ventana más reciente.

    Args:
        returns_matrix: DataFrame de retornos (filas=fechas, cols=tickers).
        window: Ventana en días.
        method: 'pearson' o 'spearman'.

    Returns:
        Matriz de correlación para el periodo más reciente.
    """
    recent = returns_matrix.tail(window).dropna(how="all")
    if len(recent) < 10:
        return pd.DataFrame()
    corr = recent.corr(method=method)
    logger.info(f"Matriz de correlación calculada: {corr.shape[0]} activos, {window}d")
    return corr


def get_rolling_correlation(
    returns_matrix: pd.DataFrame,
    ticker_a: str,
    ticker_b: str,
    window: int = 60,
) -> pd.Series:
    """
    Correlación rolling entre dos activos.
    """
    if ticker_a not in returns_matrix.columns or ticker_b not in returns_matrix.columns:
        return pd.Series(dtype=float)
    return returns_matrix[ticker_a].rolling(window).corr(returns_matrix[ticker_b])


def find_high_correlation_pairs(
    corr_matrix: pd.DataFrame,
    threshold: float = 0.70,
) -> list:
    """
    Identifica pares de activos con correlación alta (> threshold).
    Útil para detectar concentración de riesgo en portfolio.
    """
    pairs = []
    tickers = corr_matrix.columns.tolist()
    for i in range(len(tickers)):
        for j in range(i + 1, len(tickers)):
            corr_val = corr_matrix.iloc[i, j]
            if abs(corr_val) > threshold:
                pairs.append({
                    "ticker_a": tickers[i],
                    "ticker_b": tickers[j],
                    "correlation": round(float(corr_val), 3),
                    "relationship": "positiva" if corr_val > 0 else "negativa",
                })
    pairs.sort(key=lambda x: abs(x["correlation"]), reverse=True)
    return pairs


def compute_portfolio_risk(
    weights: Dict[str, float],
    returns_matrix: pd.DataFrame,
    window: int = 60,
) -> Dict:
    """
    Calcula métricas de riesgo de un portfolio dado pesos por ticker.

    Returns:
        Dict con: volatility_annual, diversification_ratio, max_pair_correlation.
    """
    tickers = [t for t in weights if t in returns_matrix.columns]
    if not tickers:
        return {}

    w = np.array([weights[t] for t in tickers])
    w = w / w.sum()

    recent = returns_matrix[tickers].tail(window).dropna()
    cov = recent.cov() * 252  # Anualizar

    port_vol = float(np.sqrt(w @ cov.values @ w))
    asset_vols = np.sqrt(np.diag(cov.values))
    weighted_avg_vol = float(np.dot(w, asset_vols))
    diversification_ratio = weighted_avg_vol / (port_vol + 1e-10)

    corr = compute_correlation_matrix(returns_matrix[tickers], window)
    pairs = find_high_correlation_pairs(corr, threshold=0.70)

    return {
        "portfolio_volatility_annual": round(port_vol, 4),
        "diversification_ratio": round(diversification_ratio, 3),
        "high_correlation_pairs": pairs[:5],
        "n_assets": len(tickers),
    }
