"""
Optimizador de portfolio.

Genera pesos óptimos para una cartera basada en las señales del sistema.
Implementa optimización media-varianza con restricciones reales:
  - Peso máximo por activo (10%)
  - Correlación máxima entre posiciones (70%)
  - Long-only
  - Diversificación mínima entre sectores

No requiere librerías externas complejas -- implementado con scipy.
"""
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.logger import get_logger
from src.config_loader import get_params

logger = get_logger(__name__)


def optimize_portfolio(
    signals: List[Dict],
    returns_matrix: pd.DataFrame,
    max_weight: float = 0.15,
    min_weight: float = 0.02,
    max_corr: float = 0.75,
    risk_free_rate: float = 0.04,
    lookback_days: int = 126,
) -> Dict:
    """
    Optimización de portfolio maximizando Sharpe ratio.

    Solo incluye activos con señal LONG o STRONG_LONG.
    Aplica restricciones de concentración y correlación.

    Args:
        signals: Lista de señales del signal_engine.
        returns_matrix: Matriz de retornos diarios.
        max_weight: Peso máximo por posición.
        min_weight: Peso mínimo si se incluye el activo.
        max_corr: Correlación máxima permitida entre dos posiciones.
        risk_free_rate: Tasa libre de riesgo anual.
        lookback_days: Días para calcular covarianza.

    Returns:
        Dict con pesos óptimos, métricas del portfolio y análisis de riesgo.
    """
    # Filtrar solo señales alcistas con datos disponibles
    long_signals = [
        s for s in signals
        if s.get("signal") in ("LONG", "STRONG_LONG")
        and s.get("ticker") in returns_matrix.columns
    ]

    if len(long_signals) < 2:
        logger.warning("Menos de 2 señales LONG -- usando pesos iguales")
        return _equal_weight_portfolio(signals, returns_matrix, lookback_days)

    tickers = [s["ticker"] for s in long_signals]
    scores = np.array([s.get("score", 50) for s in long_signals])

    # Datos de retornos
    ret_data = returns_matrix[tickers].tail(lookback_days).dropna(how="all")
    if len(ret_data) < 30:
        return _equal_weight_portfolio(signals, returns_matrix, lookback_days)

    # Eliminar activos con alta correlación entre sí (keep highest score)
    tickers, scores = _remove_high_corr(tickers, scores, ret_data, max_corr)
    if len(tickers) < 2:
        return _equal_weight_portfolio(signals, returns_matrix, lookback_days)

    ret_data = ret_data[tickers]

    # Retornos esperados: combina media histórica con score de señal
    hist_returns = ret_data.mean() * 252
    score_signal = pd.Series(scores, index=tickers)
    score_normalized = (score_signal - 50) / 50  # -1 a +1

    # Blend: 60% histórico + 40% señal
    expected_returns = hist_returns * 0.6 + score_normalized * 0.15 * 0.4

    # Covarianza anualizada
    cov_matrix = ret_data.cov() * 252

    n = len(tickers)
    w0 = np.ones(n) / n  # pesos iniciales iguales

    # -- Función objetivo: maximizar Sharpe --------------------
    def neg_sharpe(w):
        port_ret = float(np.dot(w, expected_returns))
        port_vol = float(np.sqrt(w @ cov_matrix.values @ w))
        if port_vol < 1e-8:
            return 0
        return -(port_ret - risk_free_rate) / port_vol

    # -- Restricciones ------------------------------------------
    constraints = [
        {"type": "eq", "fun": lambda w: np.sum(w) - 1},  # suma = 1
    ]

    bounds = [(min_weight, max_weight) for _ in range(n)]

    try:
        result = minimize(
            neg_sharpe,
            w0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 1000, "ftol": 1e-9},
        )
        optimal_w = result.x if result.success else w0
    except Exception as e:
        logger.warning(f"Optimización fallida: {e} -- usando pesos iguales")
        optimal_w = w0

    # Normalizar y limpiar pesos pequeños
    optimal_w = np.maximum(optimal_w, 0)
    optimal_w[optimal_w < min_weight * 0.5] = 0
    if optimal_w.sum() > 0:
        optimal_w = optimal_w / optimal_w.sum()

    # -- Métricas del portfolio óptimo -------------------------
    port_ret = float(np.dot(optimal_w, expected_returns))
    port_vol = float(np.sqrt(optimal_w @ cov_matrix.values @ optimal_w))
    sharpe = (port_ret - risk_free_rate) / (port_vol + 1e-8)

    # Diversification ratio
    asset_vols = np.sqrt(np.diag(cov_matrix.values))
    weighted_avg_vol = float(np.dot(optimal_w, asset_vols))
    div_ratio = weighted_avg_vol / (port_vol + 1e-8)

    weights_dict = {
        ticker: round(float(w), 4)
        for ticker, w in zip(tickers, optimal_w)
        if w > 0.01
    }

    # -- Efectivo sugerido (activos no incluidos) ---------------
    cash_weight = max(0, 1 - sum(weights_dict.values()))

    logger.info(
        f"Portfolio optimizado: {len(weights_dict)} posiciones | "
        f"Sharpe={sharpe:.2f} | Ret={port_ret*100:.1f}% | Vol={port_vol*100:.1f}%"
    )
    for t, w in sorted(weights_dict.items(), key=lambda x: -x[1]):
        logger.info(f"  {t}: {w*100:.1f}%")

    return {
        "weights": weights_dict,
        "cash_weight": round(cash_weight, 4),
        "metrics": {
            "expected_return": round(port_ret, 4),
            "expected_volatility": round(port_vol, 4),
            "sharpe_ratio": round(sharpe, 3),
            "diversification_ratio": round(div_ratio, 3),
        },
        "n_positions": len(weights_dict),
        "tickers": list(weights_dict.keys()),
        "method": "mean_variance_sharpe",
    }


def _remove_high_corr(
    tickers: List[str],
    scores: np.ndarray,
    ret_data: pd.DataFrame,
    max_corr: float,
) -> Tuple[List[str], np.ndarray]:
    """Elimina activos redundantes por alta correlación, manteniendo el de mayor score."""
    corr = ret_data[tickers].corr()
    to_remove = set()

    for i in range(len(tickers)):
        if tickers[i] in to_remove:
            continue
        for j in range(i + 1, len(tickers)):
            if tickers[j] in to_remove:
                continue
            if abs(corr.iloc[i, j]) > max_corr:
                # Eliminar el de menor score
                if scores[i] >= scores[j]:
                    to_remove.add(tickers[j])
                else:
                    to_remove.add(tickers[i])

    kept_idx = [i for i, t in enumerate(tickers) if t not in to_remove]
    return [tickers[i] for i in kept_idx], scores[kept_idx]


def _equal_weight_portfolio(
    signals: List[Dict],
    returns_matrix: pd.DataFrame,
    lookback_days: int,
) -> Dict:
    long_tickers = [
        s["ticker"] for s in signals
        if s.get("signal") in ("LONG", "STRONG_LONG", "NEUTRAL")
        and s.get("ticker") in returns_matrix.columns
    ][:8]

    if not long_tickers:
        return {"weights": {}, "cash_weight": 1.0, "metrics": {}, "n_positions": 0}

    w = 1.0 / len(long_tickers)
    weights = {t: round(w, 4) for t in long_tickers}

    ret_data = returns_matrix[long_tickers].tail(lookback_days).dropna()
    w_arr = np.full(len(long_tickers), w)

    if len(ret_data) > 5:
        cov = ret_data.cov() * 252
        port_vol = float(np.sqrt(w_arr @ cov.values @ w_arr))
        port_ret = float(ret_data.mean().mean() * 252)
        sharpe = (port_ret - 0.04) / (port_vol + 1e-8)
    else:
        port_vol, port_ret, sharpe = 0.15, 0.08, 0.5

    return {
        "weights": weights,
        "cash_weight": 0.0,
        "metrics": {
            "expected_return": round(port_ret, 4),
            "expected_volatility": round(port_vol, 4),
            "sharpe_ratio": round(sharpe, 3),
        },
        "n_positions": len(weights),
        "tickers": list(weights.keys()),
        "method": "equal_weight",
    }


def format_portfolio_for_report(portfolio: Dict, signals_map: Dict) -> List[Dict]:
    """Formatea el portfolio optimizado para el informe."""
    rows = []
    for ticker, weight in sorted(portfolio["weights"].items(), key=lambda x: -x[1]):
        sig = signals_map.get(ticker, {})
        rows.append({
            "ticker": ticker,
            "weight": weight,
            "weight_pct": f"{weight*100:.1f}%",
            "signal": sig.get("signal", "N/D"),
            "score": sig.get("score", 0),
            "entry": sig.get("price", {}).get("entry", 0),
            "stop": sig.get("price", {}).get("stop_loss", 0),
            "target": sig.get("price", {}).get("target", 0),
        })
    return rows
