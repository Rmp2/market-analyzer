"""
Detector de rotación sectorial.

Mide el flujo de capital entre sectores usando momentum relativo.
Identifica qué sectores están recibiendo dinero institucional
y cuáles lo están perdiendo.

Metodología:
  - Momentum relativo 1m, 3m, 6m vs SPY
  - RS Ratio (Relative Strength) normalizado
  - RRG (Relative Rotation Graph) simplificado: leading/weakening/lagging/improving
"""
from typing import Dict, List, Optional
import numpy as np
import pandas as pd

from src.logger import get_logger

logger = get_logger(__name__)

SECTOR_ETFS = {
    "XLK":  "Tecnología",
    "XLF":  "Financiero",
    "XLV":  "Salud",
    "XLE":  "Energía",
    "XLY":  "Consumo Discrecional",
    "XLP":  "Consumo Básico",
    "XLI":  "Industriales",
    "XLU":  "Utilities",
    "XLRE": "Inmobiliario",
    "XLB":  "Materiales",
    "XLC":  "Comunicaciones",
}


def compute_relative_strength(
    sector_prices: pd.Series,
    benchmark_prices: pd.Series,
    window: int = 20,
) -> pd.Series:
    """RS = (sector / benchmark) normalizado como z-score rolling."""
    ratio = sector_prices / (benchmark_prices + 1e-10)
    rs_ma = ratio.rolling(window).mean()
    rs_std = ratio.rolling(window).std()
    z = (ratio - rs_ma) / (rs_std + 1e-10)
    return z


def compute_rs_momentum(
    rs_series: pd.Series,
    momentum_window: int = 5,
) -> pd.Series:
    """Momentum del RS: cuánto está cambiando la fuerza relativa."""
    return rs_series.diff(momentum_window)


def classify_rrg_quadrant(rs_value: float, rs_momentum: float) -> str:
    """
    Clasifica según el RRG (Relative Rotation Graph):
    - LEADING:   RS > 0 y momentum > 0   sector fuerte y mejorando
    - WEAKENING: RS > 0 y momentum < 0   sector fuerte pero perdiendo impulso
    - LAGGING:   RS < 0 y momentum < 0   sector débil y empeorando
    - IMPROVING: RS < 0 y momentum > 0   sector débil pero mejorando
    """
    if rs_value > 0 and rs_momentum > 0:
        return "LEADING"
    elif rs_value > 0 and rs_momentum <= 0:
        return "WEAKENING"
    elif rs_value <= 0 and rs_momentum <= 0:
        return "LAGGING"
    else:
        return "IMPROVING"


RRG_INFO = {
    "LEADING":   {"label": "Liderando", "emoji": "[LEADING]", "color": "#2ecc71", "action": "SOBREPONDERAR"},
    "WEAKENING": {"label": "Debilitando", "emoji": "[!]",  "color": "#f39c12", "action": "REDUCIR"},
    "LAGGING":   {"label": "Rezagado", "emoji": "[BAJISTA]", "color": "#e74c3c", "action": "INFRAPONDERAR"},
    "IMPROVING": {"label": "Mejorando", "emoji": "[UP]", "color": "#3498db", "action": "ACUMULAR"},
}


def run_sector_rotation_analysis(
    price_data: Dict[str, pd.DataFrame],
    benchmark_ticker: str = "SPY",
) -> List[Dict]:
    """
    Analiza la rotación sectorial completa.

    Returns:
        Lista de sectores con su estado RRG, momentum y recomendación.
    """
    if benchmark_ticker not in price_data:
        logger.warning(f"Benchmark {benchmark_ticker} no encontrado")
        return []

    benchmark = price_data[benchmark_ticker]["Close"]
    results = []

    for etf, sector_name in SECTOR_ETFS.items():
        if etf not in price_data:
            continue

        sector = price_data[etf]["Close"]
        common_idx = benchmark.index.intersection(sector.index)
        if len(common_idx) < 60:
            continue

        b = benchmark.loc[common_idx]
        s = sector.loc[common_idx]

        rs = compute_relative_strength(s, b, window=20)
        rs_mom = compute_rs_momentum(rs, momentum_window=5)

        if rs.isna().all() or rs_mom.isna().all():
            continue

        rs_current = float(rs.dropna().iloc[-1])
        rs_mom_current = float(rs_mom.dropna().iloc[-1])

        quadrant = classify_rrg_quadrant(rs_current, rs_mom_current)
        info = RRG_INFO[quadrant]

        # Retornos
        ret_1m = float(s.pct_change(20).iloc[-1]) if len(s) > 20 else 0
        ret_3m = float(s.pct_change(60).iloc[-1]) if len(s) > 60 else 0
        ret_vs_spy_1m = ret_1m - float(b.pct_change(20).iloc[-1])

        results.append({
            "ticker": etf,
            "sector": sector_name,
            "quadrant": quadrant,
            "quadrant_label": info["label"],
            "emoji": info["emoji"],
            "color": info["color"],
            "action": info["action"],
            "rs_value": round(rs_current, 3),
            "rs_momentum": round(rs_mom_current, 3),
            "ret_1m": round(ret_1m * 100, 1),
            "ret_3m": round(ret_3m * 100, 1),
            "ret_vs_spy_1m": round(ret_vs_spy_1m * 100, 1),
            "current_price": round(float(s.iloc[-1]), 2),
        })

    # Ordenar: LEADING primero, luego IMPROVING, WEAKENING, LAGGING
    order = {"LEADING": 0, "IMPROVING": 1, "WEAKENING": 2, "LAGGING": 3}
    results.sort(key=lambda x: (order.get(x["quadrant"], 4), -x["rs_value"]))

    # Log resumen
    for r in results:
        logger.info(f"  {r['ticker']:5s} {r['emoji']} {r['quadrant_label']:12s} | "
                    f"RS={r['rs_value']:+.2f} | Mom={r['rs_momentum']:+.3f} | "
                    f"1m vs SPY: {r['ret_vs_spy_1m']:+.1f}%")

    return results


def get_rotation_narrative(rotation_data: List[Dict]) -> Dict:
    """
    Genera un resumen narrativo de la rotación sectorial.
    """
    if not rotation_data:
        return {}

    leading = [r for r in rotation_data if r["quadrant"] == "LEADING"]
    improving = [r for r in rotation_data if r["quadrant"] == "IMPROVING"]
    weakening = [r for r in rotation_data if r["quadrant"] == "WEAKENING"]
    lagging = [r for r in rotation_data if r["quadrant"] == "LAGGING"]

    # Detectar si hay rotación defensiva o cíclica
    defensive_sectors = {"XLP", "XLU", "XLV"}
    cyclical_sectors = {"XLK", "XLY", "XLF", "XLI"}

    leading_tickers = {r["ticker"] for r in leading}
    defensive_leading = leading_tickers & defensive_sectors
    cyclical_leading = leading_tickers & cyclical_sectors

    if len(defensive_leading) >= 2:
        rotation_type = "DEFENSIVA"
        rotation_signal = "[!] Rotación defensiva  el dinero huye del riesgo"
    elif len(cyclical_leading) >= 2:
        rotation_type = "CICLICA"
        rotation_signal = "[LEADING] Rotación cíclica  apetito por el riesgo creciendo"
    else:
        rotation_type = "MIXTA"
        rotation_signal = "-> Rotación mixta  sin dirección clara"

    return {
        "rotation_type": rotation_type,
        "rotation_signal": rotation_signal,
        "leading_sectors": [r["sector"] for r in leading],
        "improving_sectors": [r["sector"] for r in improving],
        "weakening_sectors": [r["sector"] for r in weakening],
        "lagging_sectors": [r["sector"] for r in lagging],
        "best_sector": leading[0] if leading else (improving[0] if improving else None),
        "worst_sector": lagging[-1] if lagging else None,
    }
