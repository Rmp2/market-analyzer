"""
Escáner de oportunidades de inversión.

Analiza el universo completo de acciones (80+) y detecta las que
presentan mejores condiciones técnicas + macro en el momento actual.

Filtros aplicados:
  1. Técnico: RSI, MACD, posición vs medias móviles, volumen
  2. Momentum relativo: rendimiento vs sector y vs mercado
  3. Contexto macro: favorece sectores según el régimen detectado
  4. Score final: ranking de 0-100 por oportunidad

Output: top 10-15 activos con mayor potencial RIGHT NOW
"""
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml

from src.logger import get_logger
from src.config_loader import get_params
from src.features.technical import compute_all_indicators
from src.ingestion.demo_data import generate_synthetic_market_data

logger = get_logger(__name__)

UNIVERSE_FILE = Path(__file__).parent.parent.parent / "config" / "universe.yaml"
CACHE_DIR = Path(__file__).parent.parent.parent / "data" / "cache"


def load_universe() -> Dict:
    with open(UNIVERSE_FILE, encoding='utf-8') as f:
        return yaml.safe_load(f)


def get_all_universe_tickers() -> List[Dict]:
    """Retorna lista plana de todos los tickers con metadata de sector."""
    universe = load_universe()
    result = []
    for sector_id, sector_data in universe.items():
        for item in sector_data.get("tickers", []):
            result.append({
                "ticker": item["ticker"],
                "name": item["name"],
                "sector": sector_id,
                "sector_name": sector_data["name"],
                "sector_etf": sector_data.get("etf", "SPY"),
                "cycle_type": sector_data.get("cycle_type", "neutral"),
            })
    return result


def _get_sector_bias(regime: str) -> Dict[str, float]:
    """
    Según el régimen de mercado, asigna un multiplicador de score por tipo de ciclo.
    Esto refleja la rotación sectorial que ocurre en cada régimen.
    """
    biases = {
        "BULL_TREND": {
            "growth": 1.20,
            "cyclical": 1.15,
            "defensive": 0.85,
            "interest_sensitive": 1.00,
            "international": 1.05,
            "speculative": 1.10,
        },
        "RANGING": {
            "growth": 1.00,
            "cyclical": 0.95,
            "defensive": 1.10,
            "interest_sensitive": 1.05,
            "international": 1.00,
            "speculative": 0.90,
        },
        "BEAR_STRESS": {
            "growth": 0.80,
            "cyclical": 0.75,
            "defensive": 1.25,
            "interest_sensitive": 1.15,
            "international": 0.85,
            "speculative": 0.60,
        },
    }
    return biases.get(regime, biases["RANGING"])


def _score_opportunity(
    df: pd.DataFrame,
    ticker_meta: Dict,
    sector_returns: Optional[pd.Series],
    market_returns: Optional[pd.Series],
    sector_bias: float,
) -> Dict:
    """
    Calcula el score de oportunidad para un activo individual.

    Componentes:
      - Recuperación técnica (30%): RSI en zona de recuperación, no sobrecomprado
      - Tendencia (25%): posición respecto a medias móviles
      - Momentum relativo (25%): vs sector y vs mercado
      - Volumen (10%): confirmación institucional
      - Setup (10%): squeeze o ruptura inminente
    """
    if len(df) < 60:
        return {}

    score = 50.0
    reasons = []
    warnings = []

    close = df["Close"]
    current_price = float(close.iloc[-1])

    #  1. RSI: zona de oportunidad (30-55) 
    if "RSI" in df.columns:
        rsi = float(df["RSI"].iloc[-1])
        if 28 <= rsi <= 42:
            score += 18
            reasons.append(f"RSI={rsi:.0f} zona de sobreventa  potencial rebote")
        elif 42 < rsi <= 55:
            score += 10
            reasons.append(f"RSI={rsi:.0f} recuperando desde zona baja")
        elif rsi > 72:
            score -= 18
            warnings.append(f"RSI={rsi:.0f} sobrecomprado")
        elif rsi < 28:
            score += 8
            reasons.append(f"RSI={rsi:.0f} extremo  posible capitulación")

    #  2. Posición vs medias móviles 
    if "SMA_200" in df.columns and "SMA_50" in df.columns:
        sma200 = float(df["SMA_200"].iloc[-1])
        sma50 = float(df["SMA_50"].iloc[-1])

        if current_price > sma200:
            pct_above = (current_price - sma200) / sma200 * 100
            if pct_above < 5:
                score += 15
                reasons.append(f"Precio justo sobre SMA200 (+{pct_above:.1f}%)  zona de interés")
            elif pct_above < 15:
                score += 8
            else:
                score -= 5
                warnings.append("Precio muy extendido sobre SMA200")
        else:
            pct_below = (sma200 - current_price) / sma200 * 100
            if pct_below < 8:
                score += 5
                reasons.append(f"Cerca de SMA200 (-{pct_below:.1f}%)  posible soporte")
            else:
                score -= 12
                warnings.append(f"Precio {pct_below:.0f}% bajo SMA200")

        if current_price > sma50 and df["Close"].iloc[-5] < sma50:
            score += 10
            reasons.append("Cruce alcista reciente de SMA50")

    #  3. Momentum relativo 
    ret_1m = float(df["Return_20d"].iloc[-1]) if "Return_20d" in df.columns else 0
    ret_3m = float(close.pct_change(60).iloc[-1]) if len(close) > 60 else 0

    if sector_returns is not None and len(sector_returns) > 0:
        sector_1m = float(sector_returns.pct_change(20).iloc[-1]) if len(sector_returns) > 20 else 0
        rel_mom = ret_1m - sector_1m
        if rel_mom > 0.03:
            score += 12
            reasons.append(f"Outperforma su sector en 1m (+{rel_mom*100:.1f}%)")
        elif rel_mom < -0.05:
            score -= 8
            warnings.append(f"Underperforma su sector en 1m ({rel_mom*100:.1f}%)")

    # Momentum absoluto: reversión a la media tras caída fuerte
    if ret_3m < -0.15:
        score += 12
        reasons.append(f"Caída de {ret_3m*100:.0f}% en 3m  posible reversión")
    elif ret_3m > 0.30:
        score -= 8
        warnings.append(f"Subida de {ret_3m*100:.0f}% en 3m  posible toma de beneficios")

    #  4. Volumen institucional 
    if "Vol_ratio" in df.columns:
        vol_ratio = float(df["Vol_ratio"].iloc[-5:].mean())
        if vol_ratio > 1.4:
            score += 10
            reasons.append(f"Volumen {vol_ratio:.1f}x sobre la media  interés institucional")
        elif vol_ratio < 0.6:
            score -= 5
            warnings.append("Volumen muy bajo  poca convicción")

    #  5. Setup técnico: squeeze o ruptura 
    if "BB_width" in df.columns:
        bb_width = df["BB_width"].iloc[-1]
        bb_width_ma = df["BB_width"].rolling(50).mean().iloc[-1]
        if not np.isnan(bb_width_ma) and bb_width < bb_width_ma * 0.65:
            score += 10
            reasons.append("Squeeze de Bollinger  expansión de volatilidad inminente")

    if "MACD_hist" in df.columns:
        hist = df["MACD_hist"].iloc[-1]
        hist_prev = df["MACD_hist"].iloc[-3]
        if hist > 0 and hist_prev < 0:
            score += 8
            reasons.append("Cruce alcista MACD reciente")
        elif hist < 0 and hist > hist_prev and df["MACD_hist"].iloc[-5] < hist_prev:
            score += 6
            reasons.append("MACD histograma mejorando  posible cruce próximo")

    #  6. ADX: confirmar que hay tendencia 
    if "ADX" in df.columns:
        adx = float(df["ADX"].iloc[-1])
        di_plus = float(df["DI_plus"].iloc[-1]) if "DI_plus" in df.columns else 0
        di_minus = float(df["DI_minus"].iloc[-1]) if "DI_minus" in df.columns else 0
        if adx > 25 and di_plus > di_minus:
            score += 8
            reasons.append(f"ADX={adx:.0f} con DI+ dominante  tendencia alcista estructural")

    #  Aplicar bias sectorial según régimen 
    score = 50 + (score - 50) * sector_bias

    #  Calcular niveles de precio 
    atr_val = float(df["ATR"].iloc[-1]) if "ATR" in df.columns else current_price * 0.02
    stop_loss = round(current_price - 2.0 * atr_val, 2)
    target_1 = round(current_price + 2.0 * atr_val * 1.5, 2)
    target_2 = round(current_price + 2.0 * atr_val * 3.0, 2)
    risk_pct = round((current_price - stop_loss) / current_price * 100, 1)
    reward_1_pct = round((target_1 - current_price) / current_price * 100, 1)

    #  Clasificar la oportunidad 
    final_score = float(np.clip(score, 0, 100))
    if final_score >= 72:
        opportunity_type = "FUERTE OPORTUNIDAD"
        opportunity_color = "#2ecc71"
    elif final_score >= 60:
        opportunity_type = "OPORTUNIDAD"
        opportunity_color = "#27ae60"
    elif final_score >= 52:
        opportunity_type = "VIGILAR"
        opportunity_color = "#f39c12"
    else:
        opportunity_type = "NEUTRO"
        opportunity_color = "#888"

    return {
        "ticker": ticker_meta["ticker"],
        "name": ticker_meta["name"],
        "sector": ticker_meta["sector_name"],
        "cycle_type": ticker_meta["cycle_type"],
        "score": round(final_score, 1),
        "opportunity_type": opportunity_type,
        "opportunity_color": opportunity_color,
        "price": {
            "current": round(current_price, 2),
            "stop_loss": stop_loss,
            "target_1": target_1,
            "target_2": target_2,
            "risk_pct": risk_pct,
            "reward_1_pct": reward_1_pct,
            "risk_reward": round(reward_1_pct / (risk_pct + 0.001), 2),
        },
        "reasons": reasons,
        "warnings": warnings,
        "technicals": {
            "rsi": round(float(df["RSI"].iloc[-1]), 1) if "RSI" in df.columns else None,
            "adx": round(float(df["ADX"].iloc[-1]), 1) if "ADX" in df.columns else None,
            "ret_1m": round(ret_1m * 100, 1),
            "ret_3m": round(ret_3m * 100, 1),
            "vol_ratio": round(float(df["Vol_ratio"].iloc[-5:].mean()), 2) if "Vol_ratio" in df.columns else None,
        },
        "as_of": str(df.index[-1].date()),
    }


def run_scanner(
    price_data: Dict[str, pd.DataFrame],
    indicators_data: Dict[str, pd.DataFrame],
    regime: str = "RANGING",
    macro_score: float = 50.0,
    top_n: int = 12,
    min_score: float = 52.0,
) -> List[Dict]:
    """
    Ejecuta el escáner completo sobre todos los activos disponibles.

    Args:
        price_data: Dict de DataFrames con precios.
        indicators_data: Dict de DataFrames con indicadores.
        regime: Régimen detectado por el sistema.
        macro_score: Score macro actual.
        top_n: Número de top oportunidades a retornar.
        min_score: Score mínimo para incluir en resultados.

    Returns:
        Lista de oportunidades ordenadas por score.
    """
    logger.info(f"Escáner iniciado: {len(indicators_data)} activos | Régimen: {regime}")

    sector_bias = _get_sector_bias(regime)
    universe_meta = {item["ticker"]: item for item in get_all_universe_tickers()}

    # Calcular retornos de mercado y sector para momentum relativo
    market_returns = None
    if "SPY" in price_data:
        market_returns = price_data["SPY"]["Close"]
    sector_cache = {}

    opportunities = []
    for ticker, df_ind in indicators_data.items():
        meta = universe_meta.get(ticker, {
            "ticker": ticker, "name": ticker,
            "sector": "unknown", "sector_name": "Desconocido",
            "sector_etf": "SPY", "cycle_type": "neutral",
        })

        cycle = meta.get("cycle_type", "neutral")
        bias = sector_bias.get(cycle, 1.0)

        sector_etf = meta.get("sector_etf", "SPY")
        sector_ret = price_data.get(sector_etf, {})
        sector_series = sector_ret["Close"] if isinstance(sector_ret, pd.DataFrame) and "Close" in sector_ret else None

        result = _score_opportunity(df_ind, meta, sector_series, market_returns, bias)
        if result and result.get("score", 0) >= min_score:
            opportunities.append(result)

    # Ajuste adicional por macro: si macro es muy buena, bonus a growth; si mala, bonus a defensivos
    for opp in opportunities:
        if macro_score > 65 and opp["cycle_type"] in ["growth", "cyclical"]:
            opp["score"] = min(100, opp["score"] * 1.05)
            opp["reasons"].append(f"Macro favorable ({macro_score:.0f}/100)  favorece {opp['cycle_type']}")
        elif macro_score < 40 and opp["cycle_type"] == "defensive":
            opp["score"] = min(100, opp["score"] * 1.08)
            opp["reasons"].append(f"Macro adversa ({macro_score:.0f}/100)  favorece defensivos")

    # Normalizar scores: distribucion realista basada en ranking
    # Top 15% = STRONG (>=72) | Medio 50% = WATCH (50-71) | Bottom 35% = WEAK (<50)
    if len(opportunities) >= 5:
        import numpy as np
        opportunities.sort(key=lambda x: x["score"], reverse=True)
        n = len(opportunities)
        strong_cutoff = max(1, int(n * 0.15))   # Top 15%
        watch_cutoff  = max(2, int(n * 0.65))   # Next 50%
        for rank, o in enumerate(opportunities):
            if rank < strong_cutoff:
                # Strong: 72-95, mejor rank = mayor score
                o["score"] = round(95 - (rank / max(strong_cutoff-1, 1)) * 23, 1)
            elif rank < watch_cutoff:
                # Watch: 50-71
                rel = (rank - strong_cutoff) / max(watch_cutoff - strong_cutoff - 1, 1)
                o["score"] = round(71 - rel * 21, 1)
            else:
                # Weak: 30-49
                rel = (rank - watch_cutoff) / max(n - watch_cutoff - 1, 1)
                o["score"] = round(49 - rel * 19, 1)

    opportunities.sort(key=lambda x: x["score"], reverse=True)
    top = opportunities[:top_n]

    logger.info(f"Escáner completado: {len(opportunities)} oportunidades encontradas, top {len(top)} seleccionadas")
    for opp in top[:5]:
        logger.info(f"  {opp['ticker']:6s} {opp['opportunity_type']:22s} Score={opp['score']:.0f}")

    return top


def run_scanner_with_synthetic_data(
    regime: str = "RANGING",
    macro_score: float = 55.0,
    top_n: int = 12,
) -> List[Dict]:
    """
    Versión del escáner que usa datos sintéticos cuando no hay internet.
    Genera datos para todas las acciones del universo.
    """
    universe_items = get_all_universe_tickers()
    logger.info(f"Generando datos sintéticos para {len(universe_items)} activos del universo...")

    # Generar datos base
    base_data = generate_synthetic_market_data(seed=99)

    # Simular datos para cada ticker con características del sector
    price_data = {}
    indicators_data = {}
    rng = np.random.default_rng(42)

    sector_profiles = {
        "growth":    {"mu": 0.18, "sigma": 0.28},
        "cyclical":  {"mu": 0.12, "sigma": 0.22},
        "defensive": {"mu": 0.08, "sigma": 0.13},
        "interest_sensitive": {"mu": 0.06, "sigma": 0.18},
        "international": {"mu": 0.10, "sigma": 0.20},
        "speculative": {"mu": 0.25, "sigma": 0.45},
        "neutral":   {"mu": 0.10, "sigma": 0.18},
    }

    from src.ingestion.demo_data import _simulate_gbm_with_jumps
    dates = base_data["SPY"].index
    n = len(dates)

    for i, item in enumerate(universe_items):
        profile = sector_profiles.get(item["cycle_type"], sector_profiles["neutral"])
        seed_i = 100 + i
        rets = _simulate_gbm_with_jumps(n, profile["mu"], profile["sigma"],
                                         jump_intensity=0.008, jump_size=0.025, seed=seed_i)
        start_price = rng.uniform(20, 500)
        close = start_price * np.exp(np.cumsum(rets))
        close = np.maximum(close, 1.0)
        daily_range = np.abs(rng.normal(0, profile["sigma"] / np.sqrt(252) * 1.3, n))
        df = pd.DataFrame({
            "Open": np.roll(close, 1),
            "High": close * (1 + daily_range * 0.6),
            "Low":  close * (1 - daily_range * 0.6),
            "Close": close,
            "Volume": rng.poisson(5e6 * rng.uniform(0.2, 3.0), n).astype(float),
            "quality_flag": "CLEAN",
        }, index=dates)
        df.index.name = "Date"

        ticker = item["ticker"]
        price_data[ticker] = df
        try:
            indicators_data[ticker] = compute_all_indicators(df)
        except Exception:
            pass

    # Añadir ETFs de sector también
    for k, v in base_data.items():
        price_data[k] = v
        try:
            indicators_data[k] = compute_all_indicators(v)
        except Exception:
            pass

    return run_scanner(price_data, indicators_data, regime, macro_score, top_n)
