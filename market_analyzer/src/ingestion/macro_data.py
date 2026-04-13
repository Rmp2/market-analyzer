"""
Descarga de datos macroeconómicos.
- Yields del Tesoro de EE.UU. via yfinance
- Indicadores macro via proxies ETF cuando FRED no está disponible
- Calcula: curva de tipos, spread 10y-2y, señal macro compuesta
"""
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import yfinance as yf

from src.logger import get_logger
from src.config_loader import get_params

logger = get_logger(__name__)
CACHE_DIR = Path(__file__).parent.parent.parent / "data" / "cache"


def download_macro_data(
    start: Optional[str] = None,
    lookback_years: int = 5,
    use_cache: bool = True,
) -> Dict[str, pd.Series]:
    """
    Descarga datos macroeconómicos clave.

    Returns:
        Dict con series macro: yields, VIX, spreads, DXY.
    """
    if start is None:
        start = (datetime.now() - timedelta(days=lookback_years * 365)).strftime("%Y-%m-%d")
    end = datetime.now().strftime("%Y-%m-%d")

    cache_file = CACHE_DIR / f"macro_{start[:7]}.parquet"

    if use_cache and cache_file.exists():
        age = datetime.now() - datetime.fromtimestamp(cache_file.stat().st_mtime)
        if age < timedelta(hours=12):
            logger.info("Cargando datos macro desde caché")
            df = pd.read_parquet(cache_file)
            return {col: df[col].dropna() for col in df.columns}

    logger.info("Descargando datos macroeconómicos...")
    macro_tickers = {
        "yield_10y": "^TNX",
        "yield_30y": "^TYX",
        "yield_3m": "^IRX",
        "vix": "^VIX",
        "dxy": "UUP",      # USD proxy ETF
        "gold": "GLD",
        "oil": "USO",
        "hy_spread_proxy": "HYG",   # High yield proxy
        "ig_spread_proxy": "LQD",   # IG proxy
        "tips": "TIP",              # Inflation expectations proxy
        "sp500": "SPY",
        "long_bonds": "TLT",
    }

    result = {}
    for name, ticker in macro_tickers.items():
        try:
            raw = yf.download(ticker, start=start, end=end,
                              auto_adjust=True, progress=False, threads=False)
            if raw.empty:
                continue
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)
            series = raw["Close"].copy()
            series.index = pd.to_datetime(series.index).tz_localize(None)
            series.name = name
            result[name] = series
            logger.info(f"   {name} ({ticker}): {len(series)} puntos")
        except Exception as e:
            logger.warning(f"   Error en {name}: {e}")

    # Calcular spreads derivados
    if "yield_10y" in result and "yield_3m" in result:
        combined_idx = result["yield_10y"].index.intersection(result["yield_3m"].index)
        result["yield_curve_spread"] = (
            result["yield_10y"].loc[combined_idx] - result["yield_3m"].loc[combined_idx]
        )
        result["yield_curve_spread"].name = "yield_curve_spread"
        logger.info("   Spread curva de tipos calculado (10y - 3m)")

    # Guardar caché
    if result:
        df = pd.DataFrame(result)
        df.to_parquet(cache_file)

    return result


def build_macro_score(
    macro_data: Dict[str, pd.Series],
    lookback: int = 20,
) -> pd.Series:
    """
    Construye un índice macro compuesto de 0 a 100.

    0 = condiciones macro muy negativas (bear)
    50 = condiciones neutrales
    100 = condiciones macro muy positivas (bull)

    Componentes y pesos:
    - Curva de tipos (30%): curva positiva = bullish
    - VIX nivel (25%): VIX bajo = bullish
    - VIX tendencia (15%): VIX bajando = bullish
    - Momentum bonds cortos vs largos (15%): flight to safety
    - DXY tendencia (15%): DXY estable/bajando = bullish para equities

    Returns:
        Serie diaria con score macro 0-100.
    """
    scores = pd.DataFrame()

    # 1. Yield curve (30%)  curva positiva es bullish
    if "yield_curve_spread" in macro_data:
        ycs = macro_data["yield_curve_spread"].rolling(lookback).mean()
        # Normalizar: spread > 1.5% = muy positivo, < -0.5% = muy negativo
        yc_score = ((ycs - (-0.5)) / (1.5 - (-0.5))).clip(0, 1) * 100
        scores["yield_curve"] = yc_score

    # 2. VIX nivel (25%)  VIX bajo es bullish
    if "vix" in macro_data:
        vix = macro_data["vix"]
        # VIX < 15 = 100, VIX > 35 = 0
        vix_score = ((35 - vix) / (35 - 12)).clip(0, 1) * 100
        scores["vix_level"] = vix_score

    # 3. VIX tendencia (15%)  VIX bajando es bullish
    if "vix" in macro_data:
        vix = macro_data["vix"]
        vix_trend = vix.rolling(5).mean() - vix.rolling(20).mean()
        # Pendiente negativa = VIX bajando = bullish
        vix_trend_score = ((-vix_trend - (-5)) / (5 - (-5))).clip(0, 1) * 100
        scores["vix_trend"] = vix_trend_score

    # 4. Bond momentum (15%)  TLT bajando (yields subiendo bruscamente) = bearish
    if "long_bonds" in macro_data:
        bonds = macro_data["long_bonds"]
        bond_mom = bonds.pct_change(lookback)
        bond_score = ((bond_mom - (-0.10)) / (0.05 - (-0.10))).clip(0, 1) * 100
        scores["bond_momentum"] = bond_score

    # 5. DXY (15%)  DXY muy fuerte suele ser negativo para activos de riesgo
    if "dxy" in macro_data:
        dxy = macro_data["dxy"]
        dxy_mom = dxy.pct_change(lookback)
        dxy_score = ((-dxy_mom - (-0.05)) / (0.05 - (-0.05))).clip(0, 1) * 100
        scores["dxy"] = dxy_score

    if scores.empty:
        logger.warning("Sin datos suficientes para calcular macro score")
        return pd.Series(dtype=float)

    weights = {
        "yield_curve": 0.30,
        "vix_level": 0.25,
        "vix_trend": 0.15,
        "bond_momentum": 0.15,
        "credit_spread": 0.15,
    }

    composite = pd.Series(0.0, index=scores.index)
    total_weight = 0.0
    for col, w in weights.items():
        if col in scores.columns:
            composite += scores[col].fillna(50) * w
            total_weight += w

    if total_weight > 0:
        composite = composite / total_weight

    composite.name = "macro_score"
    logger.info(f"Macro score calculado: último valor = {composite.dropna().iloc[-1]:.1f}/100")
    return composite.dropna()


def get_macro_context(macro_data: Dict[str, pd.Series]) -> Dict:
    """
    Retorna el contexto macro actual como diccionario para reporting.
    """
    ctx = {}

    if "yield_10y" in macro_data:
        ctx["yield_10y"] = round(float(macro_data["yield_10y"].iloc[-1]), 2)
    if "yield_3m" in macro_data:
        ctx["yield_3m"] = round(float(macro_data["yield_3m"].iloc[-1]), 2)
    if "yield_curve_spread" in macro_data:
        spread = float(macro_data["yield_curve_spread"].iloc[-1])
        ctx["yield_curve_spread"] = round(spread, 2)
        ctx["yield_curve_status"] = "NORMAL" if spread > 0 else "INVERTIDA"
    if "vix" in macro_data:
        vix = float(macro_data["vix"].iloc[-1])
        ctx["vix"] = round(vix, 1)
        ctx["vix_regime"] = (
            "BAJA" if vix < 15 else
            "NORMAL" if vix < 20 else
            "ELEVADA" if vix < 30 else "CRISIS"
        )

    return ctx
