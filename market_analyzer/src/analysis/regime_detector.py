"""
Detector de régimen de mercado.
Combina reglas cuantitativas con Hidden Markov Model (HMM) para
clasificar el mercado en: BULL_TREND / RANGING / BEAR_STRESS.
"""
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from src.logger import get_logger
from src.config_loader import get_params

logger = get_logger(__name__)


def detect_regime_rules(
    df: pd.DataFrame,
    vix_series: Optional[pd.Series] = None,
) -> pd.Series:
    """
    Detección de régimen basada en reglas cuantitativas.

    Lógica:
    - BULL_TREND: ADX > 25 AND Close > SMA_50 AND Close > SMA_200 AND (VIX < 20 si disponible)
    - BEAR_STRESS: ADX > 20 AND Close < SMA_50 OR (VIX > 30 si disponible)
    - RANGING: todo lo demás

    Args:
        df: DataFrame con indicadores técnicos calculados.
        vix_series: Serie del VIX alineada con df.index.

    Returns:
        Serie con etiquetas de régimen.
    """
    params = get_params()
    adx_thresh = params["technical"]["adx"]["trending_threshold"]
    vix_crisis = params["regime"]["vix_thresholds"]["crisis"]
    vix_normal = params["regime"]["vix_thresholds"]["normal"]

    required = ["ADX", "Close", "SMA_50", "SMA_200"]
    for col in required:
        if col not in df.columns:
            logger.warning(f"Columna {col} faltante para detección de régimen")
            return pd.Series("RANGING", index=df.index)

    regime = pd.Series("RANGING", index=df.index)

    # Condiciones base
    trending = df["ADX"] > adx_thresh
    above_50 = df["Close"] > df["SMA_50"]
    above_200 = df["Close"] > df["SMA_200"]
    below_50 = df["Close"] < df["SMA_50"]

    # BULL_TREND
    bull_cond = trending & above_50 & above_200
    if vix_series is not None:
        vix_aligned = vix_series.reindex(df.index).ffill()
        bull_cond = bull_cond & (vix_aligned < vix_normal + 5)

    # BEAR_STRESS
    bear_cond = (trending & below_50) | (df["ADX"] > adx_thresh - 5)
    bear_close = df["Close"] < df["SMA_200"]
    bear_cond = bear_cond & bear_close

    if vix_series is not None:
        vix_aligned = vix_series.reindex(df.index).ffill()
        bear_cond = bear_cond | (vix_aligned > vix_crisis)

    regime[bull_cond] = "BULL_TREND"
    regime[bear_cond & ~bull_cond] = "BEAR_STRESS"

    counts = regime.value_counts()
    logger.info(f"Régimen detectado: {dict(counts)}")
    return regime


def detect_regime_hmm(
    returns: pd.Series,
    vix_series: Optional[pd.Series] = None,
    n_states: int = 3,
) -> Tuple[pd.Series, object]:
    """
    Detección de régimen con Hidden Markov Model.
    Estados: 0=BULL, 1=RANGING, 2=BEAR_STRESS (asignados por volatilidad media).

    Args:
        returns: Serie de retornos diarios.
        vix_series: VIX para features adicionales.
        n_states: Número de estados del HMM.

    Returns:
        (Serie de regímenes, modelo HMM entrenado)
    """
    try:
        from hmmlearn.hmm import GaussianHMM
    except ImportError:
        logger.warning("hmmlearn no disponible, usando detección por reglas")
        return pd.Series("RANGING", index=returns.index), None

    # Construir features para HMM
    features = pd.DataFrame(index=returns.index)
    features["returns"] = returns.fillna(0)
    features["vol_5d"] = returns.rolling(5).std().bfill().ffill()
    features["vol_21d"] = returns.rolling(21).std().bfill().ffill()
    features["mom_10d"] = returns.rolling(10).mean().fillna(0)

    if vix_series is not None:
        vix_aligned = vix_series.reindex(returns.index).ffill().bfill()
        features["vix"] = vix_aligned / 100  # normalizar

    features = features.dropna()
    X = features.values

    try:
        model = GaussianHMM(
            n_components=n_states,
            covariance_type="full",
            n_iter=200,
            random_state=42,
        )
        model.fit(X)
        states = model.predict(X)

        # Mapear estados: el de mayor volatilidad = BEAR, menor = BULL
        state_vols = {}
        for s in range(n_states):
            mask = states == s
            if mask.sum() > 0:
                state_vols[s] = features.loc[features.index[mask], "vol_21d"].mean()

        sorted_states = sorted(state_vols.keys(), key=lambda x: state_vols[x])
        label_map = {
            sorted_states[0]: "BULL_TREND",
            sorted_states[-1]: "BEAR_STRESS",
        }
        if n_states == 3:
            label_map[sorted_states[1]] = "RANGING"

        regime_labels = pd.Series(
            [label_map.get(s, "RANGING") for s in states],
            index=features.index,
        )
        # Rellenar fechas faltantes
        regime_full = regime_labels.reindex(returns.index).fillna("RANGING")
        logger.info(f"HMM entrenado: {dict(regime_full.value_counts())}")
        return regime_full, model

    except Exception as e:
        logger.error(f"Error entrenando HMM: {e}")
        return pd.Series("RANGING", index=returns.index), None


def get_current_regime(
    df_with_indicators: pd.DataFrame,
    vix_series: Optional[pd.Series] = None,
) -> Dict:
    """
    Retorna el régimen actual con métricas de contexto.

    Returns:
        Dict con: regime, adx, vix, description, color.
    """
    regime_series = detect_regime_rules(df_with_indicators, vix_series)
    current = regime_series.iloc[-1] if len(regime_series) > 0 else "RANGING"

    regime_info = {
        "BULL_TREND": {
            "description": "Tendencia alcista clara  ADX fuerte, precio sobre medias",
            "color": "#2ecc71",
            "emoji": "[ALCISTA]",
            "bias": "ALCISTA",
        },
        "RANGING": {
            "description": "Mercado lateral  sin dirección clara, esperar confirmación",
            "color": "#f39c12",
            "emoji": "[NEUTRAL]",
            "bias": "NEUTRAL",
        },
        "BEAR_STRESS": {
            "description": "Estrés bajista  volatilidad elevada, precio bajo medias clave",
            "color": "#e74c3c",
            "emoji": "[BAJISTA]",
            "bias": "BAJISTA",
        },
    }

    info = regime_info.get(current, regime_info["RANGING"]).copy()
    info["regime"] = current
    info["regime_series"] = regime_series

    # Añadir métricas actuales
    if "ADX" in df_with_indicators.columns:
        info["adx"] = round(float(df_with_indicators["ADX"].iloc[-1]), 1)
    if vix_series is not None and len(vix_series) > 0:
        info["vix"] = round(float(vix_series.iloc[-1]), 1)

    return info
