"""
Cálculo de indicadores técnicos.
Implementación propia sin dependencias externas problemáticas.
Todos los indicadores devuelven DataFrames con columnas tipadas.
"""
from typing import Dict, Optional

import numpy as np
import pandas as pd

from src.logger import get_logger
from src.config_loader import get_params

logger = get_logger(__name__)


# ---------------------------------------------
# INDICADORES BASE
# ---------------------------------------------

def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """RSI de Wilder."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs = avg_gain / (avg_loss + 1e-10)
    return (100 - 100 / (1 + rs)).rename("RSI")


def macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> pd.DataFrame:
    """MACD, línea de señal e histograma."""
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return pd.DataFrame({
        "MACD": macd_line,
        "MACD_signal": signal_line,
        "MACD_hist": histogram,
    })


def bollinger_bands(close: pd.Series, period: int = 20, std: float = 2.0) -> pd.DataFrame:
    """Bandas de Bollinger + %B + BB Width."""
    sma = close.rolling(period).mean()
    std_dev = close.rolling(period).std()
    upper = sma + std * std_dev
    lower = sma - std * std_dev
    width = (upper - lower) / (sma + 1e-10)
    pct_b = (close - lower) / (upper - lower + 1e-10)
    return pd.DataFrame({
        "BB_upper": upper,
        "BB_middle": sma,
        "BB_lower": lower,
        "BB_width": width,
        "BB_pct_b": pct_b,
    })


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Average True Range."""
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(com=period - 1, min_periods=period).mean().rename("ATR")


def adx(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.DataFrame:
    """ADX + DI+ + DI- para medir fuerza y dirección de tendencia."""
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs(),
    ], axis=1).max(axis=1)

    atr_s = tr.ewm(com=period - 1, min_periods=period).mean()
    plus_di = 100 * pd.Series(plus_dm, index=close.index).ewm(
        com=period - 1, min_periods=period).mean() / (atr_s + 1e-10)
    minus_di = 100 * pd.Series(minus_dm, index=close.index).ewm(
        com=period - 1, min_periods=period).mean() / (atr_s + 1e-10)

    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-10)
    adx_val = dx.ewm(com=period - 1, min_periods=period).mean()

    return pd.DataFrame({
        "ADX": adx_val,
        "DI_plus": plus_di,
        "DI_minus": minus_di,
    })


def stochastic(
    high: pd.Series, low: pd.Series, close: pd.Series,
    k_period: int = 14, d_period: int = 3
) -> pd.DataFrame:
    """Oscilador estocástico %K y %D."""
    lowest_low = low.rolling(k_period).min()
    highest_high = high.rolling(k_period).max()
    k = 100 * (close - lowest_low) / (highest_high - lowest_low + 1e-10)
    d = k.rolling(d_period).mean()
    return pd.DataFrame({"STOCH_K": k, "STOCH_D": d})


def sma(close: pd.Series, period: int) -> pd.Series:
    return close.rolling(period).mean().rename(f"SMA_{period}")


def ema(close: pd.Series, period: int) -> pd.Series:
    return close.ewm(span=period, adjust=False).mean().rename(f"EMA_{period}")


def volume_ratio(volume: pd.Series, period: int = 20) -> pd.Series:
    """Ratio volumen actual vs media móvil."""
    return (volume / volume.rolling(period).mean()).rename("Vol_ratio")


# ---------------------------------------------
# FUNCIÓN PRINCIPAL: calcula todos los indicadores
# ---------------------------------------------

def compute_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calcula todos los indicadores técnicos para un activo.

    Args:
        df: DataFrame con columnas Open, High, Low, Close, Volume.

    Returns:
        DataFrame original con todos los indicadores añadidos.
    """
    p = get_params()["technical"]
    result = df.copy()

    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    volume = df["Volume"] if "Volume" in df.columns else None

    # RSI
    result["RSI"] = rsi(close, p["rsi"]["period"])

    # MACD
    macd_df = macd(close, p["macd"]["fast"], p["macd"]["slow"], p["macd"]["signal"])
    result = pd.concat([result, macd_df], axis=1)

    # Bollinger Bands
    bb_df = bollinger_bands(close, p["bollinger"]["period"], p["bollinger"]["std_dev"])
    result = pd.concat([result, bb_df], axis=1)

    # ATR
    result["ATR"] = atr(high, low, close, p["atr"]["period"])

    # ADX
    adx_df = adx(high, low, close, p["adx"]["period"])
    result = pd.concat([result, adx_df], axis=1)

    # Stochastic
    stoch_df = stochastic(high, low, close,
                          p["stochastic"]["k_period"], p["stochastic"]["d_period"])
    result = pd.concat([result, stoch_df], axis=1)

    # Moving Averages
    result["SMA_20"] = sma(close, p["sma"]["short"])
    result["SMA_50"] = sma(close, p["sma"]["medium"])
    result["SMA_200"] = sma(close, p["sma"]["long"])
    result["EMA_9"] = ema(close, p["ema"]["short"])
    result["EMA_21"] = ema(close, p["ema"]["medium"])

    # Returns
    result["Return_1d"] = close.pct_change(1)
    result["Return_5d"] = close.pct_change(5)
    result["Return_20d"] = close.pct_change(20)
    result["Return_60d"] = close.pct_change(60)

    # Volatilidad realizada (21 días)
    result["Vol_21d"] = result["Return_1d"].rolling(21).std() * np.sqrt(252)

    # Volume ratio
    if volume is not None:
        result["Vol_ratio"] = volume_ratio(volume, p["volume"]["avg_period"])

    # Posición en rango histórico (percentil 52 semanas)
    result["Price_percentile_52w"] = (
        close.rolling(252).rank(pct=True) * 100
    )

    logger.debug(f"Indicadores calculados: {len(result.columns)} columnas")
    return result


def detect_divergences(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detecta divergencias entre precio e indicadores.
    Divergencia alcista: precio hace mínimo más bajo, RSI hace mínimo más alto.
    Divergencia bajista: precio hace máximo más alto, RSI hace máximo más bajo.

    Returns:
        DataFrame con columnas 'bull_divergence' y 'bear_divergence'.
    """
    result = df.copy()
    result["bull_divergence"] = False
    result["bear_divergence"] = False

    if "RSI" not in df.columns or len(df) < 20:
        return result

    close = df["Close"]
    rsi_s = df["RSI"]
    window = 10

    for i in range(window, len(df)):
        # Ventana de análisis
        price_window = close.iloc[i - window:i + 1]
        rsi_window = rsi_s.iloc[i - window:i + 1]

        # Divergencia alcista
        if (price_window.iloc[-1] <= price_window.min() and
                rsi_window.iloc[-1] > rsi_window.min() and
                rsi_window.iloc[-1] < 45):
            result.iloc[i, result.columns.get_loc("bull_divergence")] = True

        # Divergencia bajista
        if (price_window.iloc[-1] >= price_window.max() and
                rsi_window.iloc[-1] < rsi_window.max() and
                rsi_window.iloc[-1] > 55):
            result.iloc[i, result.columns.get_loc("bear_divergence")] = True

    return result
