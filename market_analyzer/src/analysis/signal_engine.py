"""
signal_engine.py v2 - Motor de senales mejorado.

Cambios respecto a v1:
- Scoring por componentes normalizados (cada uno 0-100, luego se pondera)
- Elimina Stochastic (redundante con RSI)
- Elimina EMAs cortas (redundante con SMAs)
- Añade filtro de regimen: no genera LONG en BEAR_STRESS
- Señales mas conservadoras: umbral LONG sube de 55 a 60
- Añade nivel de confianza estadistico basado en concordancia de señales
"""
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from src.logger import get_logger
from src.config_loader import get_params

logger = get_logger(__name__)

SIGNAL_LABELS = {
    "STRONG_LONG":  "^^ FUERTE COMPRA",
    "LONG":         "^  COMPRA",
    "NEUTRAL":      "-  NEUTRAL",
    "SHORT":        "v  VENTA",
    "STRONG_SHORT": "vv FUERTE VENTA",
}


def _normalize(value: float, low: float, high: float) -> float:
    """Normaliza un valor al rango 0-100."""
    if high == low:
        return 50.0
    return float(np.clip((value - low) / (high - low) * 100, 0, 100))


def _score_trend(df: pd.DataFrame) -> Tuple[float, List[str]]:
    """
    Evalua tendencia: 0=bajista fuerte, 50=neutral, 100=alcista fuerte.
    Componentes: posicion vs SMA200, posicion vs SMA50, ADX+DI.
    """
    scores = []
    notes = []
    close = float(df["Close"].iloc[-1])

    if "SMA_200" in df.columns:
        sma200 = float(df["SMA_200"].iloc[-1])
        if not np.isnan(sma200) and sma200 > 0:
            pct = (close - sma200) / sma200 * 100
            # -10% o menos = 0, +10% o mas = 100
            s = _normalize(pct, -10, 10)
            scores.append(s)
            if pct > 2:
                notes.append(f"Sobre SMA200 (+{pct:.1f}%)")
            elif pct < -2:
                notes.append(f"Bajo SMA200 ({pct:.1f}%)")

    if "SMA_50" in df.columns:
        sma50 = float(df["SMA_50"].iloc[-1])
        if not np.isnan(sma50) and sma50 > 0:
            pct = (close - sma50) / sma50 * 100
            s = _normalize(pct, -8, 8)
            scores.append(s)

    if "ADX" in df.columns and "DI_plus" in df.columns and "DI_minus" in df.columns:
        adx = float(df["ADX"].iloc[-1])
        di_plus = float(df["DI_plus"].iloc[-1])
        di_minus = float(df["DI_minus"].iloc[-1])
        if not any(np.isnan(x) for x in [adx, di_plus, di_minus]):
            # ADX fuerza de tendencia, DI direccion
            direction = 1 if di_plus > di_minus else -1
            adx_contribution = _normalize(adx * direction, -50, 50)
            scores.append(adx_contribution)
            if adx > 25 and di_plus > di_minus:
                notes.append(f"ADX={adx:.0f} tendencia alcista")
            elif adx > 25:
                notes.append(f"ADX={adx:.0f} tendencia bajista")

    if not scores:
        return 50.0, notes
    return float(np.mean(scores)), notes


def _score_momentum(df: pd.DataFrame) -> Tuple[float, List[str]]:
    """
    Evalua momentum: RSI + MACD.
    Elimina Stochastic (redundante con RSI).
    """
    scores = []
    notes = []

    if "RSI" in df.columns:
        rsi = float(df["RSI"].iloc[-1])
        if not np.isnan(rsi):
            # RSI < 30 = muy bullish (sobreventa), RSI > 70 = muy bearish (sobrecompra)
            # Zona optima de compra: 35-55 con momentum positivo
            if rsi < 28:
                s = 82.0
                notes.append(f"RSI={rsi:.0f} sobreventa extrema")
            elif rsi < 40:
                s = 68.0
                notes.append(f"RSI={rsi:.0f} zona recuperacion")
            elif rsi < 50:
                s = 58.0
                notes.append(f"RSI={rsi:.0f} momentum recuperando")
            elif rsi < 65:
                s = 62.0  # RSI 50-65 en tendencia alcista es POSITIVO
                notes.append(f"RSI={rsi:.0f} momentum alcista sano")
            elif rsi < 72:
                s = 50.0  # Zona de atencion pero no venta
            else:
                s = 25.0
                notes.append(f"RSI={rsi:.0f} sobrecompra - reducir")
            scores.append(s)

    if "MACD_hist" in df.columns and "MACD" in df.columns:
        hist = float(df["MACD_hist"].iloc[-1])
        hist_prev = float(df["MACD_hist"].iloc[-3]) if len(df) > 3 else hist
        macd_line = float(df["MACD"].iloc[-1])
        # Usar MACD line para tendencia + histograma para momentum
        if not np.isnan(hist):
            if hist > 0 and hist > hist_prev:
                scores.append(72.0)
                notes.append("MACD positivo y acelerando")
            elif hist > 0:
                scores.append(63.0)
                notes.append("MACD positivo")
            elif hist < 0 and hist > hist_prev:
                # Histograma negativo pero MEJORANDO = bull divergence
                scores.append(55.0)
                notes.append("MACD negativo pero mejorando - posible cruce")
            elif hist < 0 and macd_line > 0:
                # MACD line positiva pero histograma negativo = consolidacion
                scores.append(48.0)
            elif hist < 0 and hist < hist_prev:
                scores.append(28.0)
                notes.append("MACD negativo y cayendo")
            else:
                scores.append(38.0)

    if not scores:
        return 50.0, notes
    return float(np.mean(scores)), notes


def _score_volatility(df: pd.DataFrame) -> Tuple[float, List[str]]:
    """Evalua regimen de volatilidad: BB posicion + squeeze."""
    scores = []
    notes = []

    if "BB_pct_b" in df.columns:
        pct_b = float(df["BB_pct_b"].iloc[-1])
        if not np.isnan(pct_b):
            # En tendencia alcista, precio arriba en BB es NORMAL
            # Solo penalizar cuando esta FUERA de las bandas (sobreextendido)
            if pct_b > 1.1:
                s = 30.0
                notes.append("Precio fuera banda superior - sobreextendido")
            elif pct_b > 0.85:
                s = 45.0  # Ligeramente cauteloso pero no bajista
            elif pct_b < 0.0:
                s = 75.0
                notes.append("Precio bajo banda inferior - zona de rebote")
            elif pct_b < 0.2:
                s = 65.0
            else:
                s = 52.0  # Zona media - neutral
            scores.append(s)

    if "BB_width" in df.columns:
        width = float(df["BB_width"].iloc[-1])
        width_ma = df["BB_width"].rolling(50).mean().iloc[-1]
        if not np.isnan(width) and not np.isnan(width_ma) and width_ma > 0:
            # Squeeze (width bajo vs media) = potencial expansion = oportunidad
            ratio = width / width_ma
            if ratio < 0.6:
                scores.append(70.0)
                notes.append("Squeeze BB - expansion inminente")
            elif ratio > 1.5:
                scores.append(35.0)
                notes.append("Volatilidad elevada")
            else:
                scores.append(50.0)

    if not scores:
        return 50.0, notes
    return float(np.mean(scores)), notes


def _score_volume(df: pd.DataFrame) -> Tuple[float, List[str]]:
    """Evalua confirmacion de volumen."""
    notes = []
    if "Vol_ratio" not in df.columns:
        return 50.0, ["Sin datos de volumen"]

    vol_ratio = float(df["Vol_ratio"].iloc[-5:].mean()) if len(df) >= 5 else float(df["Vol_ratio"].iloc[-1])
    ret_1d = float(df["Return_1d"].iloc[-1]) if "Return_1d" in df.columns else 0

    if not np.isnan(vol_ratio):
        if vol_ratio > 1.5 and ret_1d > 0:
            notes.append(f"Volumen {vol_ratio:.1f}x - confirmacion alcista")
            return 75.0, notes
        elif vol_ratio > 1.5 and ret_1d < 0:
            notes.append(f"Volumen {vol_ratio:.1f}x - distribucion bajista")
            return 25.0, notes
        elif vol_ratio < 0.6:
            notes.append("Volumen bajo - poca conviccion")
            return 45.0, notes

    return 50.0, notes


def generate_signal(
    df: pd.DataFrame,
    macro_score: Optional[float] = None,
    ticker: str = "",
    regime: str = "RANGING",
) -> Dict:
    """
    Genera senal de inversion para un activo.
    
    Mejoras v2:
    - Cada componente contribuye 0-100, luego se pondera
    - Filtro de regimen: en BEAR_STRESS solo SHORT o NEUTRAL
    - Umbral de LONG mas conservador (60 vs 55)
    - Concordancia de componentes como medida de confianza
    """
    params = get_params()
    weights = params["signals"]["weights"]

    if len(df) < 50:
        return {"signal": "NEUTRAL", "score": 50, "ticker": ticker,
                "error": "Datos insuficientes (min 50 dias)"}

    trend_s,  trend_n  = _score_trend(df)
    mom_s,    mom_n    = _score_momentum(df)
    vol_s,    vol_n    = _score_volatility(df)
    volume_s, volume_n = _score_volume(df)

    # Score tecnico ponderado
    tech_components = [
        (trend_s,  weights["trend"]),
        (mom_s,    weights["momentum"]),
        (vol_s,    weights["volatility"]),
        (volume_s, weights["volume"]),
    ]
    tech_total_w = sum(w for _, w in tech_components)
    tech_score = sum(s * w for s, w in tech_components) / tech_total_w

    # Incorporar macro
    if macro_score is not None:
        total_w = tech_total_w + weights["macro"]
        composite = (tech_score * tech_total_w + macro_score * weights["macro"]) / total_w
    else:
        composite = tech_score

    composite = float(np.clip(composite, 0, 100))

    # Concordancia: % de componentes en la misma direccion
    component_scores = [trend_s, mom_s, vol_s, volume_s]
    if macro_score is not None:
        component_scores.append(macro_score)
    bullish_count = sum(1 for s in component_scores if s > 55)
    bearish_count = sum(1 for s in component_scores if s < 45)
    concordance = max(bullish_count, bearish_count) / len(component_scores)

    # Ajuste por concordancia: penalizar señales con señales mixtas
    if concordance < 0.6:
        composite = 50 + (composite - 50) * 0.7  # Empujar hacia neutral

    # Filtro de regimen - CRITICO
    if regime == "BEAR_STRESS" and composite > 55:
        composite = min(composite, 52)  # Cap en mercados bajistas

    # Determinar senal con umbrales conservadores
    if composite >= 70:
        signal = "STRONG_LONG"
    elif composite >= 60:
        signal = "LONG"
    elif composite <= 30:
        signal = "STRONG_SHORT"
    elif composite <= 40:
        signal = "SHORT"
    else:
        signal = "NEUTRAL"

    # Niveles de precio basados en ATR
    close = float(df["Close"].iloc[-1])
    atr_val = float(df["ATR"].iloc[-1]) if "ATR" in df.columns else close * 0.015

    # Stop basado en 2x ATR (profesional, no porcentaje fijo)
    if signal in ["LONG", "STRONG_LONG"]:
        stop_loss = round(close - 2.0 * atr_val, 2)
        target    = round(close + 3.0 * atr_val, 2)  # R:R 1.5:1 minimo
    elif signal in ["SHORT", "STRONG_SHORT"]:
        stop_loss = round(close + 2.0 * atr_val, 2)
        target    = round(close - 3.0 * atr_val, 2)
    else:
        stop_loss = round(close - 1.5 * atr_val, 2)
        target    = round(close + 3.0 * atr_val, 2)

    risk_amount = abs(close - stop_loss)
    reward_amount = abs(target - close)
    rr = round(reward_amount / (risk_amount + 1e-8), 2)

    result = {
        "ticker": ticker,
        "signal": signal,
        "signal_label": SIGNAL_LABELS.get(signal, signal),
        "score": round(composite, 1),
        "tech_score": round(tech_score, 1),
        "macro_score": round(macro_score, 1) if macro_score else None,
        "concordance_pct": round(concordance * 100, 0),
        "regime_filter_applied": regime == "BEAR_STRESS",
        "components": {
            "trend":     round(trend_s, 1),
            "momentum":  round(mom_s, 1),
            "volatility": round(vol_s, 1),
            "volume":    round(volume_s, 1),
        },
        "price": {
            "current":    round(close, 2),
            "entry":      round(close, 2),
            "stop_loss":  stop_loss,
            "target":     target,
            "risk_reward": rr,
            "atr":        round(atr_val, 2),
            "risk_pct":   round(risk_amount / close * 100, 1),
            "reward_pct": round(reward_amount / close * 100, 1),
        },
        "notes": {
            "trend":    "; ".join(trend_n),
            "momentum": "; ".join(mom_n),
            "volatility": "; ".join(vol_n),
            "volume":   "; ".join(volume_n),
        },
        "as_of": str(df.index[-1].date()) if hasattr(df.index[-1], "date") else str(df.index[-1]),
    }

    logger.info(f"{ticker}: {signal} | Score={composite:.0f} | "
                f"Concordancia={concordance*100:.0f}% | P=${close:.2f} | Stop=${stop_loss} | TP=${target}")
    return result


def generate_signals_batch(
    price_data: Dict,
    indicators_data: Dict,
    macro_score: Optional[pd.Series] = None,
    regime: str = "RANGING",
) -> List[Dict]:
    """Genera señales para todos los activos con filtro de regimen."""
    signals = []
    for ticker, df_ind in indicators_data.items():
        try:
            current_macro = None
            if macro_score is not None and len(macro_score) > 0:
                aligned = macro_score.reindex(df_ind.index).ffill()
                if not aligned.empty:
                    current_macro = float(aligned.iloc[-1])

            signal = generate_signal(df_ind, current_macro, ticker, regime)
            signals.append(signal)
        except Exception as e:
            logger.error(f"Error generando senal para {ticker}: {e}")

    order = {"STRONG_LONG": 0, "STRONG_SHORT": 1, "LONG": 2, "SHORT": 3, "NEUTRAL": 4}
    signals.sort(key=lambda x: (order.get(x.get("signal", "NEUTRAL"), 5),
                                -abs(x.get("score", 50) - 50)))
    return signals
