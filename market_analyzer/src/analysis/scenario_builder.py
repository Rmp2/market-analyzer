"""
Constructor de escenarios de mercado.
Define Bull / Base / Bear con condiciones cuantitativas y probabilidades bayesianas.
"""
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from src.logger import get_logger
from src.config_loader import get_params

logger = get_logger(__name__)


def build_scenarios(
    macro_score: float,
    avg_tech_score: float,
    vix: Optional[float],
    regime: str,
    yield_curve_spread: Optional[float] = None,
) -> List[Dict]:
    """
    Genera los 3 escenarios de mercado con probabilidades actualizadas.

    La probabilidad base de cada escenario se ajusta según:
    - macro_score (0-100): condiciones macroeconómicas
    - avg_tech_score (0-100): señales técnicas agregadas del universo
    - vix: nivel de volatilidad implícita
    - regime: régimen de mercado detectado
    - yield_curve_spread: spread 10y-3m (positivo = normal, negativo = invertida)

    Returns:
        Lista de escenarios ordenados por probabilidad descendente.
    """
    params = get_params()
    scenario_cfg = params["scenarios"]

    # Probabilidades base
    p_bull = scenario_cfg["bull"]["base_probability"]
    p_base = scenario_cfg["base"]["base_probability"]
    p_bear = scenario_cfg["bear"]["base_probability"]

    #  Ajuste por macro_score 
    if macro_score > 65:
        p_bull += 0.12
        p_bear -= 0.08
    elif macro_score > 50:
        p_bull += 0.05
    elif macro_score < 35:
        p_bear += 0.15
        p_bull -= 0.10
    elif macro_score < 50:
        p_bear += 0.05

    #  Ajuste por señales técnicas 
    if avg_tech_score > 65:
        p_bull += 0.08
        p_bear -= 0.05
    elif avg_tech_score < 35:
        p_bear += 0.10
        p_bull -= 0.07

    #  Ajuste por VIX 
    if vix is not None:
        if vix < 15:
            p_bull += 0.05
        elif vix > 30:
            p_bear += 0.15
            p_bull -= 0.10
            p_base -= 0.05
        elif vix > 20:
            p_bear += 0.05

    #  Ajuste por régimen 
    if regime == "BULL_TREND":
        p_bull += 0.08
        p_bear -= 0.05
    elif regime == "BEAR_STRESS":
        p_bear += 0.12
        p_bull -= 0.08
    elif regime == "RANGING":
        p_base += 0.05

    #  Ajuste por curva de tipos 
    if yield_curve_spread is not None:
        if yield_curve_spread < -0.3:  # curva invertida
            p_bear += 0.08
            p_bull -= 0.05
            logger.info(f"Curva invertida ({yield_curve_spread:.2f}%): ajustando probabilidades")
        elif yield_curve_spread > 1.0:  # curva muy empinada
            p_bull += 0.03

    #  Normalizar para que sumen 1 
    total = p_bull + p_base + p_bear
    p_bull = max(0.05, p_bull / total)
    p_base = max(0.05, p_base / total)
    p_bear = max(0.05, p_bear / total)
    # Renormalizar tras clip
    total = p_bull + p_base + p_bear
    p_bull /= total
    p_base /= total
    p_bear /= total

    #  Definir condiciones de cada escenario 
    scenarios = [
        {
            "name": "Escenario Alcista",
            "id": "bull",
            "emoji": "[ALCISTA]",
            "probability": round(p_bull, 3),
            "probability_pct": f"{p_bull*100:.0f}%",
            "color": "#2ecc71",
            "bias": "ALCISTA",
            "description": (
                "El mercado retoma la tendencia alcista sostenida. "
                "Los catalizadores incluyen política monetaria acomodaticia, "
                "datos de crecimiento sólidos y rotación hacia activos de riesgo."
            ),
            "conditions_met": _check_bull_conditions(macro_score, avg_tech_score, vix, regime),
            "key_triggers": [
                "Inflación convergiendo hacia objetivo del banco central",
                "Datos de empleo sólidos y consumo resiliente",
                "Expansión de márgenes empresariales",
                "VIX manteniéndose por debajo de 18",
            ],
            "invalidation": [
                "VIX supera 28 de forma sostenida",
                "Macro score cae por debajo de 40",
                "Ruptura de SMA200 del S&P 500",
            ],
            "asset_implication": {
                "equities": "OVERWEIGHT  favorece growth y small caps",
                "bonds": "UNDERWEIGHT  yields al alza en tramo largo",
                "commodities": "NEUTRAL a OVERWEIGHT  oro como cobertura",
                "fx": "USD neutro, divisas emergentes podrían apreciarse",
            },
        },
        {
            "name": "Escenario Base / Lateral",
            "id": "base",
            "emoji": "[NEUTRAL]",
            "probability": round(p_base, 3),
            "probability_pct": f"{p_base*100:.0f}%",
            "color": "#f39c12",
            "bias": "NEUTRAL",
            "description": (
                "Mercado lateral con alta dispersión sectorial. "
                "Sin catalizador claro para ruptura sostenida en ninguna dirección. "
                "Estrategias de rango y selección de activos individuales son preferidas."
            ),
            "conditions_met": _check_base_conditions(macro_score, avg_tech_score, vix, regime),
            "key_triggers": [
                "Política monetaria en pausa  expectativas de tipos estabilizadas",
                "Crecimiento moderado sin aceleración ni deterioro claro",
                "Resultados empresariales en línea con expectativas",
            ],
            "invalidation": [
                "Ruptura decisiva del rango con volumen superior a la media",
                "Cambio de política monetaria inesperado",
                "Shock externo (geopolítico, crisis financiera)",
            ],
            "asset_implication": {
                "equities": "NEUTRAL  favorecer value y dividend yield",
                "bonds": "NEUTRAL a OVERWEIGHT  carry atractivo en duración media",
                "commodities": "NEUTRAL  oro como refugio en alta volatilidad",
                "fx": "USD estable, posicionamiento selectivo",
            },
        },
        {
            "name": "Escenario Bajista",
            "id": "bear",
            "emoji": "[BAJISTA]",
            "probability": round(p_bear, 3),
            "probability_pct": f"{p_bear*100:.0f}%",
            "color": "#e74c3c",
            "bias": "BAJISTA",
            "description": (
                "Deterioro de condiciones macro y financieras. "
                "Aversión al riesgo en aumento, flight-to-quality. "
                "Preservación de capital es la prioridad sobre generación de rendimiento."
            ),
            "conditions_met": _check_bear_conditions(macro_score, avg_tech_score, vix, regime),
            "key_triggers": [
                "Banco central más hawkish de lo esperado",
                "Deterioro de indicadores adelantados (PMIs, curva de tipos)",
                "Restricción de crédito o crisis de liquidez",
                "VIX por encima de 30 sostenidamente",
            ],
            "invalidation": [
                "Pivote de política monetaria hacia acomodaticia",
                "Macro score supera 55 de forma sostenida",
                "Precio del S&P 500 recupera SMA200 con volumen",
            ],
            "asset_implication": {
                "equities": "UNDERWEIGHT  reducir exposición, cubrir con puts",
                "bonds": "OVERWEIGHT  duración larga como refugio (TLT)",
                "commodities": "OVERWEIGHT en oro  refugio clásico",
                "fx": "OVERWEIGHT USD  flight to safety",
            },
        },
    ]

    # Ordenar por probabilidad descendente
    scenarios.sort(key=lambda x: x["probability"], reverse=True)

    logger.info(
        f"Escenarios: Bull={p_bull*100:.0f}% | Base={p_base*100:.0f}% | Bear={p_bear*100:.0f}%"
    )
    return scenarios


def _check_bull_conditions(macro: float, tech: float, vix: Optional[float], regime: str) -> List[Dict]:
    conditions = [
        {"condition": "Macro score > 60", "met": macro > 60, "value": f"{macro:.0f}"},
        {"condition": "Tech score > 60", "met": tech > 60, "value": f"{tech:.0f}"},
        {"condition": "Régimen alcista", "met": regime == "BULL_TREND", "value": regime},
    ]
    if vix is not None:
        conditions.append({"condition": "VIX < 20", "met": vix < 20, "value": f"{vix:.1f}"})
    return conditions


def _check_base_conditions(macro: float, tech: float, vix: Optional[float], regime: str) -> List[Dict]:
    conditions = [
        {"condition": "Macro score 40-65", "met": 40 <= macro <= 65, "value": f"{macro:.0f}"},
        {"condition": "Tech score 40-65", "met": 40 <= tech <= 65, "value": f"{tech:.0f}"},
        {"condition": "Régimen lateral", "met": regime == "RANGING", "value": regime},
    ]
    return conditions


def _check_bear_conditions(macro: float, tech: float, vix: Optional[float], regime: str) -> List[Dict]:
    conditions = [
        {"condition": "Macro score < 45", "met": macro < 45, "value": f"{macro:.0f}"},
        {"condition": "Tech score < 45", "met": tech < 45, "value": f"{tech:.0f}"},
        {"condition": "Régimen bajista", "met": regime == "BEAR_STRESS", "value": regime},
    ]
    if vix is not None:
        conditions.append({"condition": "VIX > 22", "met": vix > 22, "value": f"{vix:.1f}"})
    return conditions
