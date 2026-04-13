"""
Analista de mercado con IA (Claude).

Usa la API de Anthropic para:
  1. Generar narrativa de contexto de mercado actual
  2. Analizar cada oportunidad del escáner y añadir perspectiva cualitativa
  3. Producir un resumen ejecutivo semanal
  4. Responder preguntas específicas sobre el mercado

Requiere ANTHROPIC_API_KEY en variables de entorno (o se usa modo demo).
"""
import json
import os
from datetime import datetime
from typing import Dict, List, Optional

import requests

from src.logger import get_logger

logger = get_logger(__name__)

CLAUDE_API_URL = "https://api.anthropic.com/v1/messages"
MODEL = os.environ.get("CLAUDE_MODEL", "claude-sonnet-4-20250514")


def _call_claude(prompt: str, system: str, max_tokens: int = 1000) -> Optional[str]:
    """Llama a la API de Claude. Retorna None si no está disponible."""
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        return None

    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    payload = {
        "model": MODEL,
        "max_tokens": max_tokens,
        "system": system,
        "messages": [{"role": "user", "content": prompt}],
    }

    try:
        resp = requests.post(CLAUDE_API_URL, headers=headers, json=payload, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        return data["content"][0]["text"]
    except Exception as e:
        logger.warning(f"API Claude no disponible: {e}")
        return None


def generate_market_narrative(
    macro_score: float,
    regime: str,
    vix: Optional[float],
    yield_10y: Optional[float],
    yield_curve_status: str,
    top_signals: List[Dict],
    scenarios: List[Dict],
    rotation_narrative: Dict,
) -> str:
    """
    Genera una narrativa de mercado completa usando Claude IA.
    Si la API no está disponible, genera un análisis rule-based.
    """
    system = """Eres un analista de mercados financieros senior con 20 años de experiencia.
Tu estilo es directo, preciso y accionable. Escribes en español.
Evitas las generalidades. Cada frase debe aportar información útil para un inversor.
No uses disclaimers ni advertencias legales  el usuario ya sabe que es un análisis."""

    prompt = f"""Genera un análisis de mercado breve pero completo (3-4 párrafos) basado en estos datos:

CONTEXTO MACRO:
- Score Macro: {macro_score:.0f}/100
- Régimen de mercado: {regime}
- VIX: {f"{vix:.1f}" if vix else "N/D"}
- Yield 10Y EE.UU.: {f"{yield_10y:.2f}" if yield_10y else "N/D"}%
- Curva de tipos: {yield_curve_status}

SEÑALES TÉCNICAS (top activos):
{chr(10).join([f"- {s['ticker']}: {s['signal']} (score {s['score']:.0f})" for s in top_signals[:5]])}

ESCENARIO DOMINANTE: {scenarios[0]['name'] + ' (' + scenarios[0]['probability_pct'] + ')' if scenarios else 'Sin datos'}

ROTACIÓN SECTORIAL: {rotation_narrative.get('rotation_signal', 'Sin datos')}
Sectores liderando: {', '.join(rotation_narrative.get('leading_sectors', ['N/D']))}
Sectores rezagados: {', '.join(rotation_narrative.get('lagging_sectors', ['N/D']))}

Estructura el análisis así:
1. Contexto macro actual (qué está pasando en la economía)
2. Dinámica técnica del mercado (qué dicen los gráficos)
3. Rotación y flujos (dónde va el dinero)
4. Conclusión: qué hacer esta semana (concreto y accionable)"""

    ai_response = _call_claude(prompt, system, max_tokens=800)

    if ai_response:
        return ai_response

    #  Fallback: narrativa rule-based 
    return _generate_rule_based_narrative(
        macro_score, regime, vix, yield_10y,
        yield_curve_status, top_signals, scenarios, rotation_narrative
    )


def analyze_opportunity_with_ai(opportunity: Dict, macro_context: Dict) -> str:
    """
    Añade perspectiva cualitativa a una oportunidad del escáner.
    """
    system = """Eres un analista técnico y fundamental senior. 
Escribes análisis breves (2-3 frases) de activos financieros en español.
Eres directo: explica por qué es interesante AHORA y qué debe vigilar el inversor."""

    reasons_text = "; ".join(opportunity.get("reasons", []))
    warnings_text = "; ".join(opportunity.get("warnings", []))

    prompt = f"""Analiza brevemente esta oportunidad de inversión:

Activo: {opportunity['ticker']}  {opportunity['name']} ({opportunity['sector']})
Score de oportunidad: {opportunity['score']:.0f}/100
Precio actual: ${opportunity['price']['current']}
Stop-loss: ${opportunity['price']['stop_loss']} (-{opportunity['price']['risk_pct']}%)
Target: ${opportunity['price']['target_1']} (+{opportunity['price']['reward_1_pct']}%)

Señales técnicas positivas: {reasons_text if reasons_text else 'Técnico normalizado'}
Advertencias: {warnings_text if warnings_text else 'Sin advertencias relevantes'}

RSI: {opportunity['technicals'].get('rsi', 'N/D')}
Retorno 1 mes: {opportunity['technicals'].get('ret_1m', 'N/D')}%
Retorno 3 meses: {opportunity['technicals'].get('ret_3m', 'N/D')}%

Contexto macro: Score {macro_context.get('macro_score', 50):.0f}/100, Régimen {macro_context.get('regime', 'RANGING')}

En 2-3 frases: por qué es interesante ahora y qué riesgo principal tiene?"""

    ai_response = _call_claude(prompt, system, max_tokens=200)
    if ai_response:
        return ai_response.strip()

    # Fallback rule-based
    return _generate_opportunity_narrative(opportunity)


def generate_weekly_summary(
    opportunities: List[Dict],
    rotation_data: List[Dict],
    scenarios: List[Dict],
    macro_score: float,
    regime: str,
) -> str:
    """Genera el resumen ejecutivo semanal con IA."""
    system = """Eres el estratega jefe de inversiones de un family office.
Escribes el resumen semanal de mercado en español. Estilo: Bloomberg Intelligence.
Conciso, datos específicos, conclusiones accionables."""

    top_opps = opportunities[:5]
    leading = [r for r in rotation_data if r.get("quadrant") == "LEADING"]

    prompt = f"""Genera el resumen ejecutivo semanal (máximo 150 palabras):

DATOS CLAVE:
- Macro score: {macro_score:.0f}/100 | Régimen: {regime}
- Escenario dominante: {scenarios[0]['name']} ({scenarios[0]['probability_pct']})
- Sectores liderando: {', '.join([r['sector'] for r in leading[:3]])}

TOP OPORTUNIDADES IDENTIFICADAS:
{chr(10).join([f" {o['ticker']} ({o['name']}): Score {o['score']:.0f}  {'; '.join(o['reasons'][:2])}" for o in top_opps])}

Incluye: contexto, qué hacer y qué vigilar esta semana."""

    ai_response = _call_claude(prompt, system, max_tokens=300)
    if ai_response:
        return ai_response

    # Fallback
    dominant = scenarios[0]
    leading_names = [r["sector"] for r in leading[:3]] if leading else ["Sin datos"]
    top_tickers = [o["ticker"] for o in top_opps]
    return (
        f"El mercado opera en régimen {regime} con score macro de {macro_score:.0f}/100. "
        f"El escenario dominante es {dominant['name']} con probabilidad {dominant['probability_pct']}. "
        f"Sectores con momentum positivo: {', '.join(leading_names)}. "
        f"Oportunidades técnicas destacadas: {', '.join(top_tickers)}. "
        f"Prioridad: {dominant['asset_implication'].get('equities', 'gestión activa')}."
    )


#  Generadores de narrativa rule-based (fallback sin API) 

def _generate_rule_based_narrative(
    macro_score, regime, vix, yield_10y,
    yield_curve_status, top_signals, scenarios, rotation
) -> str:
    dominant = scenarios[0] if scenarios else {}
    leading = rotation.get("leading_sectors", [])
    lagging = rotation.get("lagging_sectors", [])
    rotation_signal = rotation.get("rotation_signal", "")

    # Párrafo 1: macro
    if macro_score >= 65:
        macro_text = (
            f"El entorno macroeconómico es favorable con un score de {macro_score:.0f}/100. "
            f"La curva de tipos está {yield_curve_status.lower()}"
            + (f", el yield del bono a 10 años se sitúa en {yield_10y:.2f}%" if yield_10y else "")
            + ". Las condiciones de crédito y liquidez apoyan la toma de riesgo."
        )
    elif macro_score >= 45:
        macro_text = (
            f"El contexto macro es mixto con un score de {macro_score:.0f}/100. "
            f"La curva de tipos {yield_curve_status.lower()} sugiere cautela en duración. "
            "La selección de activos y la gestión del riesgo son prioritarias en este entorno."
        )
    else:
        macro_text = (
            f"Las condiciones macroeconómicas son adversas (score {macro_score:.0f}/100). "
            + (f"El VIX en {vix:.1f} refleja elevada incertidumbre. " if vix and vix > 20 else "")
            + "La preservación de capital debe primar sobre la búsqueda de rendimiento."
        )

    # Párrafo 2: técnico
    regime_texts = {
        "BULL_TREND": "El análisis técnico confirma tendencia alcista estructural. Los índices mantienen su precio sobre las medias de 50 y 200 sesiones con ADX en zona de tendencia fuerte.",
        "RANGING": "El mercado técnico muestra un perfil lateral. Sin ruptura clara de rangos, la estrategia de rango y la selección bottom-up generan mejores resultados que el market timing.",
        "BEAR_STRESS": "La estructura técnica es bajista. Los precios operan bajo las medias móviles clave con el ADX señalando tendencia bajista. El VIX elevado amplifica los movimientos intradía.",
    }
    tech_text = regime_texts.get(regime, "Mercado en transición de régimen.")

    # Párrafo 3: rotación
    rotation_text = f"{rotation_signal}. " if rotation_signal else ""
    if leading:
        rotation_text += f"Los sectores con mayor momentum son: {', '.join(leading[:3])}. "
    if lagging:
        rotation_text += f"Se deben evitar o reducir posiciones en: {', '.join(lagging[:2])}."

    # Párrafo 4: conclusión
    if dominant:
        conclusion = (
            f"El escenario de mayor probabilidad es el {dominant.get('name', '')} "
            f"({dominant.get('probability_pct', '')}). "
            f"{dominant.get('asset_implication', {}).get('equities', '')}. "
            f"Gestión de riesgo recomendada: stops ajustados y tamaño de posición conservador."
        )
    else:
        conclusion = "Gestión activa con stops ajustados y diversificación entre clases de activos."

    return f"{macro_text}\n\n{tech_text}\n\n{rotation_text}\n\n{conclusion}"


def _generate_opportunity_narrative(opp: Dict) -> str:
    reasons = opp.get("reasons", [])
    warnings = opp.get("warnings", [])
    rsi = opp["technicals"].get("rsi")
    ret_1m = opp["technicals"].get("ret_1m", 0)

    lines = []
    if reasons:
        lines.append(f"{opp['ticker']} presenta {reasons[0].lower()}.")
    if rsi and rsi < 45:
        lines.append(f"Con RSI en {rsi:.0f}, el activo está en zona de recuperación técnica con potencial de rebote hacia el target de ${opp['price']['target_1']}.")
    elif ret_1m and ret_1m < -10:
        lines.append(f"Tras una corrección del {abs(ret_1m):.1f}% en el último mes, los niveles actuales ofrecen una relación riesgo/beneficio de {opp['price']['risk_reward']:.1f}:1.")
    if warnings:
        lines.append(f"Riesgo principal: {warnings[0].lower()}.")
    if not lines:
        lines.append(f"Setup técnico con score {opp['score']:.0f}/100 y ratio R:R de {opp['price']['risk_reward']:.1f}:1.")
    return " ".join(lines)
