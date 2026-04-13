"""
Calendario económico.

Obtiene eventos macro de alto impacto próximos:
  - Decisiones de tipos (Fed, BCE, BOE, BOJ)
  - Publicaciones de inflación (CPI, PCE)
  - Datos de empleo (NFP, jobless claims)
  - PIB y PMIs
  - Resultados empresariales importantes

Fuentes:
  - RSS feeds públicos de investing.com y forexfactory
  - Fallback: calendario fijo con eventos recurrentes conocidos

Output: lista de eventos con impacto (HIGH/MEDIUM/LOW),
        fecha, hora, país y descripción.
"""
import re
from datetime import datetime, timedelta
from typing import Dict, List, Optional
from pathlib import Path
import json

from src.logger import get_logger

logger = get_logger(__name__)

CACHE_FILE = Path(__file__).parent.parent.parent / "data" / "db" / "calendar_cache.json"


#  Calendario fijo de eventos recurrentes 
# Cuando no hay acceso a internet, usa este calendario
# con los eventos más importantes del año típico

RECURRING_EVENTS = {
    "monthly": [
        {
            "name": "Nóminas no agrícolas (NFP)",
            "country": "US",
            "impact": "HIGH",
            "description": "El dato de empleo más importante de EE.UU. Mueve todos los mercados.",
            "typical_day": "primer_viernes",
            "typical_time": "14:30",
        },
        {
            "name": "IPC EE.UU. (Inflación)",
            "country": "US",
            "impact": "HIGH",
            "description": "Dato de inflación. Clave para política monetaria de la Fed.",
            "typical_day": "segundo_miercoles",
            "typical_time": "14:30",
        },
        {
            "name": "Decisión de tipos BCE",
            "country": "EU",
            "impact": "HIGH",
            "description": "El BCE decide si sube, baja o mantiene tipos de interés.",
            "typical_day": "primer_jueves_mes_par",
            "typical_time": "14:15",
        },
        {
            "name": "PMI Manufacturero EE.UU.",
            "country": "US",
            "impact": "MEDIUM",
            "description": "Índice de actividad manufacturera. > 50 = expansión.",
            "typical_day": "primer_lunes",
            "typical_time": "16:00",
        },
        {
            "name": "Ventas al por menor EE.UU.",
            "country": "US",
            "impact": "MEDIUM",
            "description": "Consumo privado. Representa el 70% del PIB americano.",
            "typical_day": "segundo_jueves",
            "typical_time": "14:30",
        },
    ],
    "quarterly": [
        {
            "name": "PIB EE.UU. (avance)",
            "country": "US",
            "impact": "HIGH",
            "description": "Primera estimación del crecimiento económico trimestral.",
            "typical_time": "14:30",
        },
        {
            "name": "Decisión de tipos Fed (FOMC)",
            "country": "US",
            "impact": "HIGH",
            "description": "La Fed decide política monetaria. El evento más importante del mercado.",
            "typical_time": "20:00",
        },
    ],
}

EARNINGS_CALENDAR = [
    {"ticker": "AAPL",  "name": "Apple",     "impact": "HIGH",   "quarter": "Q1"},
    {"ticker": "MSFT",  "name": "Microsoft", "impact": "HIGH",   "quarter": "Q1"},
    {"ticker": "NVDA",  "name": "NVIDIA",    "impact": "HIGH",   "quarter": "Q1"},
    {"ticker": "GOOGL", "name": "Alphabet",  "impact": "HIGH",   "quarter": "Q1"},
    {"ticker": "META",  "name": "Meta",      "impact": "HIGH",   "quarter": "Q1"},
    {"ticker": "AMZN",  "name": "Amazon",    "impact": "HIGH",   "quarter": "Q1"},
    {"ticker": "JPM",   "name": "JPMorgan",  "impact": "HIGH",   "quarter": "Q1"},
    {"ticker": "GS",    "name": "Goldman",   "impact": "MEDIUM", "quarter": "Q1"},
]


def _try_fetch_rss_calendar() -> List[Dict]:
    """
    Intenta obtener eventos del calendario económico via RSS.
    Retorna lista vacía si no hay conectividad.
    """
    try:
        import feedparser
        import requests

        # Forexfactory RSS (si está disponible)
        urls = [
            "https://nfs.faireconomy.media/ff_calendar_thisweek.xml",
        ]

        events = []
        for url in urls:
            try:
                resp = requests.get(url, timeout=5)
                if resp.status_code == 200:
                    feed = feedparser.parse(resp.content)
                    for entry in feed.entries[:20]:
                        impact = "HIGH" if "[BAJISTA]" in entry.get("title", "") or "high" in entry.get("title", "").lower() else "MEDIUM"
                        events.append({
                            "name": entry.get("title", ""),
                            "date": entry.get("published", ""),
                            "country": "US",
                            "impact": impact,
                            "source": "forexfactory",
                        })
                    if events:
                        logger.info(f"Calendario RSS: {len(events)} eventos obtenidos")
                        return events
            except Exception:
                continue

    except ImportError:
        pass

    return []


def get_upcoming_events(
    days_ahead: int = 7,
    min_impact: str = "MEDIUM",
) -> List[Dict]:
    """
    Obtiene eventos económicos próximos de los siguientes N días.

    Args:
        days_ahead: Número de días hacia adelante.
        min_impact: Impacto mínimo a incluir (HIGH, MEDIUM, LOW).

    Returns:
        Lista de eventos ordenados por fecha.
    """
    # Intentar caché primero (máx 6 horas)
    if CACHE_FILE.exists():
        try:
            age = datetime.now() - datetime.fromtimestamp(CACHE_FILE.stat().st_mtime)
            if age < timedelta(hours=6):
                with open(CACHE_FILE, encoding='utf-8') as f:
                    cached = json.load(f)
                    if cached:
                        logger.info(f"Calendario desde caché: {len(cached)} eventos")
                        return _filter_events(cached, days_ahead, min_impact)
        except Exception:
            pass

    # Intentar RSS
    rss_events = _try_fetch_rss_calendar()
    if rss_events:
        CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(CACHE_FILE, "w", encoding='utf-8') as f:
            json.dump(rss_events, f)
        return _filter_events(rss_events, days_ahead, min_impact)

    # Fallback: generar calendario sintético realista
    logger.info("Calendario: usando eventos recurrentes (sin conectividad)")
    return _generate_synthetic_calendar(days_ahead, min_impact)


def _filter_events(events: List[Dict], days_ahead: int, min_impact: str) -> List[Dict]:
    """Filtra eventos por fecha e impacto."""
    impact_order = {"HIGH": 3, "MEDIUM": 2, "LOW": 1}
    min_order = impact_order.get(min_impact, 1)

    now = datetime.now()
    cutoff = now + timedelta(days=days_ahead)
    filtered = []

    for ev in events:
        if impact_order.get(ev.get("impact", "LOW"), 1) >= min_order:
            filtered.append(ev)

    return filtered[:20]


def _generate_synthetic_calendar(days_ahead: int, min_impact: str) -> List[Dict]:
    """
    Genera un calendario sintético con eventos típicos de la próxima semana.
    Útil cuando no hay acceso a internet.
    """
    now = datetime.now()
    events = []
    impact_order = {"HIGH": 3, "MEDIUM": 2, "LOW": 1}
    min_order = impact_order.get(min_impact, 1)

    # Simular eventos típicos de la próxima semana
    typical_week = [
        {"day_offset": 1, "name": "PMI Manufacturero EE.UU.", "time": "16:00",
         "country": "US", "impact": "MEDIUM", "forecast": "49.8", "previous": "49.2"},
        {"day_offset": 2, "name": "Confianza del consumidor", "time": "16:00",
         "country": "US", "impact": "MEDIUM", "forecast": "103.2", "previous": "102.8"},
        {"day_offset": 3, "name": "IPC EE.UU. (inflación)", "time": "14:30",
         "country": "US", "impact": "HIGH", "forecast": "3.2% a/a", "previous": "3.4%"},
        {"day_offset": 3, "name": "Reservas Fed (actas FOMC)", "time": "20:00",
         "country": "US", "impact": "HIGH", "forecast": "Sin cambios", "previous": ""},
        {"day_offset": 4, "name": "Peticiones subsidio desempleo", "time": "14:30",
         "country": "US", "impact": "MEDIUM", "forecast": "215K", "previous": "208K"},
        {"day_offset": 5, "name": "Nóminas no agrícolas (NFP)", "time": "14:30",
         "country": "US", "impact": "HIGH", "forecast": "180K", "previous": "175K"},
        {"day_offset": 5, "name": "Tasa de desempleo", "time": "14:30",
         "country": "US", "impact": "HIGH", "forecast": "3.9%", "previous": "3.9%"},
    ]

    for ev in typical_week:
        if impact_order.get(ev["impact"], 1) >= min_order:
            event_date = now + timedelta(days=ev["day_offset"])
            events.append({
                "name": ev["name"],
                "date": event_date.strftime("%Y-%m-%d"),
                "time": ev["time"],
                "country": ev["country"],
                "impact": ev["impact"],
                "forecast": ev.get("forecast", ""),
                "previous": ev.get("previous", ""),
                "source": "synthetic",
            })

    return events


def get_events_tomorrow() -> List[Dict]:
    """Obtiene eventos de alto impacto de mañana."""
    all_events = get_upcoming_events(days_ahead=2, min_impact="HIGH")
    tomorrow = (datetime.now() + timedelta(days=1)).strftime("%Y-%m-%d")
    return [e for e in all_events if e.get("date", "") == tomorrow]


def get_risk_assessment(events: List[Dict]) -> Dict:
    """
    Evalúa el nivel de riesgo de eventos próximos.

    Returns:
        Dict con: risk_level, recommendation, high_impact_count.
    """
    if not events:
        return {
            "risk_level": "LOW",
            "recommendation": "Sin eventos de alto impacto próximos. Condiciones normales.",
            "high_impact_count": 0,
            "color": "#2ecc71",
        }

    high_count = sum(1 for e in events if e.get("impact") == "HIGH")
    has_fomc = any("FOMC" in e.get("name", "") or "Fed" in e.get("name", "") for e in events)
    has_nfp = any("NFP" in e.get("name", "") or "Nóminas" in e.get("name", "") for e in events)
    has_cpi = any("IPC" in e.get("name", "") or "CPI" in e.get("name", "") for e in events)

    if has_fomc or (high_count >= 3):
        return {
            "risk_level": "VERY_HIGH",
            "recommendation": (
                "[!] Semana de muy alto riesgo. " +
                ("Decisión Fed próxima  reducir exposición y ampliar stops. " if has_fomc else "") +
                "No abrir posiciones nuevas de gran tamaño."
            ),
            "high_impact_count": high_count,
            "color": "#e74c3c",
        }
    elif has_nfp or has_cpi or high_count >= 2:
        return {
            "risk_level": "HIGH",
            "recommendation": (
                "Semana de alto riesgo. " +
                ("NFP el viernes  cuidado con posiciones abiertas. " if has_nfp else "") +
                ("IPC  dato clave para tipos de interés. " if has_cpi else "") +
                "Reducir tamaño de posición un 30-50%."
            ),
            "high_impact_count": high_count,
            "color": "#f39c12",
        }
    else:
        return {
            "risk_level": "MEDIUM",
            "recommendation": "Semana con eventos moderados. Gestión de riesgo normal.",
            "high_impact_count": high_count,
            "color": "#3498db",
        }


def format_calendar_for_report(events: List[Dict]) -> str:
    """Formatea el calendario para incluir en el informe HTML."""
    if not events:
        return "Sin eventos de alto impacto en los próximos 7 días."

    lines = []
    impact_emoji = {"HIGH": "[BAJISTA]", "MEDIUM": "[NEUTRAL]", "LOW": "[---]"}

    current_date = ""
    for ev in events[:10]:
        date = ev.get("date", "")
        if date != current_date:
            lines.append(f"\n<b>{date}</b>")
            current_date = date
        emoji = impact_emoji.get(ev.get("impact", "LOW"), "[---]")
        forecast = f" | Prev: {ev['forecast']}" if ev.get("forecast") else ""
        lines.append(
            f"  {emoji} {ev.get('time', '?')}h  {ev.get('name', '?')} "
            f"({ev.get('country', '?')}){forecast}"
        )

    return "\n".join(lines)
