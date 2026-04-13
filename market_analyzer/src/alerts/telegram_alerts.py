"""
Sistema de alertas por Telegram.

Envía notificaciones automáticas cuando:
  - Una señal cambia de NEUTRAL  LONG/SHORT (o viceversa)
  - El régimen de mercado cambia
  - El VIX supera un umbral crítico
  - Una posición alcanza el stop-loss o el target
  - Hay un evento macro de alto impacto al día siguiente
  - El escáner detecta una nueva oportunidad fuerte (score > 75)

Configuración:
  1. Crea un bot en Telegram hablando con @BotFather
  2. Escribe /newbot, elige nombre y username
  3. Copia el token que te da
  4. Habla con tu bot una vez (envíale cualquier mensaje)
  5. Copia tu chat_id (usa @userinfobot para obtenerlo)
  6. Configura en config/alerts.yaml

Sin configuración el módulo funciona en modo silencioso (solo logs).
"""
import json
import os
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

import requests

from src.logger import get_logger
from src.config_loader import get_params

logger = get_logger(__name__)

TELEGRAM_API = "https://api.telegram.org/bot{token}/sendMessage"
ALERTS_CONFIG = Path(__file__).parent.parent.parent / "config" / "alerts.yaml"
STATE_FILE = Path(__file__).parent.parent.parent / "data" / "db" / "alert_state.json"


def _load_alerts_config() -> Dict:
    """Carga configuración de alertas."""
    import yaml
    if ALERTS_CONFIG.exists():
        with open(ALERTS_CONFIG, encoding='utf-8') as f:
            return yaml.safe_load(f) or {}

    # Buscar en variables de entorno como fallback
    return {
        "telegram": {
            "token": os.environ.get("TELEGRAM_BOT_TOKEN", ""),
            "chat_id": os.environ.get("TELEGRAM_CHAT_ID", ""),
            "enabled": bool(os.environ.get("TELEGRAM_BOT_TOKEN", "")),
        },
        "thresholds": {
            "vix_alert": 25,
            "vix_crisis": 30,
            "opportunity_min_score": 75,
            "macro_score_drop": 10,
        }
    }


def _send_telegram(message: str, parse_mode: str = "HTML") -> bool:
    """Envía mensaje por Telegram. Retorna True si tuvo éxito."""
    cfg = _load_alerts_config()
    tg = cfg.get("telegram", {})
    token = tg.get("token", "")
    chat_id = tg.get("chat_id", "")

    if not token or not chat_id or not tg.get("enabled", False):
        logger.info(f"[ALERTA SIMULADA] {message[:100]}...")
        return False

    url = TELEGRAM_API.format(token=token)
    payload = {
        "chat_id": chat_id,
        "text": message,
        "parse_mode": parse_mode,
        "disable_web_page_preview": True,
    }

    try:
        resp = requests.post(url, json=payload, timeout=10)
        resp.raise_for_status()
        logger.info(f"Telegram: mensaje enviado OK")
        return True
    except Exception as e:
        logger.warning(f"Telegram: error enviando mensaje  {e}")
        return False


def _load_state() -> Dict:
    """Carga el estado previo de señales para detectar cambios."""
    if STATE_FILE.exists():
        try:
            with open(STATE_FILE, encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def _save_state(state: Dict) -> None:
    """Guarda el estado actual."""
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(STATE_FILE, "w", encoding='utf-8') as f:
        json.dump(state, f, indent=2)


#  FORMATTERS 

def _fmt_signal_alert(signal: Dict, change_type: str) -> str:
    sig = signal.get("signal", "")
    ticker = signal.get("ticker", "")
    score = signal.get("score", 0)
    price = signal.get("price", {})

    emoji_map = {
        "STRONG_LONG":  "[ALCISTA][ALCISTA]",
        "LONG":         "[ALCISTA]",
        "NEUTRAL":      "[NEUTRAL]",
        "SHORT":        "[BAJISTA]",
        "STRONG_SHORT": "[BAJISTA][BAJISTA]",
    }
    emoji = emoji_map.get(sig, "[---]")

    return (
        f"{emoji} <b>NUEVA SEÑAL  {ticker}</b>\n"
        f"-------------------\n"
        f"[CHART] Señal: <b>{sig}</b> ({change_type})\n"
        f"[TARGET] Convicción: {score:.0f}/100\n"
        f"[DINERO] Entrada: <b>${price.get('entry', 0)}</b>\n"
        f"[STOP] Stop-loss: ${price.get('stop_loss', 0)} "
        f"(-{price.get('risk_pct', 0):.1f}%)\n"
        f"[TARGET] Target: ${price.get('target', 0)} "
        f"(+{price.get('reward_pct', 0):.1f}%)\n"
        f" Ratio R:R: {price.get('risk_reward', 0):.1f}:1\n"
        f" {datetime.now().strftime('%d/%m/%Y %H:%M')}"
    )


def _fmt_regime_change(old_regime: str, new_regime: str) -> str:
    emoji_map = {
        "BULL_TREND":  "[ALCISTA]",
        "RANGING":     "[NEUTRAL]",
        "BEAR_STRESS": "[BAJISTA]",
    }
    old_e = emoji_map.get(old_regime, "[---]")
    new_e = emoji_map.get(new_regime, "[---]")

    actions = {
        "BULL_TREND":  "[OK] Momento de estar invertido. Favorecer renta variable.",
        "RANGING":     "[!] Mercado lateral. Reducir tamaño de posición.",
        "BEAR_STRESS": " Estrés bajista. Proteger capital. Stops ajustados.",
    }

    return (
        f"[REGIMEN] <b>CAMBIO DE RÉGIMEN DE MERCADO</b>\n"
        f"-------------------\n"
        f"{old_e} {old_regime}  {new_e} <b>{new_regime}</b>\n\n"
        f"{actions.get(new_regime, '')}\n"
        f" {datetime.now().strftime('%d/%m/%Y %H:%M')}"
    )


def _fmt_vix_alert(vix_level: float, threshold: float) -> str:
    crisis = vix_level > 30
    emoji = "" if crisis else "[!]"
    level = "CRISIS" if crisis else "ELEVADO"

    return (
        f"{emoji} <b>VIX {level}: {vix_level:.1f}</b>\n"
        f"-------------------\n"
        f"El VIX ha superado el umbral de {threshold:.0f}.\n"
        f"{'Máxima precaución  considerar cubrir posiciones.' if crisis else 'Aumentar cautela  reducir exposición.'}\n"
        f" {datetime.now().strftime('%d/%m/%Y %H:%M')}"
    )


def _fmt_opportunity_alert(opp: Dict) -> str:
    return (
        f"[***] <b>OPORTUNIDAD DETECTADA  {opp['ticker']}</b>\n"
        f"-------------------\n"
        f"[UP] {opp['name']} ({opp['sector']})\n"
        f"[*] Score: <b>{opp['score']:.0f}/100</b>\n"
        f"[DINERO] Entrada: <b>${opp['price']['current']}</b>\n"
        f"[STOP] Stop: ${opp['price']['stop_loss']} "
        f"(-{opp['price']['risk_pct']:.1f}%)\n"
        f"[TARGET] Target: ${opp['price']['target_1']} "
        f"(+{opp['price']['reward_1_pct']:.1f}%)\n"
        f" R:R {opp['price']['risk_reward']:.1f}:1\n"
        f"[OK] {' | '.join(opp.get('reasons', [])[:2])}\n"
        f" {datetime.now().strftime('%d/%m/%Y %H:%M')}"
    )


def _fmt_position_alert(position: Dict, alert_type: str) -> str:
    emoji = "[STOP]" if alert_type == "STOP_HIT" else "[TARGET]"
    msg_type = "STOP-LOSS ALCANZADO" if alert_type == "STOP_HIT" else "TARGET ALCANZADO"
    pnl = position.get("unrealized_pnl_pct", 0)
    pnl_emoji = "[UP]" if pnl >= 0 else "[DOWN]"

    return (
        f"{emoji} <b>{msg_type}  {position['ticker']}</b>\n"
        f"-------------------\n"
        f"Entrada: ${position['entry_price']}\n"
        f"Precio actual: ${position.get('current_price', 0)}\n"
        f"{pnl_emoji} P&L: {pnl:+.1f}%\n"
        f" {datetime.now().strftime('%d/%m/%Y %H:%M')}"
    )


def _fmt_macro_event_alert(events: List[Dict]) -> str:
    lines = ["[CALENDARIO] <b>EVENTOS MACRO MAÑANA</b>", "-------------------"]
    for ev in events[:5]:
        impact_emoji = {"HIGH": "[BAJISTA]", "MEDIUM": "[NEUTRAL]", "LOW": "[---]"}.get(
            ev.get("impact", "LOW"), "[---]"
        )
        lines.append(
            f"{impact_emoji} <b>{ev.get('time', '?')}h</b>  "
            f"{ev.get('name', '?')} ({ev.get('country', '?')})"
        )
        if ev.get("forecast"):
            lines.append(f"   Previsión: {ev['forecast']} | Anterior: {ev.get('previous', '?')}")
    lines.append(f"\n Recordatorio generado: {datetime.now().strftime('%d/%m/%Y %H:%M')}")
    return "\n".join(lines)


def _fmt_daily_summary(
    macro_score: float,
    regime: str,
    scenarios: List[Dict],
    top_signals: List[Dict],
    top_opportunities: List[Dict],
) -> str:
    regime_emoji = {"BULL_TREND": "[ALCISTA]", "RANGING": "[NEUTRAL]", "BEAR_STRESS": "[BAJISTA]"}.get(regime, "[---]")
    dominant = scenarios[0] if scenarios else {}

    lines = [
        f"[CHART] <b>RESUMEN DIARIO  {datetime.now().strftime('%d/%m/%Y')}</b>",
        "-------------------",
        f"[MACRO] Macro Score: <b>{macro_score:.0f}/100</b>",
        f"{regime_emoji} Régimen: <b>{regime}</b>",
    ]

    if dominant:
        lines.append(
            f"[TARGET] Escenario dominante: {dominant.get('name', '')} "
            f"({dominant.get('probability_pct', '')})"
        )

    if top_signals:
        lines.append("\n[SENALES] <b>Top señales:</b>")
        for s in top_signals[:4]:
            sig = s.get("signal", "")
            se = {"STRONG_LONG": "[ALCISTA][ALCISTA]", "LONG": "[ALCISTA]",
                  "NEUTRAL": "[NEUTRAL]", "SHORT": "[BAJISTA]", "STRONG_SHORT": "[BAJISTA][BAJISTA]"}.get(sig, "[---]")
            lines.append(f"  {se} {s['ticker']}  {sig} ({s.get('score', 0):.0f}/100)")

    if top_opportunities:
        lines.append("\n[***] <b>Oportunidades del escáner:</b>")
        for op in top_opportunities[:3]:
            lines.append(
                f"  [*] {op['ticker']}  Score {op['score']:.0f} | "
                f"E:${op['price']['current']} TP:${op['price']['target_1']}"
            )

    lines.append(f"\n {datetime.now().strftime('%H:%M')}")
    return "\n".join(lines)


#  DETECTOR DE CAMBIOS 

def check_and_send_alerts(
    signals: List[Dict],
    regime_info: Dict,
    macro_score: float,
    scenarios: List[Dict],
    opportunities: List[Dict],
    vix_current: Optional[float] = None,
    macro_events_tomorrow: Optional[List[Dict]] = None,
    positions: Optional[List[Dict]] = None,
    send_daily_summary: bool = False,
) -> Dict:
    """
    Compara el estado actual con el estado anterior y envía
    alertas Telegram para cada cambio relevante.

    Returns:
        Dict con conteo de alertas enviadas por tipo.
    """
    cfg = _load_alerts_config()
    thresholds = cfg.get("thresholds", {})
    state = _load_state()
    alerts_sent = {"signals": 0, "regime": 0, "vix": 0,
                   "opportunities": 0, "positions": 0, "events": 0, "summary": 0}

    #  1. Cambios de señal 
    prev_signals = state.get("signals", {})
    for sig in signals:
        ticker = sig.get("ticker", "")
        new_signal = sig.get("signal", "NEUTRAL")
        old_signal = prev_signals.get(ticker, "NEUTRAL")

        # Alertar si cambia a LONG/SHORT o desde LONG/SHORT
        actionable_new = new_signal in ("LONG", "STRONG_LONG", "SHORT", "STRONG_SHORT")
        actionable_old = old_signal in ("LONG", "STRONG_LONG", "SHORT", "STRONG_SHORT")

        if actionable_new and old_signal != new_signal:
            change = "NUEVA" if not actionable_old else "CAMBIO"
            msg = _fmt_signal_alert(sig, change)
            if _send_telegram(msg):
                alerts_sent["signals"] += 1
                logger.info(f"Alerta señal enviada: {ticker} {old_signal}{new_signal}")

    #  2. Cambio de régimen 
    prev_regime = state.get("regime", "")
    current_regime = regime_info.get("regime", "RANGING")
    if prev_regime and prev_regime != current_regime:
        msg = _fmt_regime_change(prev_regime, current_regime)
        if _send_telegram(msg):
            alerts_sent["regime"] += 1
            logger.info(f"Alerta régimen: {prev_regime}{current_regime}")

    #  3. VIX spike 
    vix_threshold = thresholds.get("vix_alert", 25)
    vix_crisis = thresholds.get("vix_crisis", 30)
    prev_vix = state.get("vix", 0)
    if vix_current:
        if vix_current > vix_crisis and prev_vix <= vix_crisis:
            msg = _fmt_vix_alert(vix_current, vix_crisis)
            if _send_telegram(msg):
                alerts_sent["vix"] += 1
        elif vix_current > vix_threshold and prev_vix <= vix_threshold:
            msg = _fmt_vix_alert(vix_current, vix_threshold)
            if _send_telegram(msg):
                alerts_sent["vix"] += 1

    #  4. Nuevas oportunidades del escáner 
    min_score = thresholds.get("opportunity_min_score", 75)
    prev_opps = set(state.get("top_opportunities", []))
    for opp in opportunities:
        if opp.get("score", 0) >= min_score:
            ticker = opp.get("ticker", "")
            if ticker not in prev_opps:
                msg = _fmt_opportunity_alert(opp)
                if _send_telegram(msg):
                    alerts_sent["opportunities"] += 1
                    logger.info(f"Alerta oportunidad: {ticker} score={opp['score']:.0f}")

    #  5. Alertas de posiciones 
    if positions:
        for pos in positions:
            if pos.get("stop_hit"):
                msg = _fmt_position_alert(pos, "STOP_HIT")
                if _send_telegram(msg):
                    alerts_sent["positions"] += 1
            elif pos.get("target_hit"):
                msg = _fmt_position_alert(pos, "TARGET_HIT")
                if _send_telegram(msg):
                    alerts_sent["positions"] += 1

    #  6. Eventos macro del día siguiente 
    if macro_events_tomorrow:
        high_impact = [e for e in macro_events_tomorrow if e.get("impact") == "HIGH"]
        if high_impact:
            msg = _fmt_macro_event_alert(high_impact)
            if _send_telegram(msg):
                alerts_sent["events"] += 1

    #  7. Resumen diario (opcional) 
    if send_daily_summary:
        msg = _fmt_daily_summary(
            macro_score, current_regime, scenarios,
            [s for s in signals if s.get("signal") in ("LONG", "STRONG_LONG")][:4],
            [o for o in opportunities if o.get("score", 0) >= 65][:3],
        )
        if _send_telegram(msg):
            alerts_sent["summary"] += 1

    #  Guardar nuevo estado 
    new_state = {
        "signals": {s["ticker"]: s["signal"] for s in signals},
        "regime": current_regime,
        "macro_score": macro_score,
        "vix": vix_current or 0,
        "top_opportunities": [o["ticker"] for o in opportunities if o.get("score", 0) >= min_score],
        "last_updated": datetime.now().isoformat(),
    }
    _save_state(new_state)

    total = sum(alerts_sent.values())
    logger.info(f"Alertas procesadas: {total} enviadas  {alerts_sent}")
    return alerts_sent


def send_test_alert() -> bool:
    """Envía un mensaje de prueba para verificar la configuración."""
    msg = (
        "[OK] <b>Market Analyzer  Conexión establecida</b>\n"
        "-------------------\n"
        "Las alertas automáticas están funcionando correctamente.\n"
        "Recibirás notificaciones cuando:\n"
        "  [ALCISTA] Una señal cambie a LONG/SHORT\n"
        "  [REGIMEN] El régimen de mercado cambie\n"
        "  [!] El VIX supere los umbrales\n"
        "  [***] El escáner detecte oportunidades\n"
        "  [CALENDARIO] Haya eventos macro importantes mañana\n"
        f" {datetime.now().strftime('%d/%m/%Y %H:%M')}"
    )
    result = _send_telegram(msg)
    if not result:
        logger.info("Alerta de prueba: modo silencioso (configura TELEGRAM_BOT_TOKEN)")
    return result
