"""
setup_telegram.py  Configuración y prueba de alertas Telegram.

Ejecuta este script después de rellenar config/alerts.yaml
para verificar que las alertas llegan correctamente a @DiegoMartinB.

Uso:
  python setup_telegram.py
  python setup_telegram.py --test        # Solo mensaje de prueba
  python setup_telegram.py --summary     # Resumen completo del mercado
"""
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.logger import get_logger
from src.alerts.telegram_alerts import (
    _load_alerts_config,
    send_test_alert,
    check_and_send_alerts,
    _fmt_daily_summary,
    _send_telegram,
)

logger = get_logger(__name__)


def check_config() -> bool:
    """Verifica que la configuración está completa."""
    cfg = _load_alerts_config()
    tg = cfg.get("telegram", {})
    token = tg.get("token", "")
    chat_id = tg.get("chat_id", "")
    enabled = tg.get("enabled", False)

    print("\n" + "=" * 50)
    print("  MARKET ANALYZER  Configuración Telegram")
    print("=" * 50)

    if not enabled:
        print("\n[X] Las alertas están DESACTIVADAS.")
        print("   Edita config/alerts.yaml y cambia:")
        print("   enabled: false    enabled: true")
        return False

    if token == "PEGA_AQUI_TU_TOKEN" or not token:
        print("\n[X] Token no configurado.")
        print("   1. Abre Telegram  busca @BotFather")
        print("   2. Escribe /newbot y sigue los pasos")
        print("   3. Copia el token en config/alerts.yaml")
        return False

    if chat_id == "PEGA_AQUI_TU_CHAT_ID" or not chat_id:
        print("\n[X] Chat ID no configurado.")
        print("   1. Abre Telegram  busca @userinfobot")
        print("   2. Escríbele cualquier cosa")
        print("   3. Copia el número ID en config/alerts.yaml")
        return False

    username = tg.get("username", "")
    print(f"\n[OK] Token configurado: {token[:15]}...")
    print(f"[OK] Chat ID: {chat_id}")
    if username:
        print(f"[OK] Usuario: {username}")
    print(f"[OK] Alertas: {'ACTIVAS' if enabled else 'INACTIVAS'}")
    return True


def run_full_market_alert():
    """Genera y envía un resumen completo del mercado."""
    print("\nGenerando análisis de mercado...")

    from src.ingestion.demo_data import generate_synthetic_market_data, generate_synthetic_macro_data
    from src.ingestion.macro_data import build_macro_score, get_macro_context
    from src.features.technical import compute_all_indicators
    from src.analysis.regime_detector import get_current_regime
    from src.analysis.signal_engine import generate_signals_batch
    from src.analysis.scenario_builder import build_scenarios
    from src.scanner.opportunity_scanner import run_scanner_with_synthetic_data
    from src.calendar.economic_calendar import get_upcoming_events, get_risk_assessment

    price_data = generate_synthetic_market_data()
    macro_data = generate_synthetic_macro_data(price_data)
    macro_score_series = build_macro_score(macro_data)
    macro_ctx = get_macro_context(macro_data)
    current_macro = float(macro_score_series.iloc[-1])

    indicators_data = {}
    for ticker, df in price_data.items():
        try:
            indicators_data[ticker] = compute_all_indicators(df)
        except Exception:
            pass

    vix_series = macro_data.get("vix")
    regime_info = get_current_regime(indicators_data["SPY"], vix_series)
    signals = generate_signals_batch(price_data, indicators_data, macro_score_series)
    avg_tech = sum(s["tech_score"] for s in signals) / len(signals)
    vix_now = float(vix_series.iloc[-1]) if vix_series is not None else None
    scenarios = build_scenarios(current_macro, avg_tech, vix_now, regime_info["regime"])

    opportunities = run_scanner_with_synthetic_data(regime_info["regime"], current_macro, top_n=5)
    calendar_events = get_upcoming_events(7, "HIGH")
    calendar_risk = get_risk_assessment(calendar_events)

    # Enviar alertas
    result = check_and_send_alerts(
        signals=signals,
        regime_info=regime_info,
        macro_score=current_macro,
        scenarios=scenarios,
        opportunities=opportunities,
        vix_current=vix_now,
        macro_events_tomorrow=calendar_events[:3] if calendar_events else None,
        send_daily_summary=True,
    )

    print(f"\nAlertas enviadas: {result}")
    return result


def main():
    parser = argparse.ArgumentParser(description="Configuración Telegram  Market Analyzer")
    parser.add_argument("--test", action="store_true", help="Solo mensaje de prueba")
    parser.add_argument("--summary", action="store_true", help="Resumen completo del mercado")
    args = parser.parse_args()

    ok = check_config()
    if not ok:
        print("\n Guía completa: README.md sección 'Alertas Telegram'")
        print("=" * 50 + "\n")
        return

    if args.test or (not args.summary):
        print("\nEnviando mensaje de prueba a Telegram...")
        sent = send_test_alert()
        if sent:
            print("[OK] Mensaje de prueba enviado. Revisa Telegram.")
        else:
            print("[X] No se pudo enviar. Verifica token y chat_id.")

    if args.summary:
        print("\nEnviando resumen completo del mercado...")
        run_full_market_alert()
        print("[OK] Resumen enviado. Revisa Telegram.")

    print("\n" + "=" * 50)
    print("  Para enviar alertas automáticamente:")
    print("  python main.py  (incluye alertas en el pipeline)")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    main()
