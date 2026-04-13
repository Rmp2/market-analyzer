"""
ARRANCAR.py v5 - Punto de entrada principal de Market Analyzer.

NOVEDADES v5:
  - Datos reales por defecto (con fallback automatico a sinteticos)
  - Analisis narrativo con Claude IA (si ANTHROPIC_API_KEY configurada)
  - Paper trading integrado
  - Programador diario integrado
  - Universo ampliado: IBEX, Europa, Cripto

Uso:
  python ARRANCAR.py                    <- Analisis completo con datos reales
  python ARRANCAR.py dashboard          <- Dashboard en el navegador
  python ARRANCAR.py test               <- Verificar que todo funciona
  python ARRANCAR.py paper              <- Paper trading
  python ARRANCAR.py scheduler          <- Programar ejecucion diaria
  python ARRANCAR.py --demo             <- Forzar datos sinteticos
"""
import sys
import os
import argparse
from pathlib import Path

os.environ["PYTHONIOENCODING"] = "utf-8"
if sys.platform == "win32":
    import ctypes
    try:
        ctypes.windll.kernel32.SetConsoleCP(65001)
        ctypes.windll.kernel32.SetConsoleOutputCP(65001)
    except Exception:
        pass
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

sys.path.insert(0, str(Path(__file__).parent))

import logging
logging.disable(logging.WARNING)


def run_analysis(demo_mode=False):
    from src.ingestion.data_manager import load_real_data, get_data_status
    from src.ingestion.macro_data import build_macro_score, get_macro_context
    from src.ingestion.downloaders import get_price_matrix, get_returns_matrix
    from src.features.technical import compute_all_indicators, detect_divergences
    from src.analysis.regime_detector import get_current_regime
    from src.analysis.signal_engine import generate_signals_batch
    from src.analysis.scenario_builder import build_scenarios
    from src.scanner.opportunity_scanner import run_scanner_with_synthetic_data
    from src.portfolio.optimizer import optimize_portfolio
    from src.backtesting.backtest_runner import run_backtest, signals_to_series
    from src.calendar.economic_calendar import get_upcoming_events, get_risk_assessment
    from src.alerts.telegram_alerts import check_and_send_alerts
    from src.ai.market_analyst import generate_market_narrative
    from src.scanner.sector_rotation import run_sector_rotation_analysis, get_rotation_narrative

    now_str = __import__("datetime").datetime.now().strftime("%d/%m/%Y %H:%M")
    print("")
    print("=" * 62)
    print("  MARKET ANALYZER v5")
    print("  @DiegoMartinB | " + now_str)
    print("=" * 62)

    # 1. DATOS
    print("\n[1/9] Cargando datos del mercado...")
    if demo_mode:
        from src.ingestion.demo_data import (
            generate_synthetic_market_data, generate_synthetic_macro_data
        )
        price_data = generate_synthetic_market_data()
        macro_data = generate_synthetic_macro_data(price_data)
        is_real = False
        print("  MODO DEMO: datos sinteticos")
    else:
        price_data, macro_data, is_real = load_real_data(use_cache=True)

    status = get_data_status(price_data, is_real)
    mode_label = "REAL" if is_real else "DEMO"
    print(f"  [{mode_label}] {status['n_assets']} activos | {status['freshness']} ({status['latest_date']})")
    if not is_real:
        print("  AVISO: Datos sinteticos - no tomar decisiones con dinero real")

    # 2. MACRO
    print("\n[2/9] Score macroeconomico...")
    ms    = build_macro_score(macro_data)
    ctx   = get_macro_context(macro_data)
    macro = float(ms.iloc[-1])
    vix   = float(macro_data["vix"].iloc[-1]) if "vix" in macro_data else 20.0
    label = "FAVORABLE" if macro >= 65 else "NEUTRAL" if macro >= 45 else "ADVERSO"
    print(f"  Score: {macro:.0f}/100 ({label})")
    print(f"  VIX: {vix:.1f} ({ctx.get('vix_regime','')})")
    print(f"  Yield 10Y: {ctx.get('yield_10y',0):.2f}%")
    print(f"  Curva tipos: {ctx.get('yield_curve_status','')} ({ctx.get('yield_curve_spread',0):.2f}%)")

    # 3. INDICADORES
    print("\n[3/9] Indicadores tecnicos...")
    ind = {}
    for t, df in price_data.items():
        try:
            ind[t] = detect_divergences(compute_all_indicators(df))
        except Exception:
            pass
    print(f"  {len(ind)} activos procesados")

    # 4. REGIMEN
    print("\n[4/9] Regimen de mercado...")
    vix_s = macro_data.get("vix")
    spy_k = "SPY" if "SPY" in ind else list(ind.keys())[0]
    regime_info = get_current_regime(ind[spy_k], vix_s)
    regime = regime_info["regime"]
    print(f"  {regime}  (ADX: {regime_info.get('adx','N/D')})")
    print(f"  {regime_info['description']}")

    # 5. SENALES
    print("\n[5/9] Senales de inversion...")
    signals = generate_signals_batch(price_data, ind, ms, regime)
    long_c  = sum(1 for s in signals if "LONG"  in s.get("signal",""))
    short_c = sum(1 for s in signals if "SHORT" in s.get("signal",""))
    print(f"  {len(signals)} senales: {long_c} LONG | {short_c} SHORT | {len(signals)-long_c-short_c} NEUTRAL")
    print(f"\n  {'Ticker':<7} {'Senal':<20} {'Score':>5} {'Conc':>5}  {'Entrada':>10}  {'Stop':>10}  {'Target':>10}  R:R")
    print("  " + "-" * 72)
    for s in signals:
        p    = s["price"]
        sig  = s.get("signal","")
        conc = s.get("concordance_pct",0)
        arr  = "^^" if sig=="STRONG_LONG" else "^ " if sig=="LONG" else \
               "vv" if sig=="STRONG_SHORT" else "v " if sig=="SHORT" else "- "
        print(f"  {s['ticker']:<7} {arr} {sig:<17} {s['score']:>5.0f} {conc:>4.0f}%  "
              f"${p['entry']:>9.2f}  ${p['stop_loss']:>9.2f}  ${p['target']:>9.2f}  {p['risk_reward']:>4.1f}x")

    # 6. SCANNER
    print("\n[6/9] Escaner de oportunidades...")
    opps   = run_scanner_with_synthetic_data(regime, macro, top_n=10)
    strong = sum(1 for o in opps if o["score"] >= 72)
    print(f"  {len(opps)} oportunidades | {strong} FUERTES")
    print(f"\n  {'':3} {'Ticker':<7} {'Nombre':<22} {'Sector':<18} {'Score':>5}  {'Entrada':>10}  {'Target':>10}  R:R")
    print("  " + "-" * 80)
    for o in opps:
        p    = o["price"]
        icon = "***" if o["score"]>=72 else "** " if o["score"]>=60 else "*  "
        print(f"  {icon} {o['ticker']:<7} {o['name'][:20]:<22} {o['sector'][:16]:<18} {o['score']:>5.0f}  "
              f"${p['current']:>9.2f}  ${p['target_1']:>9.2f}  {p['risk_reward']:.1f}x")
        for r in o.get("reasons",[])[:1]:
            print(f"        + {r}")

    # 7. ESCENARIOS
    print("\n[7/9] Escenarios...")
    avg_tech = sum(s["tech_score"] for s in signals)/len(signals) if signals else 50.0
    yc   = ctx.get("yield_curve_spread")
    scen = build_scenarios(macro, avg_tech, vix, regime, yc)
    for sc in scen:
        bar = "#"*int(sc["probability"]*25) + "."*(25-int(sc["probability"]*25))
        cmet = sum(1 for c in sc["conditions_met"] if c["met"])
        ctot = len(sc["conditions_met"])
        print(f"  {sc['name']:<34}  {sc['probability_pct']:<4}  {bar}  cond:{cmet}/{ctot}")

    # 8. CALENDARIO
    print("\n[8/9] Calendario economico...")
    events    = get_upcoming_events(7, "MEDIUM")
    high_evts = [e for e in events if e.get("impact")=="HIGH"]
    risk      = get_risk_assessment(high_evts)
    print(f"  {len(events)} eventos | Riesgo: {risk['risk_level']}")
    if risk["risk_level"] in ("HIGH","VERY_HIGH"):
        print(f"  AVISO: {risk['recommendation']}")
    for ev in events:
        icon = "[!!]" if ev.get("impact")=="HIGH" else "[!] " if ev.get("impact")=="MEDIUM" else "[  ]"
        print(f"  {icon} {ev.get('date','?')} {ev.get('time','?'):>5}h  {ev.get('name','?'):<38} {ev.get('country','?')}")

    # 9. PORTFOLIO
    print("\n[9/9] Portfolio optimizado...")
    rm   = get_returns_matrix(get_price_matrix(price_data))
    port = optimize_portfolio(signals, rm)
    m    = port.get("metrics",{})
    print(f"  {port['n_positions']} posiciones | Sharpe:{m.get('sharpe_ratio',0):.2f} | "
          f"Ret:{m.get('expected_return',0)*100:.1f}% | Vol:{m.get('expected_volatility',0)*100:.1f}%")
    for t, w in sorted(port["weights"].items(), key=lambda x: -x[1]):
        print(f"    {t:<7} {w*100:.1f}%  " + "#"*int(w*50))

    # IA NARRATIVA
    print("\n[IA] Analisis narrativo...")
    rot = run_sector_rotation_analysis(price_data)
    rn  = get_rotation_narrative(rot)
    narrative = generate_market_narrative(
        macro, regime, vix, ctx.get("yield_10y"),
        ctx.get("yield_curve_status",""), signals[:5], scen, rn,
    )
    print()
    for para in narrative.split("\n\n")[:2]:
        if para.strip():
            words = para.strip().split()
            line = "  "
            for w in words:
                if len(line)+len(w) > 67:
                    print(line)
                    line = "  " + w + " "
                else:
                    line += w + " "
            if line.strip():
                print(line)
            print()

    # ALERTAS
    print("[Telegram] Enviando alertas a @DiegoMartinB...")
    check_and_send_alerts(
        signals=signals, regime_info=regime_info, macro_score=macro,
        scenarios=scen, opportunities=opps, vix_current=vix,
        macro_events_tomorrow=high_evts[:2], send_daily_summary=True,
    )
    print("  Alertas procesadas")

    # BACKTESTING
    try:
        bt_df = ind.get(spy_k)
        if bt_df is not None:
            print("\n[BT] Backtesting (SPY)...")
            bt_sigs = signals_to_series(bt_df)
            bt = run_backtest(price_data[spy_k]["Close"], bt_sigs, 100_000)
            bm = bt.get("metrics",{})
            print(f"  CAGR:{bm.get('cagr',0)*100:+.1f}%  Sharpe:{bm.get('sharpe_ratio',0):.2f}  "
                  f"MaxDD:{bm.get('max_drawdown',0)*100:.1f}%  WinRate:{bm.get('win_rate',0)*100:.0f}%")
    except Exception:
        pass

    # RESUMEN
    dom  = scen[0]
    top3 = opps[:3]
    long_sigs = [s for s in signals if "LONG" in s.get("signal","")]
    print("")
    print("=" * 62)
    print("  RESUMEN EJECUTIVO")
    print("=" * 62)
    print(f"\n  [{mode_label}] Macro: {macro:.0f}/100 ({label}) | Regimen: {regime}")
    print(f"  Riesgo semana: {risk['risk_level']} ({len(high_evts)} eventos HIGH)")
    print(f"  Escenario: {dom['name']} ({dom['probability_pct']})")
    print()
    if long_sigs:
        print("  Senales LONG:")
        for s in long_sigs:
            p = s["price"]
            print(f"    {s['signal']:<16} {s['ticker']:<6} score={s['score']:.0f} "
                  f"conc={s.get('concordance_pct',0):.0f}% "
                  f"E=${p['entry']} SL=${p['stop_loss']} TP=${p['target']}")
    print()
    print("  Top oportunidades:")
    for o in top3:
        p = o["price"]
        print(f"    {o['ticker']:<6} {o['name'][:18]:<20} score={o['score']:.0f} "
              f"E=${p['current']} TP=${p['target_1']} R:R={p['risk_reward']}x")
    print()
    print("  Portfolio:")
    for t, w in sorted(port["weights"].items(), key=lambda x: -x[1]):
        print(f"    {t:<7} {w*100:.1f}%")
    print()
    print("  Siguiente:")
    print("    python ARRANCAR.py dashboard  -> Dashboard visual")
    print("    python ARRANCAR.py paper      -> Paper trading interno")
    print("    python ARRANCAR.py scheduler  -> Programar ejecucion diaria a las 08:30h")
    print("    python alpaca_broker.py --status  -> Paper trading real con Alpaca")
    print("    python alpaca_broker.py --sync    -> Ver senales en Alpaca (simulado)")
    print("")
    print("=" * 62)


def run_dashboard():
    import subprocess
    print("Iniciando dashboard en http://localhost:8501 ...")
    print("Para parar: Ctrl+C")
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    subprocess.run([sys.executable, "-m", "streamlit", "run",
                    "dashboard_completo.py", "--server.headless", "false"], env=env)


def run_test():
    print("\nVerificando sistema Market Analyzer v5...")
    print()
    checks = [
        ("Modulos core",         "src.features.technical"),
        ("Motor de senales",     "src.analysis.signal_engine"),
        ("Scanner",              "src.scanner.opportunity_scanner"),
        ("Calendario",           "src.calendar.economic_calendar"),
        ("Alertas Telegram",     "src.alerts.telegram_alerts"),
        ("Tracker posiciones",   "src.tracking.position_tracker"),
        ("Gestor datos reales",  "src.ingestion.data_manager"),
        ("Conector Alpaca",      "alpaca_broker"),
    ]
    all_ok = True
    for name, mod in checks:
        try:
            __import__(mod)
            print(f"  [OK] {name}")
        except Exception as e:
            print(f"  [ERROR] {name}: {e}")
            all_ok = False

    # Verificar conexion internet
    try:
        from src.ingestion.data_manager import check_internet
        has_net = check_internet()
        print(f"  [OK] Conexion internet: {'DISPONIBLE (datos reales)' if has_net else 'SIN CONEXION (modo demo)'}")
    except Exception:
        print("  [ERROR] No se pudo verificar internet")

    # Verificar Telegram
    try:
        from src.alerts.telegram_alerts import _load_alerts_config
        cfg = _load_alerts_config()
        tg  = cfg.get("telegram", {})
        if tg.get("enabled") and tg.get("token") != "PEGA_AQUI_TU_TOKEN":
            print("  [OK] Telegram: CONFIGURADO (@DiegoMartinB)")
        else:
            print("  [--] Telegram: pendiente de configurar en config/alerts.yaml")
    except Exception:
        print("  [ERROR] Telegram config")

    print()
    if all_ok:
        print("  Sistema OK - ejecuta: python ARRANCAR.py")
    else:
        print("  Errores encontrados - ejecuta: pip install -r requirements.txt")
    print()


def main():
    parser = argparse.ArgumentParser(description="Market Analyzer v5 - @DiegoMartinB")
    parser.add_argument("mode", nargs="?", default="analysis",
                        choices=["analysis","dashboard","test","paper","scheduler"])
    parser.add_argument("--demo", action="store_true",
                        help="Usar datos sinteticos (sin internet)")
    args = parser.parse_args()

    if args.mode == "dashboard":
        run_dashboard()
    elif args.mode == "test":
        run_test()
    elif args.mode == "paper":
        from paper_trading import run_paper_trading
        run_paper_trading()
    elif args.mode == "scheduler":
        from scheduler import main as sm
        sm()
    else:
        run_analysis(demo_mode=args.demo)


if __name__ == "__main__":
    main()
