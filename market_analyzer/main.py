"""
main.py  Orquestador principal del Market Analyzer.

Flujo completo:
  1. Descarga datos de precios y macro
  2. Calcula indicadores técnicos
  3. Detecta régimen de mercado
  4. Genera señales LONG/SHORT/NEUTRAL
  5. Construye escenarios con probabilidades
  6. Ejecuta backtesting sobre activo benchmark
  7. Calcula correlaciones
  8. Genera informe HTML

Uso:
  python main.py                        # Pipeline completo
  python main.py --no-backtest          # Sin backtesting (más rápido)
  python main.py --tickers SPY QQQ GLD  # Solo esos tickers
"""
import argparse
import sys
import time
from pathlib import Path

# Asegurar que src/ está en el path
sys.path.insert(0, str(Path(__file__).parent))

from src.logger import get_logger
from src.config_loader import get_all_tickers, get_tickers_by_category, get_params
from src.ingestion.downloaders import download_prices, get_price_matrix, get_returns_matrix
from src.ingestion.macro_data import download_macro_data, build_macro_score, get_macro_context
from src.features.technical import compute_all_indicators, detect_divergences
from src.analysis.regime_detector import detect_regime_rules, get_current_regime
from src.analysis.signal_engine import generate_signals_batch
from src.analysis.scenario_builder import build_scenarios
from src.analysis.correlation_engine import (
    compute_correlation_matrix,
    find_high_correlation_pairs,
    get_rolling_correlation,
)
from src.backtesting.backtest_runner import run_backtest, signals_to_series
from src.reporting.report_generator import generate_html_report

logger = get_logger(__name__)


def run_pipeline(
    tickers: list = None,
    run_backtest: bool = True,
    backtest_ticker: str = "SPY",
    use_cache: bool = True,
    lookback_years: int = 5,
) -> dict:
    """
    Ejecuta el pipeline completo de análisis de mercado.

    Returns:
        Dict con todos los resultados del análisis.
    """
    start_time = time.time()
    params = get_params()

    logger.info("=" * 60)
    logger.info("MARKET ANALYZER  INICIANDO PIPELINE")
    logger.info("=" * 60)

    #  PASO 1: Tickers 
    if tickers is None:
        tickers = get_all_tickers()
    logger.info(f"Universo de activos: {len(tickers)} tickers")

    #  PASO 2: Descargar precios 
    logger.info("\n[1/7] Descargando datos de precios...")
    price_data = download_prices(
        tickers,
        lookback_years=lookback_years,
        use_cache=use_cache,
    )
    if not price_data:
        logger.error("No se pudieron descargar datos de precios. Abortando.")
        return {}
    logger.info(f"   {len(price_data)} tickers descargados correctamente")

    #  PASO 3: Datos macro 
    logger.info("\n[2/7] Descargando datos macroeconómicos...")
    macro_data = download_macro_data(
        lookback_years=lookback_years,
        use_cache=use_cache,
    )
    macro_score_series = build_macro_score(macro_data)
    macro_ctx = get_macro_context(macro_data)
    current_macro_score = float(macro_score_series.iloc[-1]) if len(macro_score_series) > 0 else 50.0
    logger.info(f"   Macro score actual: {current_macro_score:.1f}/100")

    #  PASO 4: Indicadores técnicos 
    logger.info("\n[3/7] Calculando indicadores técnicos...")
    indicators_data = {}
    for ticker, df in price_data.items():
        try:
            df_ind = compute_all_indicators(df)
            df_ind = detect_divergences(df_ind)
            indicators_data[ticker] = df_ind
        except Exception as e:
            logger.warning(f"  Error en indicadores para {ticker}: {e}")
    logger.info(f"   Indicadores calculados para {len(indicators_data)} activos")

    #  PASO 5: Régimen de mercado 
    logger.info("\n[4/7] Detectando régimen de mercado...")
    vix_series = macro_data.get("vix", None)

    # Usar SPY como proxy del mercado para el régimen
    benchmark_df = indicators_data.get("SPY", indicators_data.get(list(indicators_data.keys())[0]))
    regime_info = get_current_regime(benchmark_df, vix_series)
    logger.info(f"   Régimen actual: {regime_info['regime']} {regime_info['emoji']}")

    #  PASO 6: Señales 
    logger.info("\n[5/7] Generando señales de inversión...")
    signals = generate_signals_batch(price_data, indicators_data, macro_score_series)
    long_count = sum(1 for s in signals if s["signal"] in ["LONG", "STRONG_LONG"])
    short_count = sum(1 for s in signals if s["signal"] in ["SHORT", "STRONG_SHORT"])
    neutral_count = sum(1 for s in signals if s["signal"] == "NEUTRAL")
    logger.info(f"   {long_count} LONG | {short_count} SHORT | {neutral_count} NEUTRAL")

    #  PASO 7: Escenarios 
    logger.info("\n[6/7] Construyendo escenarios de mercado...")
    avg_tech_score = (
        sum(s["tech_score"] for s in signals) / len(signals) if signals else 50.0
    )
    vix_current = float(vix_series.iloc[-1]) if vix_series is not None and len(vix_series) > 0 else None
    yc_spread = macro_ctx.get("yield_curve_spread", None)

    scenarios = build_scenarios(
        macro_score=current_macro_score,
        avg_tech_score=avg_tech_score,
        vix=vix_current,
        regime=regime_info["regime"],
        yield_curve_spread=yc_spread,
    )
    logger.info(
        f"   Escenario dominante: {scenarios[0]['name']} ({scenarios[0]['probability_pct']})"
    )

    #  PASO 8: Correlaciones 
    logger.info("\n[7/7] Calculando correlaciones...")
    price_matrix = get_price_matrix(price_data)
    returns_matrix = get_returns_matrix(price_matrix)
    corr_matrix = compute_correlation_matrix(returns_matrix, window=60)
    high_corr_pairs = find_high_correlation_pairs(corr_matrix, threshold=0.70)
    logger.info(f"   {len(high_corr_pairs)} pares con correlación > 70%")

    #  PASO 9: Backtesting (opcional) 
    backtest_results = None
    if run_backtest and backtest_ticker in indicators_data:
        logger.info(f"\n[Bonus] Ejecutando backtesting sobre {backtest_ticker}...")
        bt_df = indicators_data[backtest_ticker]
        bt_signals = signals_to_series(bt_df)
        backtest_results = run_backtest(
            price_series=price_data[backtest_ticker]["Close"],
            signals=bt_signals,
            initial_capital=params["backtesting"]["initial_capital"],
        )
        if backtest_results and "metrics" in backtest_results:
            m = backtest_results["metrics"]
            logger.info(
                f"   Sharpe: {m.get('sharpe_ratio', 0):.2f} | "
                f"CAGR: {m.get('cagr', 0)*100:.1f}% | "
                f"MaxDD: {m.get('max_drawdown', 0)*100:.1f}%"
            )

    #  PASO 10: Informe HTML 
    logger.info("\n[Output] Generando informe HTML...")
    html = generate_html_report(
        signals=signals,
        scenarios=scenarios,
        regime_info=regime_info,
        macro_score=current_macro_score,
        macro_ctx=macro_ctx,
        backtest_results=backtest_results,
        backtest_ticker=backtest_ticker,
        high_corr_pairs=high_corr_pairs[:10],
        save=True,
    )

    elapsed = time.time() - start_time
    logger.info(f"\n{'=' * 60}")
    logger.info(f"PIPELINE COMPLETADO en {elapsed:.1f}s")
    logger.info(f"Informe: reports/market_report_latest.html")
    logger.info("=" * 60)

    return {
        "price_data": price_data,
        "macro_data": macro_data,
        "macro_score": current_macro_score,
        "macro_ctx": macro_ctx,
        "indicators_data": indicators_data,
        "regime_info": regime_info,
        "signals": signals,
        "scenarios": scenarios,
        "corr_matrix": corr_matrix,
        "high_corr_pairs": high_corr_pairs,
        "backtest_results": backtest_results,
    }


def print_summary(results: dict) -> None:
    """Imprime resumen en consola."""
    if not results:
        return

    print("\n" + "=" * 60)
    print("  MARKET ANALYZER  RESUMEN")
    print("=" * 60)

    # Macro
    print(f"\n[MACRO] MACRO SCORE: {results['macro_score']:.0f}/100")
    ctx = results["macro_ctx"]
    if "vix" in ctx:
        print(f"   VIX: {ctx['vix']} ({ctx.get('vix_regime', '')})")
    if "yield_10y" in ctx:
        print(f"   Yield 10Y: {ctx['yield_10y']}%")
    if "yield_curve_status" in ctx:
        print(f"   Curva de tipos: {ctx['yield_curve_status']} ({ctx.get('yield_curve_spread', '')}%)")

    # Régimen
    ri = results["regime_info"]
    print(f"\n{ri['emoji']} RÉGIMEN: {ri['regime']}")
    print(f"   {ri['description']}")

    # Top señales
    print("\n[SENALES] TOP SEÑALES:")
    for sig in results["signals"][:8]:
        score_bar = "#" * int(sig["score"] / 10) + "." * (10 - int(sig["score"] / 10))
        print(f"   {sig['ticker']:6s} {sig['signal_label']:20s} [{score_bar}] {sig['score']:.0f}/100")

    # Escenarios
    print("\n[TARGET] ESCENARIOS:")
    for sc in results["scenarios"]:
        bar = "#" * int(sc["probability"] * 20)
        print(f"   {sc['emoji']} {sc['name']:30s} {sc['probability_pct']:4s} {bar}")

    # Backtesting
    if results.get("backtest_results") and "metrics" in results["backtest_results"]:
        m = results["backtest_results"]["metrics"]
        print(f"\n[UP] BACKTESTING (SPY):")
        print(f"   CAGR:       {m.get('cagr', 0)*100:.1f}%  (B&H: {m.get('benchmark_cagr', 0)*100:.1f}%)")
        print(f"   Sharpe:     {m.get('sharpe_ratio', 0):.2f}  (B&H: {m.get('benchmark_sharpe', 0):.2f})")
        print(f"   Max DrawD:  {m.get('max_drawdown', 0)*100:.1f}%")
        print(f"   Win Rate:   {m.get('win_rate', 0)*100:.0f}%")
        print(f"   P. Factor:  {m.get('profit_factor', 0):.2f}")

    print("\n" + "=" * 60)
    print("  Informe completo: reports/market_report_latest.html")
    print("=" * 60 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Market Analyzer  Pipeline completo")
    parser.add_argument("--tickers", nargs="+", default=None,
                        help="Lista de tickers (por defecto: todos los de config/assets.yaml)")
    parser.add_argument("--no-backtest", action="store_true",
                        help="Omitir backtesting (más rápido)")
    parser.add_argument("--no-cache", action="store_true",
                        help="Ignorar caché y re-descargar todos los datos")
    parser.add_argument("--backtest-ticker", default="SPY",
                        help="Ticker sobre el que ejecutar el backtesting (default: SPY)")
    parser.add_argument("--years", type=int, default=5,
                        help="Años de historia a descargar (default: 5)")
    args = parser.parse_args()

    results = run_pipeline(
        tickers=args.tickers,
        run_backtest=not args.no_backtest,
        backtest_ticker=args.backtest_ticker,
        use_cache=not args.no_cache,
        lookback_years=args.years,
    )
    print_summary(results)


if __name__ == "__main__":
    main()


def run_pipeline_v3(
    tickers: list = None,
    run_backtest_flag: bool = True,
    backtest_ticker: str = "SPY",
    use_cache: bool = True,
    lookback_years: int = 5,
    send_alerts: bool = True,
    send_daily_summary: bool = False,
) -> dict:
    """
    Pipeline v3  incluye calendario económico y alertas Telegram.
    """
    # Ejecutar pipeline base
    results = run_pipeline(
        tickers=tickers,
        run_backtest=run_backtest_flag,
        backtest_ticker=backtest_ticker,
        use_cache=use_cache,
        lookback_years=lookback_years,
    )
    if not results:
        return {}

    #  Calendario económico 
    logger.info("\n[+] Cargando calendario económico...")
    from src.calendar.economic_calendar import get_upcoming_events, get_risk_assessment, get_events_tomorrow
    calendar_events = get_upcoming_events(days_ahead=7, min_impact="MEDIUM")
    calendar_risk = get_risk_assessment([e for e in calendar_events if e.get("impact") == "HIGH"])
    events_tomorrow = get_events_tomorrow()

    logger.info(f"   {len(calendar_events)} eventos próximos | Riesgo semana: {calendar_risk['risk_level']}")
    if calendar_risk["risk_level"] in ("HIGH", "VERY_HIGH"):
        logger.warning(f"  [!]  {calendar_risk['recommendation']}")

    results["calendar_events"] = calendar_events
    results["calendar_risk"] = calendar_risk

    #  Escáner de oportunidades 
    logger.info("\n[+] Ejecutando escáner de oportunidades...")
    from src.scanner.opportunity_scanner import run_scanner_with_synthetic_data
    opportunities = run_scanner_with_synthetic_data(
        results["regime_info"]["regime"],
        results["macro_score"],
        top_n=12,
    )
    logger.info(f"   {len(opportunities)} oportunidades | Top: {opportunities[0]['ticker'] if opportunities else 'N/D'}")
    results["opportunities"] = opportunities

    #  Alertas Telegram 
    if send_alerts:
        logger.info("\n[+] Procesando alertas Telegram...")
        from src.alerts.telegram_alerts import check_and_send_alerts
        macro_data = results.get("macro_data", {})
        vix_series = macro_data.get("vix")
        vix_now = float(vix_series.iloc[-1]) if vix_series is not None and len(vix_series) > 0 else None

        alerts_sent = check_and_send_alerts(
            signals=results["signals"],
            regime_info=results["regime_info"],
            macro_score=results["macro_score"],
            scenarios=results["scenarios"],
            opportunities=opportunities,
            vix_current=vix_now,
            macro_events_tomorrow=events_tomorrow,
            send_daily_summary=send_daily_summary,
        )
        total_alerts = sum(alerts_sent.values())
        if total_alerts > 0:
            logger.info(f"   {total_alerts} alertas enviadas por Telegram")
        else:
            logger.info("   Sin cambios que alertar (o Telegram no configurado)")
        results["alerts_sent"] = alerts_sent

    return results
