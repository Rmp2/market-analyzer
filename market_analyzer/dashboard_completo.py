"""
dashboard_completo.py - Dashboard Market Analyzer v4 COMPLETO

Todas las paginas en un solo archivo:
  1. [HOME] Resumen ejecutivo
  2. [MACRO] Macro y regimen
  3. [SCANNER] Escaner de oportunidades
  4. [ROTACION] Rotacion sectorial
  5. [PORTFOLIO] Portfolio optimizado
  6. [UP] Backtesting
  7. [CALENDARIO] Calendario economico
  8. [TELEGRAM] Alertas Telegram
  9. [DINERO] Mis posiciones

Ejecutar: streamlit run dashboard_completo.py
"""
import sys
import os
from pathlib import Path
from datetime import datetime

# Fix encoding Windows
os.environ["PYTHONIOENCODING"] = "utf-8"
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))

st.set_page_config(
    page_title="Market Analyzer v4",
    page_icon="M",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
div[data-testid="stSidebar"] { background-color: #12151e; }
.stMetric > div { border-radius: 8px; padding: 8px !important; }
</style>
""", unsafe_allow_html=True)

SIGNAL_COLORS = {
    "STRONG_LONG": "#2ecc71", "LONG": "#27ae60",
    "NEUTRAL": "#f39c12", "SHORT": "#c0392b", "STRONG_SHORT": "#e74c3c",
}
REGIME_COLORS = {"BULL_TREND": "#2ecc71", "RANGING": "#f39c12", "BEAR_STRESS": "#e74c3c"}
REGIME_LABELS = {"BULL_TREND": "[ALCISTA]", "RANGING": "[NEUTRAL]", "BEAR_STRESS": "[BAJISTA]"}


@st.cache_data(ttl=3600, show_spinner=False)
def load_all_data():
    from src.ingestion.demo_data import generate_synthetic_market_data, generate_synthetic_macro_data
    from src.ingestion.macro_data import build_macro_score, get_macro_context
    from src.ingestion.downloaders import get_price_matrix, get_returns_matrix
    from src.features.technical import compute_all_indicators, detect_divergences
    from src.analysis.regime_detector import get_current_regime
    from src.analysis.signal_engine import generate_signals_batch
    from src.analysis.scenario_builder import build_scenarios
    from src.analysis.correlation_engine import compute_correlation_matrix, find_high_correlation_pairs
    from src.scanner.opportunity_scanner import run_scanner_with_synthetic_data
    from src.scanner.sector_rotation import run_sector_rotation_analysis, get_rotation_narrative
    from src.backtesting.backtest_runner import run_backtest, signals_to_series
    from src.backtesting.walk_forward import walk_forward_backtest, get_momentum_ranking
    from src.portfolio.optimizer import optimize_portfolio, format_portfolio_for_report
    from src.ai.market_analyst import generate_market_narrative, generate_weekly_summary
    from src.calendar.economic_calendar import get_upcoming_events, get_risk_assessment
    from src.alerts.telegram_alerts import _load_state

    try:
        price_data = generate_synthetic_market_data()
        macro_data = generate_synthetic_macro_data(price_data)
    except Exception as e:
        st.error(f"Error cargando datos: {e}")
        raise
    ms = build_macro_score(macro_data)
    ctx = get_macro_context(macro_data)
    macro = float(ms.iloc[-1])

    ind = {}
    for t, df in price_data.items():
        try:
            ind[t] = detect_divergences(compute_all_indicators(df))
        except Exception:
            pass

    vix_s = macro_data.get("vix")
    regime_info = get_current_regime(ind.get("SPY", list(ind.values())[0]), vix_s)
    signals = generate_signals_batch(price_data, ind, ms)
    signals_map = {s["ticker"]: s for s in signals}
    avg_tech = sum(s["tech_score"] for s in signals) / len(signals) if signals else 50.0
    vix_now = float(vix_s.iloc[-1]) if vix_s is not None else None
    yc = ctx.get("yield_curve_spread")
    scenarios = build_scenarios(macro, avg_tech, vix_now, regime_info["regime"], yc)

    pm = get_price_matrix(price_data)
    rm = get_returns_matrix(pm)
    corr = compute_correlation_matrix(rm, window=60)
    pairs = find_high_correlation_pairs(corr, threshold=0.70)

    opps = run_scanner_with_synthetic_data(regime_info["regime"], macro, top_n=15)
    rot = run_sector_rotation_analysis(price_data)
    rot_narr = get_rotation_narrative(rot)

    bt_df = ind.get("SPY")
    bt_sigs = signals_to_series(bt_df) if bt_df is not None else pd.Series()
    backtest = run_backtest(price_data["SPY"]["Close"], bt_sigs, 100_000) if bt_df is not None else {}

    from src.features.technical import compute_all_indicators as ci
    wf = walk_forward_backtest(price_data["SPY"]["Close"], lambda df: ci(df), train_years=2, test_months=6)
    mom_rank = get_momentum_ranking(rm, lookback_days=252)
    port = optimize_portfolio(signals, rm)
    port_rows = format_portfolio_for_report(port, signals_map)

    narrative = generate_market_narrative(
        macro, regime_info["regime"], vix_now,
        ctx.get("yield_10y"), ctx.get("yield_curve_status", ""),
        signals[:5], scenarios, rot_narr,
    )
    weekly = generate_weekly_summary(opps, rot, scenarios, macro, regime_info["regime"])
    cal_events = get_upcoming_events(days_ahead=7, min_impact="MEDIUM")
    cal_risk = get_risk_assessment([e for e in cal_events if e.get("impact") == "HIGH"])
    alert_state = _load_state()

    return {
        "price_data": price_data, "macro_data": macro_data,
        "macro_score": macro, "macro_ctx": ctx, "macro_score_series": ms,
        "indicators_data": ind, "regime_info": regime_info,
        "signals": signals, "signals_map": signals_map,
        "scenarios": scenarios, "corr_matrix": corr,
        "high_corr_pairs": pairs, "opportunities": opps,
        "rotation_data": rot, "rotation_narrative": rot_narr,
        "backtest": backtest, "wf_result": wf,
        "momentum_rank": mom_rank, "portfolio": port, "portfolio_rows": port_rows,
        "narrative": narrative, "weekly_summary": weekly,
        "vix_series": vix_s, "returns_matrix": rm,
        "calendar_events": cal_events, "calendar_risk": cal_risk,
        "alert_state": alert_state,
    }


def score_bar(score, color):
    w = int(score)
    return (f'<div style="background:#1e2130;border-radius:4px;height:6px;width:100%">'
            f'<div style="background:{color};border-radius:4px;height:6px;width:{w}%"></div></div>')


# -- Sidebar ---------------------------------------------------
with st.sidebar:
    st.markdown("## Market Analyzer v4")
    st.markdown("---")
    page = st.radio("Navegacion", [
        "[HOME] Resumen ejecutivo",
        "[MACRO] Macro y regimen",
        "[SCANNER] Escaner de oportunidades",
        "[ROTACION] Rotacion sectorial",
        "[PORTFOLIO] Portfolio optimizado",
        "[UP] Backtesting",
        "[CALENDARIO] Calendario economico",
        "[TELEGRAM] Alertas Telegram",
        "[DINERO] Mis posiciones",
        "[ALPACA] Alpaca Broker",
    ])
    st.markdown("---")
    if st.button("Actualizar datos"):
        st.cache_data.clear()
        st.rerun()
    st.caption(f"Actualizado: {datetime.now().strftime('%H:%M')}")
    st.caption("Solo uso informativo.")


with st.spinner("Cargando analisis de mercado..."):
    data = load_all_data()

macro_score  = data["macro_score"]
macro_ctx    = data["macro_ctx"]
regime_info  = data["regime_info"]
signals      = data["signals"]
scenarios    = data["scenarios"]


# ==============================================================
# PAGINA 1: RESUMEN EJECUTIVO
# ==============================================================
if page == "[HOME] Resumen ejecutivo":
    st.title("Market Analyzer v4 - Resumen Ejecutivo")
    st.caption(f"Generado el {datetime.now().strftime('%d/%m/%Y %H:%M')} | @DiegoMartinB")
    
    # Banner datos sinteticos
    st.info("MODO DEMO: Las senales usan datos sinteticos. Para datos reales ejecuta: python main.py")

    cal_risk = data["calendar_risk"]
    if cal_risk.get("risk_level") in ("HIGH", "VERY_HIGH"):
        st.warning(f"AVISO: {cal_risk['recommendation']}")

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Score Macro", f"{macro_score:.0f}/100")
    c2.metric("VIX", f"{macro_ctx.get('vix', 0):.1f}", delta=macro_ctx.get("vix_regime", ""))
    c3.metric("Yield 10Y", f"{macro_ctx.get('yield_10y', 0):.2f}%")
    c4.metric("Curva tipos", f"{macro_ctx.get('yield_curve_spread', 0):.2f}%",
              delta=macro_ctx.get("yield_curve_status", ""))
    c5.metric("Senales LONG", f"{sum(1 for s in signals if 'LONG' in s.get('signal',''))}/{len(signals)}")
    c6.metric("Oportunidades", f"{sum(1 for o in data['opportunities'] if o.get('score',0)>=70)}")

    st.markdown("---")
    col_l, col_r = st.columns([1.2, 1])

    with col_l:
        st.subheader("Regimen de mercado")
        rc = REGIME_COLORS.get(regime_info["regime"], "#888")
        rl = REGIME_LABELS.get(regime_info["regime"], "")
        st.markdown(f"""
        <div style="background:#1a1d27;border-left:4px solid {rc};border-radius:10px;padding:1rem 1.2rem;margin-bottom:1rem">
          <div style="font-weight:600;color:{rc};margin-bottom:6px">
            {rl} {regime_info['regime']}
            {f' | ADX: {regime_info.get("adx")}' if 'adx' in regime_info else ''}
          </div>
          <p style="color:#aaa;margin:0;font-size:0.88rem">{regime_info['description']}</p>
        </div>""", unsafe_allow_html=True)

        st.subheader("Escenarios")
        for sc in scenarios:
            p = sc["probability"]
            c = sc["color"]
            st.markdown(f"""
            <div style="display:flex;align-items:center;gap:10px;margin-bottom:7px;
                        background:#1a1d27;border-radius:8px;padding:9px 12px">
              <span style="font-weight:500;min-width:200px;font-size:0.88rem">{sc['name']}</span>
              <div style="flex:1;background:#0d0f17;border-radius:4px;height:7px">
                <div style="background:{c};width:{p*100:.0f}%;height:7px;border-radius:4px"></div>
              </div>
              <span style="font-weight:600;color:{c};min-width:38px;text-align:right">{sc['probability_pct']}</span>
            </div>""", unsafe_allow_html=True)

        st.subheader("Top oportunidades")
        for opp in data["opportunities"][:5]:
            sc_val = opp.get("score", 50)
            col_opp = "#2ecc71" if sc_val >= 72 else "#f39c12"
            icon = "***" if sc_val >= 72 else "** "
            st.markdown(f"""
            <div style="display:flex;justify-content:space-between;align-items:center;
                        background:#1a1d27;border-radius:8px;padding:8px 12px;margin-bottom:6px;
                        border-left:3px solid {col_opp}">
              <span style="font-weight:600">{opp['ticker']}</span>
              <span style="font-size:0.8rem;color:#aaa">{opp['name'][:18]}</span>
              <span style="color:{col_opp};font-weight:600">{sc_val:.0f}/100</span>
              <span style="font-size:0.8rem;color:#2ecc71">TP: ${opp['price']['target_1']}</span>
            </div>""", unsafe_allow_html=True)

    with col_r:
        st.subheader("Analisis de mercado")
        for para in data["narrative"].split("\n\n"):
            if para.strip():
                st.markdown(f'<p style="font-size:0.87rem;color:#ccc;line-height:1.6">{para.strip()}</p>',
                            unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("Todas las senales")
    for s in signals:
        sc_val = s.get("score", 50)
        sig    = s.get("signal", "NEUTRAL")
        col    = SIGNAL_COLORS.get(sig, "#888")
        c1, c2, c3, c4, c5, c6 = st.columns([1, 2.2, 2, 1.5, 1.5, 1.5])
        c1.markdown(f"**{s['ticker']}**")
        c2.markdown(f'<span style="color:{col};font-size:0.83rem">{s.get("signal_label","")}</span>',
                    unsafe_allow_html=True)
        c3.markdown(score_bar(sc_val, col), unsafe_allow_html=True)
        conc = s.get("concordance_pct", 0)
        c4.markdown(f'<span style="font-size:0.8rem">**${s["price"]["current"]}** | Conc:{conc:.0f}%</span>',
                    unsafe_allow_html=True)
        c5.markdown(f'<span style="font-size:0.8rem;color:#e74c3c">SL ${s["price"]["stop_loss"]}</span>',
                    unsafe_allow_html=True)
        c6.markdown(f'<span style="font-size:0.8rem;color:#2ecc71">TP ${s["price"]["target"]}</span>',
                    unsafe_allow_html=True)


# ==============================================================
# PAGINA 2: MACRO Y REGIMEN
# ==============================================================
elif page == "[MACRO] Macro y regimen":
    st.title("Analisis Macroeconomico y Regimen")

    ms_series = data["macro_score_series"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ms_series.index, y=ms_series.values, mode="lines",
                             line=dict(color="#3498db", width=2), name="Macro Score",
                             fill="tozeroy", fillcolor="rgba(52,152,219,0.1)"))
    fig.add_hline(y=65, line_dash="dash", line_color="#2ecc71", annotation_text="Bullish")
    fig.add_hline(y=40, line_dash="dash", line_color="#e74c3c", annotation_text="Bearish")
    fig.update_layout(title="Score Macroeconomico Historico",
                      yaxis=dict(range=[0, 100], title="Score"),
                      plot_bgcolor="#0d0f17", paper_bgcolor="#0d0f17",
                      font=dict(color="#ccc"), height=300, margin=dict(t=40, b=20))
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Curva de tipos (10Y - 3M)")
        yc_s = data["macro_data"].get("yield_curve_spread")
        if yc_s is not None:
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(x=yc_s.index, y=yc_s.values, mode="lines",
                                      line=dict(color="#f39c12", width=2)))
            fig2.add_hline(y=0, line_color="#e74c3c", line_dash="dash",
                           annotation_text="Inversion = Recesion")
            fig2.update_layout(plot_bgcolor="#0d0f17", paper_bgcolor="#0d0f17",
                               font=dict(color="#ccc"), height=260,
                               margin=dict(t=20, b=20), yaxis_title="Spread (%)")
            st.plotly_chart(fig2, use_container_width=True)

    with col2:
        st.subheader("VIX - Volatilidad implicita")
        vix_s = data["macro_data"].get("vix")
        if vix_s is not None:
            fig3 = go.Figure()
            fig3.add_trace(go.Scatter(x=vix_s.index, y=vix_s.values, mode="lines",
                                      line=dict(color="#9b59b6", width=1.5)))
            fig3.add_hrect(y0=0, y1=15, fillcolor="rgba(46,204,113,0.08)", line_width=0)
            fig3.add_hrect(y0=25, y1=100, fillcolor="rgba(231,76,60,0.08)", line_width=0)
            fig3.update_layout(plot_bgcolor="#0d0f17", paper_bgcolor="#0d0f17",
                               font=dict(color="#ccc"), height=260,
                               margin=dict(t=20, b=20), yaxis_title="VIX")
            st.plotly_chart(fig3, use_container_width=True)

    st.subheader("Distribucion del regimen historico")
    reg_series = regime_info.get("regime_series")
    if reg_series is not None:
        rc_counts = reg_series.value_counts()
        fig4 = go.Figure(go.Bar(
            x=rc_counts.index.tolist(), y=rc_counts.values.tolist(),
            marker_color=[REGIME_COLORS.get(r, "#888") for r in rc_counts.index],
        ))
        fig4.update_layout(plot_bgcolor="#0d0f17", paper_bgcolor="#0d0f17",
                           font=dict(color="#ccc"), height=250, margin=dict(t=20, b=20))
        st.plotly_chart(fig4, use_container_width=True)


# ==============================================================
# PAGINA 3: ESCANER DE OPORTUNIDADES
# ==============================================================
elif page == "[SCANNER] Escaner de oportunidades":
    st.title("Escaner de Oportunidades")
    st.caption(f"Universo: 80+ activos | Regimen: {regime_info['regime']} | Macro: {macro_score:.0f}/100")

    opps = data["opportunities"]
    if not opps:
        st.warning("Sin oportunidades detectadas.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Oportunidades", len(opps))
        c2.metric("Score medio", f"{np.mean([o['score'] for o in opps]):.1f}/100")
        c3.metric("Mejor score", f"{opps[0]['score']:.1f}/100")
        c4.metric("Activo top", opps[0]["ticker"])

        st.markdown("---")
        for i, opp in enumerate(opps):
            with st.expander(
                f"{'***' if opp['score']>=72 else '** ' if opp['score']>=60 else '*  '} "
                f"{opp['ticker']} - {opp['name']}  |  Score: {opp['score']:.0f}/100  |  {opp['sector']}",
                expanded=(i < 3),
            ):
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.markdown("**Niveles de precio**")
                    st.markdown(f"Entrada: **${opp['price']['current']}**")
                    st.markdown(f"Stop-loss: ${opp['price']['stop_loss']} (-{opp['price']['risk_pct']}%)")
                    st.markdown(f"Target 1: ${opp['price']['target_1']} (+{opp['price']['reward_1_pct']}%)")
                    st.markdown(f"Target 2: ${opp['price']['target_2']}")
                    st.markdown(f"Ratio R:R: **{opp['price']['risk_reward']:.1f}:1**")
                with col2:
                    st.markdown("**Indicadores tecnicos**")
                    t = opp["technicals"]
                    st.markdown(f"RSI: {t.get('rsi', 'N/D')}")
                    st.markdown(f"ADX: {t.get('adx', 'N/D')}")
                    st.markdown(f"Retorno 1 mes: {t.get('ret_1m', 0):+.1f}%")
                    st.markdown(f"Retorno 3 meses: {t.get('ret_3m', 0):+.1f}%")
                with col3:
                    st.markdown("**Senales positivas**")
                    for r in opp.get("reasons", [])[:4]:
                        st.markdown(f"+ {r}")
                    if opp.get("warnings"):
                        st.markdown("**Riesgos**")
                        for w in opp.get("warnings", [])[:2]:
                            st.markdown(f"! {w}")

        st.markdown("---")
        st.subheader("Mapa Score vs RSI")
        df_plot = pd.DataFrame([{
            "ticker": o["ticker"], "score": o["score"],
            "rsi": o["technicals"].get("rsi", 50),
            "ret_1m": o["technicals"].get("ret_1m", 0),
            "sector": o["sector"],
        } for o in opps])
        fig = px.scatter(df_plot, x="rsi", y="score", text="ticker",
                         color="sector", size=[abs(r)+5 for r in df_plot["ret_1m"]],
                         color_discrete_sequence=px.colors.qualitative.Set2)
        fig.add_vline(x=30, line_dash="dash", line_color="#2ecc71")
        fig.add_vline(x=70, line_dash="dash", line_color="#e74c3c")
        fig.add_hline(y=60, line_dash="dash", line_color="#f39c12")
        fig.update_traces(textposition="top center", textfont_size=10)
        fig.update_layout(plot_bgcolor="#0d0f17", paper_bgcolor="#0d0f17",
                          font=dict(color="#ccc"), height=400,
                          xaxis_title="RSI", yaxis_title="Score Oportunidad")
        st.plotly_chart(fig, use_container_width=True)


# ==============================================================
# PAGINA 4: ROTACION SECTORIAL
# ==============================================================
elif page == "[ROTACION] Rotacion sectorial":
    st.title("Rotacion Sectorial (RRG)")
    rot = data["rotation_data"]
    rot_narr = data["rotation_narrative"]

    if rot_narr:
        st.info(rot_narr.get("rotation_signal", "Sin datos de rotacion"))

    if not rot:
        st.warning("Datos de rotacion no disponibles con los activos actuales.")
        st.info("Para ver rotacion sectorial necesitas los ETFs sectoriales (XLK, XLF, XLV...) en los datos.")
    else:
        df_rrg = pd.DataFrame(rot)
        qc = {"LEADING": "#2ecc71", "IMPROVING": "#3498db",
              "WEAKENING": "#f39c12", "LAGGING": "#e74c3c"}
        fig = go.Figure()
        for quad, color in qc.items():
            mask = df_rrg["quadrant"] == quad
            subset = df_rrg[mask]
            if not subset.empty:
                fig.add_trace(go.Scatter(
                    x=subset["rs_value"], y=subset["rs_momentum"],
                    mode="markers+text", text=subset["ticker"],
                    textposition="top center",
                    marker=dict(color=color, size=14),
                    name=quad,
                ))
        fig.add_vline(x=0, line_color="#444", line_width=1)
        fig.add_hline(y=0, line_color="#444", line_width=1)
        fig.update_layout(
            title="Relative Rotation Graph - Sectores vs SPY",
            xaxis_title="RS Ratio", yaxis_title="RS Momentum",
            plot_bgcolor="#0d0f17", paper_bgcolor="#0d0f17",
            font=dict(color="#ccc"), height=450,
        )
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Detalle por sector")
        for r in rot:
            c = qc.get(r["quadrant"], "#888")
            c1, c2, c3, c4, c5, c6 = st.columns([1, 2, 1.5, 1.2, 1.2, 1.5])
            c1.markdown(f"**{r['ticker']}**")
            c2.markdown(r["sector"])
            c3.markdown(f'<span style="color:{c}">{r["quadrant_label"]}</span>', unsafe_allow_html=True)
            c4.markdown(f"{r['ret_1m']:+.1f}% (1m)")
            c5.markdown(f"{r['ret_vs_spy_1m']:+.1f}% vs SPY")
            c6.markdown(f'<span style="color:{c};font-weight:600">{r["action"]}</span>', unsafe_allow_html=True)


# ==============================================================
# PAGINA 5: PORTFOLIO OPTIMIZADO
# ==============================================================
elif page == "[PORTFOLIO] Portfolio optimizado":
    st.title("Portfolio Optimizado")
    port = data["portfolio"]
    port_rows = data["portfolio_rows"]

    if not port.get("weights"):
        st.warning("No hay suficientes senales LONG para optimizar.")
    else:
        m = port.get("metrics", {})
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Posiciones", port["n_positions"])
        c2.metric("Retorno esperado", f"{m.get('expected_return',0)*100:.1f}%")
        c3.metric("Volatilidad", f"{m.get('expected_volatility',0)*100:.1f}%")
        c4.metric("Sharpe estimado", f"{m.get('sharpe_ratio',0):.2f}")
        c5.metric("Div. Ratio", f"{m.get('diversification_ratio',1):.2f}")

        st.markdown("---")
        col1, col2 = st.columns([1, 1.5])

        with col1:
            st.subheader("Asignacion de pesos")
            weights = port["weights"]
            cash = port.get("cash_weight", 0)
            labels = list(weights.keys()) + (["CASH"] if cash > 0.01 else [])
            values = list(weights.values()) + ([cash] if cash > 0.01 else [])
            colors = ["#2ecc71","#27ae60","#1abc9c","#16a085","#3498db","#2980b9","#888"]
            fig = go.Figure(go.Pie(labels=labels, values=values, hole=0.45,
                                   marker=dict(colors=colors[:len(labels)]),
                                   textfont=dict(size=13)))
            fig.update_layout(plot_bgcolor="#0d0f17", paper_bgcolor="#0d0f17",
                              font=dict(color="#ccc"), height=350)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("Posiciones detalladas")
            for row in port_rows:
                sc_col = SIGNAL_COLORS.get(row["signal"], "#888")
                r1, r2, r3, r4, r5 = st.columns([1, 1, 1.5, 1.5, 1.5])
                r1.markdown(f"**{row['ticker']}**")
                r2.markdown(f"**{row['weight_pct']}**")
                r3.markdown(f'<span style="color:{sc_col};font-size:0.82rem">{row["signal"]}</span>',
                            unsafe_allow_html=True)
                r4.markdown(f'<span style="font-size:0.82rem;color:#e74c3c">SL: ${row["stop"]}</span>',
                            unsafe_allow_html=True)
                r5.markdown(f'<span style="font-size:0.82rem;color:#2ecc71">TP: ${row["target"]}</span>',
                            unsafe_allow_html=True)

        st.markdown("---")
        st.subheader("Ranking de momentum (12 meses)")
        mr = data.get("momentum_rank")
        if mr is not None and not mr.empty:
            winners = mr[mr["signal"] == "WINNER"].head(8)
            losers  = mr[mr["signal"] == "LOSER"].tail(5)
            col_w, col_l = st.columns(2)
            with col_w:
                st.markdown("**Winners (momentum positivo)**")
                for _, row in winners.iterrows():
                    st.markdown(f"+ **{row['ticker']}** -- {row['momentum_12m']*100:+.1f}% (12m)")
            with col_l:
                st.markdown("**Losers (momentum negativo)**")
                for _, row in losers.iterrows():
                    st.markdown(f"- **{row['ticker']}** -- {row['momentum_12m']*100:+.1f}% (12m)")


# ==============================================================
# PAGINA 6: BACKTESTING
# ==============================================================
elif page == "[UP] Backtesting":
    st.title("Backtesting y Validacion Estrategica")

    bt = data.get("backtest", {})
    wf = data.get("wf_result", {})

    if bt and "metrics" in bt:
        m = bt["metrics"]
        st.subheader("Backtest simple - SPY (5 anos)")
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        c1.metric("CAGR", f"{m.get('cagr',0)*100:+.1f}%",
                  delta=f"B&H: {m.get('benchmark_cagr',0)*100:+.1f}%")
        c2.metric("Sharpe", f"{m.get('sharpe_ratio',0):.2f}",
                  delta=f"B&H: {m.get('benchmark_sharpe',0):.2f}")
        c3.metric("Max Drawdown", f"{m.get('max_drawdown',0)*100:.1f}%")
        c4.metric("Win Rate", f"{m.get('win_rate',0)*100:.0f}%")
        c5.metric("Profit Factor", f"{m.get('profit_factor',0):.2f}")
        c6.metric("Capital final", f"${m.get('final_equity',100000):,.0f}")

        if "equity_curve" in bt and "benchmark_equity" in bt:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=bt["equity_curve"].index, y=bt["equity_curve"].values,
                                     mode="lines", name="Estrategia",
                                     line=dict(color="#3498db", width=2)))
            fig.add_trace(go.Scatter(x=bt["benchmark_equity"].index, y=bt["benchmark_equity"].values,
                                     mode="lines", name="Buy & Hold SPY",
                                     line=dict(color="#888", width=1.5, dash="dot")))
            fig.update_layout(title="Equity Curve - Estrategia vs Buy & Hold",
                              plot_bgcolor="#0d0f17", paper_bgcolor="#0d0f17",
                              font=dict(color="#ccc"), height=350,
                              yaxis_title="Valor ($)", legend=dict(orientation="h"))
            st.plotly_chart(fig, use_container_width=True)

    if wf and "windows" in wf and wf["windows"]:
        st.markdown("---")
        st.subheader("Walk-Forward Validation (out-of-sample)")
        cons = wf.get("consistency", {})
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Ventanas testadas", cons.get("windows_tested", 0))
        c2.metric("Ventanas rentables", f"{cons.get('pct_profitable_windows',0):.0f}%")
        c3.metric("Sharpe medio (OOS)", f"{cons.get('avg_sharpe',0):.2f}")
        c4.metric("Consistencia Sharpe+", f"{cons.get('sharpe_consistency',0):.0f}%")

        df_w = pd.DataFrame(wf["windows"])
        colors_bt = ["#2ecc71" if c > 0 else "#e74c3c" for c in df_w["cagr"]]
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(x=df_w["window"].astype(str), y=df_w["cagr"]*100,
                              marker_color=colors_bt, name="CAGR por ventana"))
        fig2.add_hline(y=0, line_color="#888")
        fig2.update_layout(title="CAGR por ventana (out-of-sample)",
                           plot_bgcolor="#0d0f17", paper_bgcolor="#0d0f17",
                           font=dict(color="#ccc"), height=300,
                           yaxis_title="CAGR (%)", xaxis_title="Ventana")
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("---")
    st.subheader("Resumen ejecutivo semanal")
    st.info(data.get("weekly_summary", "Sin datos."))


# ==============================================================
# PAGINA 7: CALENDARIO ECONOMICO
# ==============================================================
elif page == "[CALENDARIO] Calendario economico":
    st.title("Calendario Economico")
    cal_risk = data["calendar_risk"]
    events   = data["calendar_events"]

    risk_colors = {"VERY_HIGH": "#e74c3c", "HIGH": "#f39c12",
                   "MEDIUM": "#3498db", "LOW": "#2ecc71"}
    rc = risk_colors.get(cal_risk.get("risk_level", "LOW"), "#888")
    st.markdown(f"""
    <div style="background:#1a1d27;border-left:4px solid {rc};border-radius:10px;
                padding:1rem 1.2rem;margin-bottom:1.5rem">
      <div style="font-weight:600;color:{rc};margin-bottom:4px">
        Nivel de riesgo macro esta semana: {cal_risk.get('risk_level','LOW')}
      </div>
      <div style="color:#aaa;font-size:0.88rem">{cal_risk.get('recommendation','')}</div>
    </div>""", unsafe_allow_html=True)

    if not events:
        st.info("Sin eventos relevantes en los proximos 7 dias.")
    else:
        from itertools import groupby
        events_sorted = sorted(events, key=lambda x: x.get("date", ""))
        for date_str, group in groupby(events_sorted, key=lambda x: x.get("date", "")):
            try:
                from datetime import datetime as dt
                day = dt.strptime(date_str, "%Y-%m-%d").strftime("%A %d/%m")
            except Exception:
                day = date_str
            st.markdown(f"### {day}")
            for ev in group:
                imp   = ev.get("impact", "LOW")
                icon  = "[!!]" if imp == "HIGH" else "[!] " if imp == "MEDIUM" else "[ ] "
                fore  = f" | Prev: {ev['forecast']}" if ev.get("forecast") else ""
                c1, c2, c3, c4 = st.columns([0.6, 0.4, 3, 1.5])
                c1.markdown(f"**{ev.get('time','?')}h**")
                c2.markdown(icon)
                c3.markdown(f"**{ev.get('name','?')}** ({ev.get('country','?')})")
                c4.markdown(fore)
            st.markdown("---")

    st.subheader("Reglas de gestion ante eventos")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**Antes del evento [!!]**")
        st.markdown("- Reducir posicion 30-50%")
        st.markdown("- Ampliar stops")
        st.markdown("- No abrir posiciones nuevas")
    with col2:
        st.markdown("**Durante el evento**")
        st.markdown("- No operar 15 min antes/despues")
        st.markdown("- El mercado puede moverse 1-3%")
        st.markdown("- Spreads amplios = peor ejecucion")
    with col3:
        st.markdown("**Despues del evento**")
        st.markdown("- Esperar 30 min de digestion")
        st.markdown("- Revisar senales del sistema")
        st.markdown("- Si dato sorprende, hay continuacion")


# ==============================================================
# PAGINA 8: ALERTAS TELEGRAM
# ==============================================================
elif page == "[TELEGRAM] Alertas Telegram":
    st.title("Configuracion de Alertas Telegram")
    st.caption("Usuario configurado: @DiegoMartinB")

    from src.alerts.telegram_alerts import _load_alerts_config, send_test_alert
    cfg        = _load_alerts_config()
    tg         = cfg.get("telegram", {})
    is_configured = bool(tg.get("token","")) and tg.get("token") != "PEGA_AQUI_TU_TOKEN"
    is_enabled    = tg.get("enabled", False) and is_configured

    status_color = "#2ecc71" if is_enabled else "#f39c12"
    status_text  = "ACTIVO" if is_enabled else "SIN CONFIGURAR"
    st.markdown(f"""
    <div style="background:#1a1d27;border-left:4px solid {status_color};
                border-radius:10px;padding:1rem 1.2rem;margin-bottom:1.5rem">
      <div style="font-weight:600;color:{status_color};margin-bottom:4px">
        Estado: {status_text}
      </div>
      <div style="color:#aaa;font-size:0.88rem">
        {'Las alertas se envian automaticamente a @DiegoMartinB' if is_enabled
         else 'Sigue los pasos de abajo para activar las alertas en tu movil'}
      </div>
    </div>""", unsafe_allow_html=True)

    with st.expander("Como configurar (3 pasos, 5 minutos)", expanded=not is_enabled):
        st.markdown("""
**Paso 1 - Crear el bot:**
1. Abre Telegram y busca **@BotFather**
2. Escribe `/newbot`
3. Nombre: `Market Analyzer Diego`
4. Username: `market_diego_bot` (debe acabar en bot)
5. Copia el **TOKEN** que te da

**Paso 2 - Obtener tu Chat ID:**
1. Busca **@userinfobot** en Telegram
2. Escribele cualquier cosa
3. Copia el numero **Id** que te responde

**Paso 3 - Activar:**

Abre el archivo `config/alerts.yaml` con el Bloc de notas y rellena:
```
telegram:
  enabled: true
  token: "TU_TOKEN_AQUI"
  chat_id: "TU_CHAT_ID_AQUI"
```

Luego en la terminal ejecuta:
```
python setup_telegram.py
```
Recibiras un mensaje de prueba en @DiegoMartinB
        """)

    st.subheader("Tipos de alertas")
    alertas = [
        ("[^^] Senal LONG/SHORT",        "Cuando un activo cambia a senal accionable"),
        ("[REGIMEN] Cambio de regimen",   "BULL -> RANGING -> BEAR"),
        ("[!] VIX spike",                 "Cuando VIX supera 25 o 32"),
        ("[***] Oportunidad del scanner", "Score mayor de 72 detectado por primera vez"),
        ("[STOP] Stop o target",          "Cuando una posicion toca el nivel de salida"),
        ("[CALENDARIO] Eventos manana",   "Recordatorio de eventos HIGH impact"),
        ("[CHART] Resumen diario",        "Cada manana a las 8:30h"),
    ]
    for icon, desc in alertas:
        c1, c2 = st.columns([1, 4])
        c1.markdown(f"**{icon}**")
        c2.markdown(desc)

    if is_enabled:
        if st.button("Enviar alerta de prueba a @DiegoMartinB"):
            result = send_test_alert()
            if result:
                st.success("Mensaje enviado correctamente")
            else:
                st.error("Error enviando. Revisa token y chat_id en config/alerts.yaml")


# ==============================================================
# PAGINA 9: MIS POSICIONES
# ==============================================================
elif page == "[DINERO] Mis posiciones":
    st.title("Mis Posiciones - Tracker de Portfolio")

    from src.tracking.position_tracker import PositionTracker
    tracker  = PositionTracker()
    open_pos = tracker.get_open_positions()
    closed   = tracker.get_closed_positions()

    if not open_pos and not closed:
        st.info("No tienes posiciones registradas.")
        if st.button("Cargar posiciones de ejemplo"):
            tracker.add_demo_positions()
            st.rerun()
    else:
        summary = tracker.get_portfolio_summary(initial_capital=100_000)
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("P&L Total",         f"${summary['total_pnl']:+,.0f}",
                  delta=f"{summary['total_pnl_pct']:+.1f}%")
        c2.metric("No realizado",      f"${summary['unrealized_pnl']:+,.0f}")
        c3.metric("Realizado",         f"${summary['realized_pnl']:+,.0f}")
        c4.metric("Win Rate",          f"{summary['win_rate']:.0f}%")
        c5.metric("Exposicion",        f"{summary['exposure_pct']:.0f}%")

        st.markdown("---")
        if open_pos:
            st.subheader(f"Posiciones abiertas ({len(open_pos)})")
            for pos in open_pos:
                pnl     = pos["unrealized_pnl_pct"]
                pnl_col = "#2ecc71" if pnl >= 0 else "#e74c3c"
                with st.expander(
                    f"{'[UP]' if pnl>=0 else '[DOWN]'} {pos['ticker']} - {pos['direction']} - "
                    f"P&L: {pnl:+.1f}% (${pos['unrealized_pnl_amount']:+,.0f})",
                    expanded=True
                ):
                    c1, c2, c3 = st.columns(3)
                    with c1:
                        st.markdown("**Detalles**")
                        st.markdown(f"Entrada: **${pos['entry_price']}** x {pos['shares']}")
                        st.markdown(f"Precio actual: **${pos.get('current_price', pos['entry_price'])}**")
                        st.markdown(f"Dias abierta: {pos['days_open']}")
                        st.markdown(f"Invertido: ${pos['invested_amount']:,.0f}")
                    with c2:
                        st.markdown("**Niveles**")
                        st.markdown(f"Stop-loss: ${pos['stop_loss']}")
                        st.markdown(f"Target: ${pos['target']}")
                    with c3:
                        st.markdown("**P&L**")
                        st.markdown(
                            f'<span style="font-size:1.4rem;color:{pnl_col};font-weight:600">'
                            f'{pnl:+.1f}%</span>', unsafe_allow_html=True)
                        if pos.get("notes"):
                            st.caption(pos["notes"])

        if closed:
            st.markdown("---")
            st.subheader(f"Historial ({len(closed)} posiciones cerradas)")
            for pos in closed[:10]:
                pnl = pos.get("realized_pnl_pct", 0)
                icon = "[OK]" if pnl >= 0 else "[X]"
                c1, c2, c3, c4, c5 = st.columns([1, 1, 1.5, 1.5, 1.5])
                c1.markdown(f"{icon} **{pos['ticker']}**")
                c2.markdown(pos["direction"])
                c3.markdown(f"${pos['entry_price']} -> ${pos.get('exit_price','?')}")
                col_pnl = "#2ecc71" if pnl >= 0 else "#e74c3c"
                c4.markdown(f'<span style="color:{col_pnl};font-weight:600">{pnl:+.1f}%</span>',
                            unsafe_allow_html=True)
                c5.markdown(pos.get("exit_reason", "MANUAL"))

    st.markdown("---")
    st.subheader("Registrar nueva posicion")
    with st.form("new_pos"):
        c1, c2, c3 = st.columns(3)
        with c1:
            t_in  = st.text_input("Ticker", placeholder="AAPL").upper()
            d_in  = st.selectbox("Direccion", ["LONG", "SHORT"])
            sh_in = st.number_input("Acciones", min_value=0.01, value=10.0, step=1.0)
        with c2:
            e_in  = st.number_input("Entrada ($)", min_value=0.01, value=100.0, step=0.01)
            sl_in = st.number_input("Stop-loss ($)", min_value=0.01, value=90.0, step=0.01)
            tp_in = st.number_input("Target ($)", min_value=0.01, value=120.0, step=0.01)
        with c3:
            sc_in = st.slider("Score senal", 0, 100, 60)
            nt_in = st.text_area("Notas", placeholder="Motivo de entrada...", height=90)

        if st.form_submit_button("Registrar"):
            if t_in and e_in > 0:
                pid = tracker.open_position(
                    ticker=t_in, direction=d_in, entry_price=e_in,
                    shares=sh_in, stop_loss=sl_in, target=tp_in,
                    signal_score=sc_in, notes=nt_in,
                )
                rr = abs(tp_in - e_in) / (abs(e_in - sl_in) + 1e-10)
                st.success(f"Posicion #{pid} registrada - {d_in} {t_in} @ ${e_in} | R:R {rr:.1f}:1")
                st.rerun()


# ========================================================
# PAGINA 10: ALPACA BROKER
# ========================================================
elif page == "[ALPACA] Alpaca Broker":
    st.title("Alpaca Markets - Paper Trading Real")
    st.caption("Trading simulado con condiciones reales de mercado")

    try:
        from alpaca_broker import AlpacaClient, load_alpaca_config
        cfg = load_alpaca_config()
        is_configured = cfg.get("enabled", False)
    except Exception:
        is_configured = False
        cfg = {}

    status_col = "#2ecc71" if is_configured else "#f39c12"
    status_txt = "CONECTADO" if is_configured else "SIN CONFIGURAR"
    st.markdown(f"""
    <div style="background:#1a1d27;border-left:4px solid {status_col};
                border-radius:10px;padding:1rem 1.2rem;margin-bottom:1.5rem">
      <div style="font-weight:600;color:{status_col};margin-bottom:4px">
        Estado Alpaca: {status_txt}
      </div>
      <div style="color:#aaa;font-size:0.88rem">
        {"Paper trading real activo con datos de mercado en tiempo real." if is_configured
         else "Configura tus credenciales en config/alpaca.yaml para conectar con Alpaca."}
      </div>
    </div>""", unsafe_allow_html=True)

    if is_configured:
        try:
            client = AlpacaClient()
            account   = client.get_account()
            positions = client.get_positions()

            if account:
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Portfolio", f"${float(account.get('portfolio_value',0)):,.0f}")
                c2.metric("Cash", f"${float(account.get('cash',0)):,.0f}")
                c3.metric("Buying Power", f"${float(account.get('buying_power',0)):,.0f}")
                pnl = float(account.get("unrealized_pl", 0))
                pnl_pct = float(account.get("unrealized_plpc", 0)) * 100
                c4.metric("P&L no realizado", f"${pnl:+,.0f}", delta=f"{pnl_pct:+.2f}%")

            if positions:
                st.markdown("---")
                st.subheader(f"Posiciones en Alpaca ({len(positions)})")
                for p in positions:
                    unreal   = float(p.get("unrealized_pl", 0))
                    unreal_p = float(p.get("unrealized_plpc", 0)) * 100
                    col_p    = "#2ecc71" if unreal >= 0 else "#e74c3c"
                    c1, c2, c3, c4, c5 = st.columns([1, 1, 1.5, 1.5, 1.5])
                    c1.markdown(f"**{p['symbol']}**")
                    c2.markdown(f"{float(p.get('qty',0)):.1f} acc.")
                    c3.markdown(f"Entrada: ${float(p.get('avg_entry_price',0)):.2f}")
                    c4.markdown(f"Actual: ${float(p.get('current_price',0)):.2f}")
                    c5.markdown(
                        f'<span style="color:{col_p};font-weight:600">'
                        f'{unreal:+,.0f} ({unreal_p:+.1f}%)</span>',
                        unsafe_allow_html=True)
            else:
                st.info("Sin posiciones abiertas en Alpaca.")

            st.markdown("---")
            st.subheader("Sincronizar senales con Alpaca")
            if st.button("Ver senales propuestas (simulado)"):
                with st.spinner("Generando senales..."):
                    from alpaca_broker import sync_signals_to_alpaca
                    actions = sync_signals_to_alpaca(min_score=60.0, dry_run=True)
                    if actions:
                        for a in actions:
                            st.markdown(
                                f"**{a['signal']}** {a['ticker']} | score={a['score']:.0f} | "
                                f"entrada=${a['entry']:.2f} | SL=${a['stop']:.2f} | "
                                f"TP=${a['target']:.2f} | qty={a['shares']} | "
                                f"_{a['status']}_"
                            )

        except Exception as e:
            st.error(f"Error conectando con Alpaca: {e}")

    with st.expander("Como configurar Alpaca (5 minutos, gratis)", expanded=not is_configured):
        st.markdown("""
**Paso 1 - Crear cuenta gratuita:**
1. Ve a [alpaca.markets](https://alpaca.markets)
2. Registrate (no requiere tarjeta de credito)
3. Ve a **Paper Trading** en el menu lateral

**Paso 2 - Generar API Keys:**
1. Paper Trading -> API & OAuth -> Your API Keys
2. Clic en **Generate New Key**
3. Copia la **API Key** y el **Secret Key**

**Paso 3 - Configurar:**

Abre `config/alpaca.yaml` y rellena:
```yaml
api_key:    "PKxxxxxxxxxxxxxxxxxx"
secret_key: "xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
```

**Paso 4 - Verificar:**
```bash
python alpaca_broker.py --test
```

**Diferencias Paper vs Interno:**
| | Paper interno | Alpaca Paper |
|---|---|---|
| Datos | Cierre de ayer | Tiempo real |
| Ejecucion | SQLite local | API real |
| P&L | Calculado | Datos reales |
| Slippage | Estimado | Real |
| Credibilidad | Demo | Validacion real |
        """)
