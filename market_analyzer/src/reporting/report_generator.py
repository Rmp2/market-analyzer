"""
Generador de informes HTML profesionales.
Produce un informe completo con: macro / régimen / señales / escenarios / backtesting.
"""
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from jinja2 import Template

from src.logger import get_logger

logger = get_logger(__name__)

REPORTS_DIR = Path(__file__).parent.parent.parent / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Market Analyzer  {{ report_date }}</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
         background: #0f1117; color: #e0e0e0; line-height: 1.6; }
  .container { max-width: 1200px; margin: 0 auto; padding: 2rem 1rem; }
  h1 { font-size: 1.8rem; font-weight: 600; color: #fff; margin-bottom: 0.3rem; }
  h2 { font-size: 1.2rem; font-weight: 500; color: #ccc; margin: 2rem 0 1rem; border-bottom: 1px solid #333; padding-bottom: 0.5rem; }
  h3 { font-size: 1rem; font-weight: 500; color: #bbb; margin-bottom: 0.5rem; }
  .subtitle { color: #888; font-size: 0.9rem; margin-bottom: 2rem; }
  .grid-4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 1rem; margin-bottom: 1.5rem; }
  .grid-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 1rem; margin-bottom: 1.5rem; }
  .grid-2 { display: grid; grid-template-columns: repeat(2, 1fr); gap: 1rem; margin-bottom: 1.5rem; }
  .card { background: #1a1d27; border: 1px solid #2a2d3a; border-radius: 10px; padding: 1.2rem; }
  .metric-card { text-align: center; }
  .metric-card .label { font-size: 0.75rem; color: #888; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 0.3rem; }
  .metric-card .value { font-size: 1.8rem; font-weight: 600; }
  .metric-card .sub { font-size: 0.8rem; color: #666; margin-top: 0.2rem; }
  .green { color: #2ecc71; } .red { color: #e74c3c; } .amber { color: #f39c12; } .blue { color: #3498db; } .gray { color: #888; }
  .signal-row { display: flex; justify-content: space-between; align-items: center; padding: 0.8rem 1rem; background: #1a1d27; border: 1px solid #2a2d3a; border-radius: 8px; margin-bottom: 0.5rem; }
  .signal-ticker { font-weight: 600; font-size: 1rem; min-width: 60px; }
  .signal-badge { padding: 0.2rem 0.7rem; border-radius: 5px; font-size: 0.8rem; font-weight: 600; }
  .badge-STRONG_LONG { background: #0d3320; color: #2ecc71; border: 1px solid #2ecc71; }
  .badge-LONG { background: #0d2918; color: #27ae60; border: 1px solid #27ae60; }
  .badge-NEUTRAL { background: #2a2500; color: #f39c12; border: 1px solid #f39c12; }
  .badge-SHORT { background: #2a1010; color: #c0392b; border: 1px solid #c0392b; }
  .badge-STRONG_SHORT { background: #3a0a0a; color: #e74c3c; border: 1px solid #e74c3c; }
  .score-bar-wrap { flex: 1; margin: 0 1rem; height: 6px; background: #2a2d3a; border-radius: 3px; }
  .score-bar { height: 100%; border-radius: 3px; transition: width 0.3s; }
  .scenario-card { border-left: 4px solid; }
  .price-levels { font-size: 0.8rem; color: #888; }
  .price-levels span { margin-right: 1rem; }
  .price-levels .entry { color: #3498db; }
  .price-levels .stop { color: #e74c3c; }
  .price-levels .target { color: #2ecc71; }
  .condition-list { list-style: none; font-size: 0.85rem; margin-top: 0.8rem; }
  .condition-list li { padding: 0.2rem 0; }
  .cond-met::before { content: " "; color: #2ecc71; }
  .cond-fail::before { content: " "; color: #e74c3c; }
  .macro-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(160px, 1fr)); gap: 0.8rem; }
  .macro-item { background: #1a1d27; border: 1px solid #2a2d3a; border-radius: 8px; padding: 0.8rem; text-align: center; }
  .macro-item .mk { font-size: 0.7rem; color: #666; text-transform: uppercase; }
  .macro-item .mv { font-size: 1.2rem; font-weight: 600; margin: 0.2rem 0; }
  .macro-item .ms { font-size: 0.75rem; }
  table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
  th { text-align: left; padding: 0.6rem 0.8rem; background: #12151e; color: #888; font-weight: 500; border-bottom: 1px solid #2a2d3a; }
  td { padding: 0.6rem 0.8rem; border-bottom: 1px solid #1e2130; }
  tr:hover td { background: #1e2130; }
  .regime-badge { display: inline-block; padding: 0.3rem 0.8rem; border-radius: 5px; font-weight: 600; font-size: 0.85rem; }
  footer { text-align: center; color: #444; font-size: 0.8rem; margin-top: 3rem; padding-top: 1rem; border-top: 1px solid #222; }
  @media (max-width: 768px) { .grid-4, .grid-3 { grid-template-columns: repeat(2, 1fr); } .grid-2 { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<div class="container">
  <h1>[CHART] Market Analyzer</h1>
  <p class="subtitle">Informe generado el {{ report_date }}  Datos hasta {{ data_date }}</p>

  <!-- MACRO SNAPSHOT -->
  <h2>[MACRO] Contexto Macroeconómico</h2>
  <div class="grid-4">
    <div class="card metric-card">
      <div class="label">Score Macro</div>
      <div class="value {% if macro_score >= 60 %}green{% elif macro_score >= 40 %}amber{% else %}red{% endif %}">{{ macro_score|round(0)|int }}/100</div>
      <div class="sub">{% if macro_score >= 60 %}Positivo{% elif macro_score >= 40 %}Neutral{% else %}Negativo{% endif %}</div>
    </div>
    {% if macro_ctx.vix is defined %}
    <div class="card metric-card">
      <div class="label">VIX</div>
      <div class="value {% if macro_ctx.vix < 15 %}green{% elif macro_ctx.vix < 25 %}amber{% else %}red{% endif %}">{{ macro_ctx.vix }}</div>
      <div class="sub">{{ macro_ctx.vix_regime }}</div>
    </div>
    {% endif %}
    {% if macro_ctx.yield_10y is defined %}
    <div class="card metric-card">
      <div class="label">Yield 10Y</div>
      <div class="value blue">{{ macro_ctx.yield_10y }}%</div>
      <div class="sub">Tesoro EE.UU.</div>
    </div>
    {% endif %}
    {% if macro_ctx.yield_curve_spread is defined %}
    <div class="card metric-card">
      <div class="label">Curva de Tipos</div>
      <div class="value {% if macro_ctx.yield_curve_spread > 0 %}green{% else %}red{% endif %}">{{ macro_ctx.yield_curve_spread }}%</div>
      <div class="sub">{{ macro_ctx.yield_curve_status }}</div>
    </div>
    {% endif %}
  </div>

  <!-- RÉGIMEN DE MERCADO -->
  <h2>[REGIMEN] Régimen de Mercado</h2>
  <div class="card" style="border-left: 4px solid {{ regime_info.color }}; margin-bottom: 1.5rem;">
    <div style="display: flex; align-items: center; gap: 1rem; margin-bottom: 0.5rem;">
      <span style="font-size: 1.5rem;">{{ regime_info.emoji }}</span>
      <div>
        <span class="regime-badge" style="background: {{ regime_info.color }}22; color: {{ regime_info.color }}; border: 1px solid {{ regime_info.color }};">{{ regime_info.regime }}</span>
        {% if regime_info.adx is defined %}<span style="margin-left: 0.8rem; font-size: 0.85rem; color: #888;">ADX: {{ regime_info.adx }}</span>{% endif %}
        {% if regime_info.vix is defined %}<span style="margin-left: 0.8rem; font-size: 0.85rem; color: #888;">VIX: {{ regime_info.vix }}</span>{% endif %}
      </div>
    </div>
    <p style="color: #aaa; font-size: 0.9rem;">{{ regime_info.description }}</p>
  </div>

  <!-- SEÑALES POR ACTIVO -->
  <h2>[SENALES] Señales por Activo</h2>
  {% for sig in signals %}
  <div class="signal-row">
    <span class="signal-ticker">{{ sig.ticker }}</span>
    <span class="signal-badge badge-{{ sig.signal }}">{{ sig.signal_label }}</span>
    <div class="score-bar-wrap">
      <div class="score-bar" style="width: {{ sig.score }}%; background: {% if sig.score >= 65 %}#2ecc71{% elif sig.score >= 45 %}#f39c12{% else %}#e74c3c{% endif %};"></div>
    </div>
    <span style="font-size: 0.85rem; min-width: 50px; text-align: right; color: #888;">{{ sig.score }}/100</span>
    <div class="price-levels" style="min-width: 280px; text-align: right;">
      <span class="entry">E: ${{ sig.price.entry }}</span>
      <span class="stop">SL: ${{ sig.price.stop_loss }}</span>
      <span class="target">TP: ${{ sig.price.target }}</span>
      <span style="color: #666;">R:R {{ sig.price.risk_reward }}x</span>
    </div>
  </div>
  {% endfor %}

  <!-- ESCENARIOS -->
  <h2>[TARGET] Escenarios de Mercado</h2>
  <div class="grid-3">
    {% for sc in scenarios %}
    <div class="card scenario-card" style="border-left-color: {{ sc.color }};">
      <div style="display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 0.8rem;">
        <span style="font-size: 1.2rem;">{{ sc.emoji }}</span>
        <span style="font-size: 1.5rem; font-weight: 700; color: {{ sc.color }};">{{ sc.probability_pct }}</span>
      </div>
      <h3>{{ sc.name }}</h3>
      <p style="font-size: 0.8rem; color: #888; margin: 0.5rem 0 0.8rem;">{{ sc.description }}</p>
      <ul class="condition-list">
        {% for cond in sc.conditions_met %}
        <li class="{% if cond.met %}cond-met{% else %}cond-fail{% endif %}">{{ cond.condition }} ({{ cond.value }})</li>
        {% endfor %}
      </ul>
    </div>
    {% endfor %}
  </div>

  <!-- IMPLICACIONES POR CLASE DE ACTIVO -->
  <h2>[PORTFOLIO] Implicaciones por Clase de Activo</h2>
  {% set dominant = scenarios[0] %}
  <div class="grid-2">
    {% for asset_class, implication in dominant.asset_implication.items() %}
    <div class="card">
      <h3 style="text-transform: uppercase; font-size: 0.75rem; color: #666; margin-bottom: 0.4rem;">{{ asset_class }}</h3>
      <p style="font-size: 0.9rem;">{{ implication }}</p>
    </div>
    {% endfor %}
  </div>

  <!-- BACKTESTING (si disponible) -->
  {% if backtest_metrics %}
  <h2>[UP] Resultados de Backtesting ({{ backtest_ticker }})</h2>
  <div class="grid-4">
    <div class="card metric-card">
      <div class="label">CAGR Estrategia</div>
      <div class="value {% if backtest_metrics.cagr > 0 %}green{% else %}red{% endif %}">{{ (backtest_metrics.cagr * 100)|round(1) }}%</div>
      <div class="sub">vs {{ (backtest_metrics.benchmark_cagr * 100)|round(1) }}% B&H</div>
    </div>
    <div class="card metric-card">
      <div class="label">Sharpe Ratio</div>
      <div class="value {% if backtest_metrics.sharpe_ratio > 1 %}green{% elif backtest_metrics.sharpe_ratio > 0 %}amber{% else %}red{% endif %}">{{ backtest_metrics.sharpe_ratio }}</div>
      <div class="sub">vs {{ backtest_metrics.benchmark_sharpe }} B&H</div>
    </div>
    <div class="card metric-card">
      <div class="label">Max Drawdown</div>
      <div class="value red">{{ (backtest_metrics.max_drawdown * 100)|round(1) }}%</div>
      <div class="sub">vs {{ (backtest_metrics.benchmark_max_drawdown * 100)|round(1) }}% B&H</div>
    </div>
    <div class="card metric-card">
      <div class="label">Win Rate</div>
      <div class="value {% if backtest_metrics.win_rate > 0.5 %}green{% else %}amber{% endif %}">{{ (backtest_metrics.win_rate * 100)|round(0)|int }}%</div>
      <div class="sub">Profit Factor: {{ backtest_metrics.profit_factor }}</div>
    </div>
  </div>
  {% endif %}

  <!-- CORRELACIONES -->
  {% if high_corr_pairs %}
  <h2>[LINK] Pares de Alta Correlación (> 70%)</h2>
  <table>
    <thead><tr><th>Activo A</th><th>Activo B</th><th>Correlación</th><th>Relación</th></tr></thead>
    <tbody>
    {% for pair in high_corr_pairs %}
    <tr>
      <td>{{ pair.ticker_a }}</td>
      <td>{{ pair.ticker_b }}</td>
      <td class="{% if pair.correlation > 0 %}amber{% else %}blue{% endif %}">{{ (pair.correlation * 100)|round(1) }}%</td>
      <td>{{ pair.relationship }}</td>
    </tr>
    {% endfor %}
    </tbody>
  </table>
  {% endif %}

  <footer>
    Market Analyzer  Generado {{ report_date }}  Solo para fines informativos  No constituye asesoramiento de inversión
  </footer>
</div>
</body>
</html>"""


def generate_html_report(
    signals: List[Dict],
    scenarios: List[Dict],
    regime_info: Dict,
    macro_score: float,
    macro_ctx: Dict,
    backtest_results: Optional[Dict] = None,
    backtest_ticker: str = "SPY",
    high_corr_pairs: Optional[List] = None,
    save: bool = True,
) -> str:
    """
    Genera informe HTML completo.

    Returns:
        HTML como string. Si save=True, guarda el archivo.
    """
    now = datetime.now()
    report_date = now.strftime("%d/%m/%Y %H:%M")
    data_date = now.strftime("%d/%m/%Y")

    template = Template(HTML_TEMPLATE)
    html = template.render(
        report_date=report_date,
        data_date=data_date,
        macro_score=macro_score,
        macro_ctx=macro_ctx,
        regime_info=regime_info,
        signals=signals,
        scenarios=scenarios,
        backtest_metrics=backtest_results.get("metrics") if backtest_results else None,
        backtest_ticker=backtest_ticker,
        high_corr_pairs=high_corr_pairs or [],
    )

    if save:
        filename = REPORTS_DIR / f"market_report_{now.strftime('%Y%m%d_%H%M')}.html"
        filename.write_text(html, encoding="utf-8")
        # También guardar como latest
        (REPORTS_DIR / "market_report_latest.html").write_text(html, encoding="utf-8")
        logger.info(f"Informe guardado: {filename}")

    return html
