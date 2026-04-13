"""
Motor de backtesting.
Simula estrategia basada en señales con gestión de riesgo.
Calcula métricas profesionales: Sharpe, Calmar, Drawdown, Win Rate.
"""
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.logger import get_logger
from src.config_loader import get_params

logger = get_logger(__name__)


def run_backtest(
    price_series: pd.Series,
    signals: pd.Series,
    initial_capital: float = 100_000,
    commission: float = 0.001,
    slippage: float = 0.0005,
    stop_loss_pct: float = 0.05,
    take_profit_pct: float = 0.10,
) -> Dict:
    """
    Backtesting simple de una estrategia de señales sobre un activo.

    Args:
        price_series: Serie de precios de cierre.
        signals: Serie de señales (1=LONG, -1=SHORT, 0=NEUTRAL) alineada con price_series.
        initial_capital: Capital inicial.
        commission: Comisión por trade (0.001 = 0.1%).
        slippage: Slippage por trade (0.0005 = 0.05%).
        stop_loss_pct: % de stop-loss desde entrada.
        take_profit_pct: % de take-profit desde entrada.

    Returns:
        Dict con: equity_curve, trades, metrics.
    """
    params = get_params()
    commission = params["backtesting"]["commission"]
    slippage = params["backtesting"]["slippage"]

    # Alinear señales y precios
    aligned = pd.DataFrame({"price": price_series, "signal": signals}).dropna()
    if len(aligned) < 50:
        logger.warning("Datos insuficientes para backtesting (<50 filas)")
        return {}

    portfolio = pd.DataFrame(index=aligned.index)
    portfolio["price"] = aligned["price"]
    portfolio["signal"] = aligned["signal"].shift(1).fillna(0)  # ejecutar al día siguiente

    # Calcular retornos de la estrategia
    daily_returns = portfolio["price"].pct_change().fillna(0)
    strategy_returns = daily_returns * portfolio["signal"]

    # Aplicar costes de transacción en cambios de señal
    signal_changes = portfolio["signal"].diff().abs() > 0
    transaction_cost = (commission + slippage)
    strategy_returns[signal_changes] -= transaction_cost

    # Equity curve
    equity = initial_capital * (1 + strategy_returns).cumprod()
    bh_equity = initial_capital * (1 + daily_returns).cumprod()

    # Trades
    trades = _extract_trades(portfolio["price"], portfolio["signal"], commission, slippage)

    # Métricas
    metrics = _compute_metrics(strategy_returns, equity, initial_capital)
    bh_metrics = _compute_metrics(daily_returns, bh_equity, initial_capital)
    metrics["benchmark_sharpe"] = bh_metrics.get("sharpe_ratio", None)
    metrics["benchmark_cagr"] = bh_metrics.get("cagr", None)
    metrics["benchmark_max_drawdown"] = bh_metrics.get("max_drawdown", None)

    logger.info(
        f"Backtest completado: Sharpe={metrics.get('sharpe_ratio', 0):.2f} | "
        f"CAGR={metrics.get('cagr', 0)*100:.1f}% | "
        f"MaxDD={metrics.get('max_drawdown', 0)*100:.1f}% | "
        f"Trades={len(trades)}"
    )

    return {
        "equity_curve": equity,
        "benchmark_equity": bh_equity,
        "strategy_returns": strategy_returns,
        "trades": trades,
        "metrics": metrics,
        "signals_used": portfolio["signal"],
    }


def _extract_trades(
    prices: pd.Series,
    signals: pd.Series,
    commission: float,
    slippage: float,
) -> List[Dict]:
    """Extrae trades individuales de la serie de señales."""
    trades = []
    in_trade = False
    entry_price = None
    entry_date = None
    direction = 0

    for date, signal in signals.items():
        price = prices.loc[date]
        if not in_trade and signal != 0:
            in_trade = True
            direction = signal
            entry_price = price * (1 + (commission + slippage) * direction)
            entry_date = date
        elif in_trade and (signal != direction or signal == 0):
            exit_price = price * (1 - (commission + slippage) * direction)
            pnl_pct = (exit_price - entry_price) / entry_price * direction
            trades.append({
                "entry_date": entry_date,
                "exit_date": date,
                "direction": "LONG" if direction == 1 else "SHORT",
                "entry_price": round(float(entry_price), 4),
                "exit_price": round(float(exit_price), 4),
                "pnl_pct": round(float(pnl_pct), 4),
                "winner": pnl_pct > 0,
                "duration_days": (pd.Timestamp(date) - pd.Timestamp(entry_date)).days,
            })
            in_trade = signal != 0
            if in_trade:
                direction = signal
                entry_price = price * (1 + (commission + slippage) * direction)
                entry_date = date

    return trades


def _compute_metrics(
    returns: pd.Series,
    equity: pd.Series,
    initial_capital: float,
) -> Dict:
    """Calcula métricas profesionales de performance."""
    returns_clean = returns.dropna()
    if len(returns_clean) < 10:
        return {}

    # CAGR
    n_years = len(returns_clean) / 252
    final_value = float(equity.iloc[-1])
    cagr = (final_value / initial_capital) ** (1 / max(n_years, 0.01)) - 1 if n_years > 0 else 0

    # Sharpe Ratio (asumiendo risk-free 4% anual)
    rf_daily = 0.04 / 252
    excess_returns = returns_clean - rf_daily
    sharpe = (excess_returns.mean() / (excess_returns.std() + 1e-10)) * np.sqrt(252)

    # Sortino Ratio (solo volatilidad negativa)
    downside = returns_clean[returns_clean < rf_daily]
    sortino = (excess_returns.mean() / (downside.std() + 1e-10)) * np.sqrt(252) if len(downside) > 0 else 0

    # Maximum Drawdown
    rolling_max = equity.cummax()
    drawdown = (equity - rolling_max) / (rolling_max + 1e-10)
    max_drawdown = float(drawdown.min())

    # Calmar Ratio
    calmar = cagr / abs(max_drawdown + 1e-10) if max_drawdown != 0 else 0

    # Win Rate (desde equity curve positiva diaria)
    positive_days = (returns_clean > 0).sum()
    win_rate = float(positive_days / len(returns_clean))

    # Profit Factor
    gains = returns_clean[returns_clean > 0].sum()
    losses = abs(returns_clean[returns_clean < 0].sum())
    profit_factor = float(gains / (losses + 1e-10))

    # Volatilidad anualizada
    annual_vol = float(returns_clean.std() * np.sqrt(252))

    return {
        "cagr": round(cagr, 4),
        "sharpe_ratio": round(float(sharpe), 3),
        "sortino_ratio": round(float(sortino), 3),
        "calmar_ratio": round(calmar, 3),
        "max_drawdown": round(max_drawdown, 4),
        "annual_volatility": round(annual_vol, 4),
        "win_rate": round(win_rate, 4),
        "profit_factor": round(profit_factor, 3),
        "total_return": round((final_value / initial_capital - 1), 4),
        "final_equity": round(final_value, 2),
        "n_trading_days": len(returns_clean),
    }


def signals_to_series(df_with_indicators: pd.DataFrame, score_threshold: float = 57) -> pd.Series:
    """
    Convierte indicadores tecnicos en serie de senales para backtesting.
    Estrategia: LONG-ONLY trend following con stops.
    
    Filosofia: comprar y mantener cuando la tendencia es alcista,
    salir (neutral) cuando la tendencia se deteriora.
    No se toman posiciones cortas en ETFs (requiere instrumentos especificos).
    """
    signals = pd.Series(0, index=df_with_indicators.index)

    if "RSI" not in df_with_indicators.columns:
        return signals

    rsi    = df_with_indicators["RSI"]
    close  = df_with_indicators["Close"]
    sma50  = df_with_indicators.get("SMA_50", close)
    sma200 = df_with_indicators.get("SMA_200", close)
    adx    = df_with_indicators.get("ADX", pd.Series(20.0, index=df_with_indicators.index))
    macd_h = df_with_indicators.get("MACD_hist", pd.Series(0.0, index=df_with_indicators.index))

    above_sma50  = close > sma50
    above_sma200 = close > sma200

    # LONG: tendencia alcista confirmada en todos los timeframes
    long_cond = (
        above_sma200 &          # Macro tendencia alcista
        above_sma50  &          # Tendencia media alcista
        (rsi > 35) & (rsi < 75) # RSI en zona sana
    )

    signals[long_cond] = 1
    # NO SHORT en ETFs - la estrategia sale al NEUTRAL cuando la tendencia falla

    return signals
