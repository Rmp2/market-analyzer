"""
Walk-Forward Backtesting robusto.

Divide el histórico en ventanas deslizantes:
  - Entrena en N años  testa en M meses  avanza  repite
  
Esto evita el overfitting y da resultados mucho más fiables
sobre si la estrategia funciona de verdad out-of-sample.

También calcula el factor Fama-French de momentum (UMD).
"""
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from src.logger import get_logger
from src.config_loader import get_params
from src.backtesting.backtest_runner import run_backtest, signals_to_series, _compute_metrics

logger = get_logger(__name__)


def walk_forward_backtest(
    price_series: pd.Series,
    indicators_func,
    train_years: int = 3,
    test_months: int = 6,
    step_months: int = 3,
    initial_capital: float = 100_000,
) -> Dict:
    """
    Walk-forward validation de la estrategia de señales.

    Args:
        price_series: Precios de cierre.
        indicators_func: Función que recibe df con OHLCV y retorna df con indicadores.
        train_years: Años de entrenamiento en cada ventana.
        test_months: Meses de test out-of-sample.
        step_months: Meses que avanza la ventana.
        initial_capital: Capital inicial.

    Returns:
        Dict con resultados por ventana + métricas agregadas.
    """
    price_df = price_series.to_frame("Close")
    price_df["Open"] = price_series
    price_df["High"] = price_series * 1.005
    price_df["Low"] = price_series * 0.995
    price_df["Volume"] = 1e6
    price_df.index.name = "Date"

    n_days = len(price_series)
    train_days = train_years * 252
    test_days = test_months * 21
    step_days = step_months * 21

    if n_days < train_days + test_days:
        logger.warning("Datos insuficientes para walk-forward. Ejecutando backtest simple.")
        try:
            df_ind = indicators_func(price_df)
            signals = signals_to_series(df_ind)
            return run_backtest(price_series, signals, initial_capital)
        except Exception as e:
            logger.error(f"Backtest fallback error: {e}")
            return {}

    windows = []
    oos_returns = []
    start = 0

    while start + train_days + test_days <= n_days:
        train_end = start + train_days
        test_end = min(train_end + test_days, n_days)

        train_prices = price_df.iloc[start:train_end]
        test_prices = price_df.iloc[train_end:test_end]

        if len(test_prices) < 10:
            break

        try:
            # FIX LOOKAHEAD: calcular indicadores SOLO hasta fin de ventana train+test
            # No usar datos futuros. Cada ventana es independiente.
            combined = pd.concat([train_prices, test_prices])
            df_ind = indicators_func(combined)
            # Solo usar la parte de test para generar senales
            df_ind_test = df_ind.iloc[train_days:]
            # Verificar que no hay NaN criticos en el periodo de test
            if df_ind_test["RSI"].isna().mean() > 0.5:
                start += step_days
                continue

            # Generar señales en el periodo de test
            test_signals = signals_to_series(df_ind_test)
            test_prices_series = test_prices["Close"]

            result = run_backtest(test_prices_series, test_signals, initial_capital)
            if result and "metrics" in result:
                m = result["metrics"]
                windows.append({
                    "window": len(windows) + 1,
                    "train_start": str(price_series.index[start].date()),
                    "train_end": str(price_series.index[train_end - 1].date()),
                    "test_start": str(price_series.index[train_end].date()),
                    "test_end": str(price_series.index[test_end - 1].date()),
                    "cagr": m.get("cagr", 0),
                    "sharpe": m.get("sharpe_ratio", 0),
                    "max_dd": m.get("max_drawdown", 0),
                    "win_rate": m.get("win_rate", 0),
                })
                if "strategy_returns" in result:
                    oos_returns.append(result["strategy_returns"])

        except Exception as e:
            logger.warning(f"Error en ventana {len(windows)+1}: {e}")

        start += step_days

    if not windows:
        return {}

    # Concatenar todos los retornos OOS
    if oos_returns:
        all_oos = pd.concat(oos_returns)
        equity = initial_capital * (1 + all_oos).cumprod()
        aggregate_metrics = _compute_metrics(all_oos, equity, initial_capital)
    else:
        aggregate_metrics = {}

    # Estadísticas de consistencia entre ventanas
    sharpes = [w["sharpe"] for w in windows]
    cagrs = [w["cagr"] for w in windows]
    win_rates = [w["win_rate"] for w in windows]

    consistency = {
        "windows_tested": len(windows),
        "pct_profitable_windows": round(sum(1 for c in cagrs if c > 0) / len(cagrs) * 100, 0),
        "avg_sharpe": round(np.mean(sharpes), 3),
        "std_sharpe": round(np.std(sharpes), 3),
        "avg_cagr": round(np.mean(cagrs), 4),
        "avg_win_rate": round(np.mean(win_rates), 4),
        "sharpe_consistency": round(sum(1 for s in sharpes if s > 0) / len(sharpes) * 100, 0),
    }

    logger.info(
        f"Walk-forward completado: {len(windows)} ventanas | "
        f"Sharpe medio={consistency['avg_sharpe']:.2f} | "
        f"Ventanas rentables={consistency['pct_profitable_windows']:.0f}%"
    )

    return {
        "windows": windows,
        "aggregate_metrics": aggregate_metrics,
        "consistency": consistency,
        "oos_equity": equity if oos_returns else None,
    }


def compute_momentum_factor(
    returns_matrix: pd.DataFrame,
    formation_months: int = 12,
    skip_months: int = 1,
    holding_months: int = 1,
) -> pd.Series:
    """
    Factor de momentum Fama-French (UMD: Up Minus Down).

    Metodología:
    - Ranking de activos por retorno en los últimos 12 meses (excl. último mes)
    - LONG los top 30% (winners)
    - SHORT los bottom 30% (losers)
    - Retorno mensual del portfolio long-short

    Returns:
        Serie con retorno mensual del factor momentum.
    """
    formation_days = formation_months * 21
    skip_days = skip_months * 21

    monthly_mom_returns = []
    dates = []

    for i in range(formation_days + skip_days, len(returns_matrix), holding_months * 21):
        formation_start = i - formation_days - skip_days
        formation_end = i - skip_days
        holding_end = min(i + holding_months * 21, len(returns_matrix))

        if formation_end <= formation_start or holding_end <= i:
            continue

        # Retorno de formación por activo
        formation_returns = (1 + returns_matrix.iloc[formation_start:formation_end]).prod() - 1
        formation_returns = formation_returns.dropna()

        if len(formation_returns) < 4:
            continue

        # Clasificar en terciles
        threshold_top = formation_returns.quantile(0.70)
        threshold_bot = formation_returns.quantile(0.30)

        winners = formation_returns[formation_returns >= threshold_top].index.tolist()
        losers = formation_returns[formation_returns <= threshold_bot].index.tolist()

        if not winners or not losers:
            continue

        # Retorno del periodo de holding
        holding_ret = returns_matrix.iloc[i:holding_end]
        if holding_ret.empty:
            continue

        winner_ret = holding_ret[winners].mean(axis=1).mean() if winners else 0
        loser_ret = holding_ret[losers].mean(axis=1).mean() if losers else 0
        umd = winner_ret - loser_ret

        monthly_mom_returns.append(umd)
        dates.append(returns_matrix.index[min(i, len(returns_matrix) - 1)])

    if not monthly_mom_returns:
        return pd.Series(dtype=float)

    factor = pd.Series(monthly_mom_returns, index=dates, name="momentum_factor")
    annual_factor = float(factor.mean() * 252)
    sharpe_factor = float(factor.mean() / (factor.std() + 1e-10) * np.sqrt(252))

    logger.info(
        f"Factor momentum UMD: retorno anual={annual_factor*100:.1f}% | "
        f"Sharpe={sharpe_factor:.2f}"
    )
    return factor


def get_momentum_ranking(
    returns_matrix: pd.DataFrame,
    lookback_days: int = 252,
    skip_days: int = 21,
) -> pd.DataFrame:
    """
    Ranking actual de activos por momentum (12m excluyendo último mes).
    Útil para identificar qué activos tienen momentum positivo ahora.
    """
    if len(returns_matrix) < lookback_days + skip_days:
        return pd.DataFrame()

    period_returns = returns_matrix.iloc[-(lookback_days + skip_days):-skip_days]
    cum_returns = (1 + period_returns).prod() - 1

    df = pd.DataFrame({
        "ticker": cum_returns.index,
        "momentum_12m": cum_returns.values,
        "rank": cum_returns.rank(ascending=False).values,
    }).sort_values("momentum_12m", ascending=False)

    df["signal"] = df["momentum_12m"].apply(
        lambda x: "WINNER" if x > df["momentum_12m"].quantile(0.70)
        else ("LOSER" if x < df["momentum_12m"].quantile(0.30) else "NEUTRAL")
    )

    return df.reset_index(drop=True)
