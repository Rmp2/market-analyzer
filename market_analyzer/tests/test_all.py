"""
Tests unitarios del proyecto Market Analyzer.
Ejecutar con: pytest tests/ -v
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))


# --- FIXTURES ------------------------------------------------

@pytest.fixture
def sample_ohlcv():
    """OHLCV sintético de 300 días para tests."""
    np.random.seed(42)
    n = 300
    dates = pd.date_range("2022-01-01", periods=n, freq="B")
    close = 100 * np.exp(np.cumsum(np.random.normal(0.0003, 0.012, n)))
    high = close * (1 + np.abs(np.random.normal(0, 0.005, n)))
    low = close * (1 - np.abs(np.random.normal(0, 0.005, n)))
    open_ = close * (1 + np.random.normal(0, 0.004, n))
    volume = np.random.randint(1_000_000, 10_000_000, n).astype(float)
    df = pd.DataFrame({
        "Open": open_, "High": high, "Low": low,
        "Close": close, "Volume": volume,
    }, index=dates)
    df.index.name = "Date"
    return df


@pytest.fixture
def sample_returns(sample_ohlcv):
    return sample_ohlcv["Close"].pct_change().dropna()


@pytest.fixture
def sample_indicators(sample_ohlcv):
    from src.features.technical import compute_all_indicators
    return compute_all_indicators(sample_ohlcv)


# --- TESTS: INDICADORES TÉCNICOS -----------------------------

class TestTechnicalIndicators:

    def test_rsi_range(self, sample_ohlcv):
        from src.features.technical import rsi
        r = rsi(sample_ohlcv["Close"])
        valid = r.dropna()
        assert (valid >= 0).all() and (valid <= 100).all(), "RSI debe estar entre 0 y 100"

    def test_rsi_length(self, sample_ohlcv):
        from src.features.technical import rsi
        r = rsi(sample_ohlcv["Close"], period=14)
        assert len(r) == len(sample_ohlcv)

    def test_macd_columns(self, sample_ohlcv):
        from src.features.technical import macd
        result = macd(sample_ohlcv["Close"])
        assert "MACD" in result.columns
        assert "MACD_signal" in result.columns
        assert "MACD_hist" in result.columns

    def test_bollinger_pct_b_logic(self, sample_ohlcv):
        from src.features.technical import bollinger_bands
        bb = bollinger_bands(sample_ohlcv["Close"])
        # Upper > Middle > Lower siempre
        valid = bb.dropna()
        assert (valid["BB_upper"] >= valid["BB_middle"]).all()
        assert (valid["BB_middle"] >= valid["BB_lower"]).all()

    def test_atr_positive(self, sample_ohlcv):
        from src.features.technical import atr
        a = atr(sample_ohlcv["High"], sample_ohlcv["Low"], sample_ohlcv["Close"])
        assert (a.dropna() > 0).all(), "ATR debe ser siempre positivo"

    def test_adx_range(self, sample_ohlcv):
        from src.features.technical import adx
        result = adx(sample_ohlcv["High"], sample_ohlcv["Low"], sample_ohlcv["Close"])
        valid = result["ADX"].dropna()
        assert (valid >= 0).all() and (valid <= 100).all()

    def test_compute_all_indicators_shape(self, sample_ohlcv):
        from src.features.technical import compute_all_indicators
        result = compute_all_indicators(sample_ohlcv)
        assert len(result) == len(sample_ohlcv)
        # Debe tener más columnas que el original
        assert result.shape[1] > sample_ohlcv.shape[1]

    def test_compute_all_required_columns(self, sample_indicators):
        required = ["RSI", "MACD", "MACD_hist", "BB_upper", "BB_lower",
                    "ADX", "ATR", "SMA_20", "SMA_50", "SMA_200"]
        for col in required:
            assert col in sample_indicators.columns, f"Columna faltante: {col}"

    def test_sma_values(self, sample_ohlcv):
        from src.features.technical import sma
        s = sma(sample_ohlcv["Close"], 20)
        # La SMA(20) del día 20 debe ser igual a la media de los primeros 20 días
        expected = sample_ohlcv["Close"].iloc[:20].mean()
        assert abs(float(s.iloc[19]) - expected) < 0.001


# --- TESTS: SEÑALES ------------------------------------------

class TestSignalEngine:

    def test_signal_valid_values(self, sample_indicators):
        from src.analysis.signal_engine import generate_signal
        valid_signals = {"STRONG_LONG", "LONG", "NEUTRAL", "SHORT", "STRONG_SHORT"}
        result = generate_signal(sample_indicators, macro_score=55, ticker="TEST")
        assert result["signal"] in valid_signals

    def test_score_range(self, sample_indicators):
        from src.analysis.signal_engine import generate_signal
        result = generate_signal(sample_indicators, macro_score=55, ticker="TEST")
        assert 0 <= result["score"] <= 100

    def test_price_levels_present(self, sample_indicators):
        from src.analysis.signal_engine import generate_signal
        result = generate_signal(sample_indicators, macro_score=55, ticker="TEST")
        assert "price" in result
        assert "entry" in result["price"]
        assert "stop_loss" in result["price"]
        assert "target" in result["price"]

    def test_risk_reward_positive(self, sample_indicators):
        from src.analysis.signal_engine import generate_signal
        result = generate_signal(sample_indicators, macro_score=55, ticker="TEST")
        assert result["price"]["risk_reward"] > 0

    def test_high_macro_score_biases_long(self, sample_indicators):
        from src.analysis.signal_engine import generate_signal
        result_bull = generate_signal(sample_indicators, macro_score=90, ticker="TEST")
        result_bear = generate_signal(sample_indicators, macro_score=10, ticker="TEST")
        assert result_bull["score"] > result_bear["score"]

    def test_no_macro_score(self, sample_indicators):
        from src.analysis.signal_engine import generate_signal
        result = generate_signal(sample_indicators, macro_score=None, ticker="TEST")
        assert result["signal"] in {"STRONG_LONG", "LONG", "NEUTRAL", "SHORT", "STRONG_SHORT"}


# --- TESTS: ESCENARIOS ---------------------------------------

class TestScenarioBuilder:

    def test_probabilities_sum_to_one(self):
        from src.analysis.scenario_builder import build_scenarios
        scenarios = build_scenarios(60, 65, vix=15, regime="BULL_TREND")
        total = sum(s["probability"] for s in scenarios)
        assert abs(total - 1.0) < 0.01, f"Probabilidades suman {total}, no 1.0"

    def test_three_scenarios_returned(self):
        from src.analysis.scenario_builder import build_scenarios
        scenarios = build_scenarios(50, 50, vix=20, regime="RANGING")
        assert len(scenarios) == 3

    def test_bull_macro_increases_bull_prob(self):
        from src.analysis.scenario_builder import build_scenarios
        sc_bull = build_scenarios(80, 75, vix=12, regime="BULL_TREND")
        sc_bear = build_scenarios(20, 25, vix=35, regime="BEAR_STRESS")
        bull_prob_bull = next(s["probability"] for s in sc_bull if s["id"] == "bull")
        bull_prob_bear = next(s["probability"] for s in sc_bear if s["id"] == "bull")
        assert bull_prob_bull > bull_prob_bear

    def test_all_scenarios_have_required_keys(self):
        from src.analysis.scenario_builder import build_scenarios
        scenarios = build_scenarios(50, 50, vix=20, regime="RANGING")
        required_keys = ["name", "id", "probability", "probability_pct",
                         "color", "bias", "description", "asset_implication"]
        for sc in scenarios:
            for k in required_keys:
                assert k in sc, f"Clave faltante en escenario: {k}"

    def test_inverted_yield_curve_increases_bear(self):
        from src.analysis.scenario_builder import build_scenarios
        sc_normal = build_scenarios(55, 55, vix=18, regime="RANGING", yield_curve_spread=1.0)
        sc_inverted = build_scenarios(55, 55, vix=18, regime="RANGING", yield_curve_spread=-0.5)
        bear_normal = next(s["probability"] for s in sc_normal if s["id"] == "bear")
        bear_inverted = next(s["probability"] for s in sc_inverted if s["id"] == "bear")
        assert bear_inverted > bear_normal


# --- TESTS: BACKTESTING --------------------------------------

class TestBacktesting:

    def test_backtest_returns_metrics(self, sample_ohlcv, sample_indicators):
        from src.backtesting.backtest_runner import run_backtest, signals_to_series
        signals = signals_to_series(sample_indicators)
        result = run_backtest(sample_ohlcv["Close"], signals, initial_capital=100_000)
        assert "metrics" in result
        assert "equity_curve" in result

    def test_equity_curve_starts_at_capital(self, sample_ohlcv, sample_indicators):
        from src.backtesting.backtest_runner import run_backtest, signals_to_series
        capital = 100_000
        signals = signals_to_series(sample_indicators)
        result = run_backtest(sample_ohlcv["Close"], signals, initial_capital=capital)
        assert abs(float(result["equity_curve"].iloc[0]) - capital) < capital * 0.05

    def test_metrics_keys_present(self, sample_ohlcv, sample_indicators):
        from src.backtesting.backtest_runner import run_backtest, signals_to_series
        signals = signals_to_series(sample_indicators)
        result = run_backtest(sample_ohlcv["Close"], signals)
        metrics = result["metrics"]
        for key in ["sharpe_ratio", "max_drawdown", "cagr", "win_rate", "profit_factor"]:
            assert key in metrics

    def test_max_drawdown_negative(self, sample_ohlcv, sample_indicators):
        from src.backtesting.backtest_runner import run_backtest, signals_to_series
        signals = signals_to_series(sample_indicators)
        result = run_backtest(sample_ohlcv["Close"], signals)
        assert result["metrics"]["max_drawdown"] <= 0

    def test_win_rate_between_0_and_1(self, sample_ohlcv, sample_indicators):
        from src.backtesting.backtest_runner import run_backtest, signals_to_series
        signals = signals_to_series(sample_indicators)
        result = run_backtest(sample_ohlcv["Close"], signals)
        assert 0 <= result["metrics"]["win_rate"] <= 1


# --- TESTS: CORRELACIONES ------------------------------------

class TestCorrelationEngine:

    def test_correlation_matrix_symmetric(self):
        from src.analysis.correlation_engine import compute_correlation_matrix
        np.random.seed(0)
        returns = pd.DataFrame(np.random.randn(100, 4), columns=["A", "B", "C", "D"])
        corr = compute_correlation_matrix(returns, window=100)
        assert corr.shape == (4, 4)
        # Simétrica
        pd.testing.assert_frame_equal(corr, corr.T, check_names=False)

    def test_diagonal_is_one(self):
        from src.analysis.correlation_engine import compute_correlation_matrix
        np.random.seed(0)
        returns = pd.DataFrame(np.random.randn(100, 3), columns=["X", "Y", "Z"])
        corr = compute_correlation_matrix(returns, window=100)
        for i in range(len(corr)):
            assert abs(corr.iloc[i, i] - 1.0) < 1e-10

    def test_high_corr_pairs_threshold(self):
        from src.analysis.correlation_engine import (
            compute_correlation_matrix, find_high_correlation_pairs
        )
        np.random.seed(1)
        x = np.random.randn(100)
        returns = pd.DataFrame({"A": x, "B": x * 0.99, "C": np.random.randn(100)})
        corr = compute_correlation_matrix(returns, window=100)
        pairs = find_high_correlation_pairs(corr, threshold=0.9)
        # A y B deben ser el único par de alta correlación
        assert len(pairs) >= 1
        tickers = {pairs[0]["ticker_a"], pairs[0]["ticker_b"]}
        assert tickers == {"A", "B"}


# --- TESTS: CONFIG -------------------------------------------

class TestConfig:

    def test_get_params_returns_dict(self):
        from src.config_loader import get_params
        params = get_params()
        assert isinstance(params, dict)
        assert "technical" in params
        assert "signals" in params
        assert "risk" in params

    def test_get_assets_returns_dict(self):
        from src.config_loader import get_assets
        assets = get_assets()
        assert isinstance(assets, dict)

    def test_get_all_tickers_returns_list(self):
        from src.config_loader import get_all_tickers
        tickers = get_all_tickers()
        assert isinstance(tickers, list)
        assert len(tickers) > 0
        assert all(isinstance(t, str) for t in tickers)

    def test_rsi_period_valid(self):
        from src.config_loader import get_params
        params = get_params()
        period = params["technical"]["rsi"]["period"]
        assert 2 <= period <= 50

    def test_risk_reward_ratio_positive(self):
        from src.config_loader import get_params
        params = get_params()
        assert params["risk"]["take_profit_multiplier"] > 1


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])


# --- TESTS NUEVOS V4 ----------------------------------------

class TestCalendar:

    def test_events_return_list(self):
        from src.calendar.economic_calendar import get_upcoming_events
        events = get_upcoming_events(days_ahead=7, min_impact="MEDIUM")
        assert isinstance(events, list)

    def test_risk_assessment_keys(self):
        from src.calendar.economic_calendar import get_risk_assessment
        risk = get_risk_assessment([])
        assert "risk_level" in risk
        assert "recommendation" in risk
        assert risk["risk_level"] == "LOW"

    def test_high_impact_increases_risk(self):
        from src.calendar.economic_calendar import get_risk_assessment
        low = get_risk_assessment([])
        high = get_risk_assessment([
            {"name": "FOMC Decision", "impact": "HIGH", "country": "US"},
            {"name": "NFP", "impact": "HIGH", "country": "US"},
            {"name": "CPI", "impact": "HIGH", "country": "US"},
        ])
        risk_order = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "VERY_HIGH": 3}
        assert risk_order[high["risk_level"]] > risk_order[low["risk_level"]]


class TestPositionTracker:

    @pytest.fixture
    def tracker(self, tmp_path):
        from src.tracking.position_tracker import PositionTracker
        return PositionTracker(db_path=tmp_path / "test_positions.db")

    def test_open_position_returns_id(self, tracker):
        pid = tracker.open_position(
            ticker="TEST", direction="LONG", entry_price=100.0,
            shares=10, stop_loss=90.0, target=120.0,
        )
        assert isinstance(pid, int)
        assert pid > 0

    def test_get_open_positions(self, tracker):
        tracker.open_position("SPY", "LONG", 500.0, 5, 475.0, 550.0)
        positions = tracker.get_open_positions()
        assert len(positions) >= 1
        assert positions[0]["ticker"] == "SPY"

    def test_update_prices_calculates_pnl(self, tracker):
        tracker.open_position("AAPL", "LONG", 100.0, 10, 90.0, 120.0)
        tracker.update_prices({"AAPL": 110.0})
        pos = tracker.get_open_positions()
        assert len(pos) >= 1
        assert pos[0]["unrealized_pnl_pct"] > 0

    def test_close_position(self, tracker):
        pid = tracker.open_position("GLD", "LONG", 180.0, 5, 170.0, 200.0)
        result = tracker.close_position(pid, exit_price=195.0, exit_reason="TARGET")
        assert result["winner"] is True
        assert result["pnl_pct"] > 0

    def test_portfolio_summary_keys(self, tracker):
        tracker.open_position("QQQ", "LONG", 400.0, 3, 380.0, 440.0)
        summary = tracker.get_portfolio_summary(100_000)
        required = ["open_positions", "unrealized_pnl", "win_rate", "exposure_pct"]
        for k in required:
            assert k in summary


class TestUtils:

    def test_safe_last_empty_series(self):
        import pandas as pd
        from src.utils import safe_last
        assert safe_last(pd.Series([], dtype=float)) is None
        assert safe_last(pd.Series([], dtype=float), default=99) == 99

    def test_safe_last_with_nan(self):
        import pandas as pd
        import numpy as np
        from src.utils import safe_last
        s = pd.Series([np.nan, np.nan, 42.0])
        assert safe_last(s) == 42.0

    def test_safe_div_zero(self):
        from src.utils import safe_div
        assert safe_div(10, 0) == 0.0
        assert safe_div(10, 0, default=-1) == -1

    def test_validate_dataframe(self):
        import pandas as pd
        from src.utils import validate_dataframe
        df = pd.DataFrame({"A": [1, 2, 3], "B": [4, 5, 6]})
        ok, msg = validate_dataframe(df, ["A", "B"], min_rows=2)
        assert ok is True
        ok2, msg2 = validate_dataframe(df, ["A", "C"], min_rows=2)
        assert ok2 is False
        assert "C" in msg2
