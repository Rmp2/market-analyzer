"""
Generador de datos sintéticos realistas para demostración del pipeline.
Simula 5 años de datos de mercado con comportamientos reales:
- Tendencias, correcciones, crisis, recuperaciones
- VIX spike en correcciones
- Correlaciones realistas entre activos
- Datos macro con ciclos
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict


def _simulate_gbm_with_jumps(
    n: int, mu: float, sigma: float, jump_intensity: float = 0.01,
    jump_size: float = 0.03, seed: int = 42
) -> np.ndarray:
    """Movimiento Browniano Geométrico con saltos (más realista que GBM puro)."""
    rng = np.random.default_rng(seed)
    returns = rng.normal(mu / 252, sigma / np.sqrt(252), n)
    jumps = rng.poisson(jump_intensity, n) * rng.normal(0, jump_size, n)
    return returns + jumps


def generate_synthetic_market_data(
    start: str = "2021-01-01",
    end: str = None,
    seed: int = 42,
) -> Dict[str, pd.DataFrame]:
    """
    Genera datos sintéticos de mercado para 8 activos representativos.

    Activos simulados con parámetros basados en historia real:
    - SPY: S&P 500 (benchmark)
    - QQQ: Nasdaq 100 (más volátil, más beta)
    - GLD: Oro (refugio, correlación negativa en crisis)
    - TLT: Bonos largo plazo (negativo con yields subiendo)
    - HYG: High Yield (correlacionado con equities)
    - UUP: Dólar USA (negativo con riesgo)
    - ^VIX: VIX (spike en correcciones)
    - ^TNX: Yield 10Y

    Returns:
        Dict {ticker: DataFrame OHLCV}
    """
    if end is None:
        end = datetime.now().strftime("%Y-%m-%d")

    dates = pd.bdate_range(start, end)
    n = len(dates)
    rng = np.random.default_rng(seed)

    # -- Simular factor de mercado (market factor) --------------
    # Incluye ciclo: 2021-2021 bull, 2022 bear (-25%), 2023-2024 recovery, 2025 new high
    market_factor = np.zeros(n)
    t = np.linspace(0, 1, n)

    # Tendencia base + ciclo + ruido
    trend = 0.15 * t  # +15% anual tendencia
    cycle = -0.12 * np.sin(2 * np.pi * t * 1.5)  # Ciclos
    noise = rng.normal(0, 0.01, n).cumsum()
    market_factor = trend + cycle + noise * 0.3

    # Simulación de crisis 2022 (drawdown ~25%)
    crisis_start = int(n * 0.20)
    crisis_end = int(n * 0.42)
    recovery_end = int(n * 0.55)
    crash = np.zeros(n)
    crash[crisis_start:crisis_end] = np.linspace(0, -0.28, crisis_end - crisis_start)
    crash[crisis_end:recovery_end] = np.linspace(-0.28, 0, recovery_end - crisis_end)
    crash[recovery_end:] = 0
    market_factor += crash

    def make_ohlcv(
        price_start: float, beta: float, idio_vol: float,
        ticker: str, seed_offset: int = 0
    ) -> pd.DataFrame:
        rng2 = np.random.default_rng(seed + seed_offset)
        daily_ret = np.diff(market_factor, prepend=market_factor[0]) * beta
        daily_ret += rng2.normal(0, idio_vol / np.sqrt(252), n)

        close = price_start * np.exp(np.cumsum(daily_ret))
        close = np.maximum(close, price_start * 0.3)  # floor

        daily_range = np.abs(rng2.normal(0, idio_vol / np.sqrt(252) * 1.5, n))
        high = close * (1 + daily_range * 0.6)
        low = close * (1 - daily_range * 0.6)
        open_ = np.roll(close, 1)
        open_[0] = price_start
        open_ = open_ * (1 + rng2.normal(0, idio_vol / np.sqrt(252) * 0.3, n))

        volume_base = {"SPY": 80e6, "QQQ": 40e6, "GLD": 10e6,
                       "TLT": 20e6, "HYG": 15e6, "UUP": 3e6}.get(ticker, 5e6)
        # Volumen sube en días malos
        vol_multiplier = 1 + np.abs(daily_ret) * 20
        volume = rng2.poisson(volume_base * vol_multiplier).astype(float)

        df = pd.DataFrame({
            "Open": open_, "High": high, "Low": low,
            "Close": close, "Volume": volume,
            "quality_flag": "CLEAN",
        }, index=dates)
        df.index.name = "Date"
        return df

    price_data = {}

    # Equities
    price_data["SPY"] = make_ohlcv(450, beta=1.0, idio_vol=0.16, ticker="SPY", seed_offset=0)
    price_data["QQQ"] = make_ohlcv(360, beta=1.35, idio_vol=0.22, ticker="QQQ", seed_offset=1)

    # Bonos (beta negativa con mercado cuando yields suben)
    tlt_ret = np.diff(market_factor, prepend=market_factor[0]) * (-0.5)
    tlt_ret += rng.normal(0, 0.12 / np.sqrt(252), n)
    tlt_close = 150 * np.exp(np.cumsum(tlt_ret))
    tlt_range = np.abs(rng.normal(0, 0.005, n))
    price_data["TLT"] = pd.DataFrame({
        "Open": np.roll(tlt_close, 1), "High": tlt_close * (1 + tlt_range),
        "Low": tlt_close * (1 - tlt_range), "Close": tlt_close,
        "Volume": rng.poisson(20e6, n).astype(float), "quality_flag": "CLEAN",
    }, index=dates)
    price_data["TLT"].index.name = "Date"

    # Oro (refugio: negativo en bull, positivo en crisis)
    gold_ret = np.diff(market_factor, prepend=market_factor[0]) * (-0.1)
    gold_ret += rng.normal(0.0002, 0.12 / np.sqrt(252), n)
    gold_close = 165 * np.exp(np.cumsum(gold_ret))
    gold_range = np.abs(rng.normal(0, 0.004, n))
    price_data["GLD"] = pd.DataFrame({
        "Open": np.roll(gold_close, 1), "High": gold_close * (1 + gold_range),
        "Low": gold_close * (1 - gold_range), "Close": gold_close,
        "Volume": rng.poisson(10e6, n).astype(float), "quality_flag": "CLEAN",
    }, index=dates)
    price_data["GLD"].index.name = "Date"

    # High Yield (correlacionado con equities pero más volátil en estrés)
    price_data["HYG"] = make_ohlcv(85, beta=0.6, idio_vol=0.10, ticker="HYG", seed_offset=3)

    # USD (negativo con riesgo global)
    uup_ret = np.diff(market_factor, prepend=market_factor[0]) * (-0.15) + 0.02 / 252
    uup_ret += rng.normal(0, 0.06 / np.sqrt(252), n)
    uup_close = 26 * np.exp(np.cumsum(uup_ret))
    price_data["UUP"] = pd.DataFrame({
        "Open": np.roll(uup_close, 1),
        "High": uup_close * (1 + np.abs(rng.normal(0, 0.002, n))),
        "Low": uup_close * (1 - np.abs(rng.normal(0, 0.002, n))),
        "Close": uup_close,
        "Volume": rng.poisson(3e6, n).astype(float), "quality_flag": "CLEAN",
    }, index=dates)
    price_data["UUP"].index.name = "Date"

    return price_data


def generate_synthetic_macro_data(
    price_data: Dict[str, pd.DataFrame],
    seed: int = 42,
) -> Dict:
    """Genera datos macroeconómicos sintéticos coherentes."""
    rng = np.random.default_rng(seed)
    dates = price_data["SPY"].index
    n = len(dates)
    t = np.linspace(0, 1, n)

    # Yield 10Y: sube de 1.5% a 5% en 2022, baja a 4% en 2024
    yield_10y_path = 1.5 + 3.5 * np.clip(np.sin(np.pi * t * 0.8) * 1.5, 0, None)
    yield_10y = pd.Series(yield_10y_path + rng.normal(0, 0.05, n), index=dates, name="yield_10y")

    # Yield 3M: sube más tarde que el 10Y (Fed sube tipos en 2022-2023)
    yield_3m_path = 0.05 + 4.8 * np.clip(np.sin(np.pi * (t - 0.1) * 0.9) * 1.3, 0, None)
    yield_3m = pd.Series(yield_3m_path + rng.normal(0, 0.04, n), index=dates, name="yield_3m")
    yield_3m = yield_3m.clip(0, None)

    # Spread 10y-3m (inicialmente normal, se invierte 2022-2023, luego normaliza)
    spread = yield_10y - yield_3m
    spread.name = "yield_curve_spread"

    # VIX: bajo en bull, spike en corrección 2022
    spy_ret = price_data["SPY"]["Close"].pct_change().fillna(0)
    vix_base = 15 + (-spy_ret * 800).clip(0, 40)
    vix_smooth = vix_base.rolling(5).mean().fillna(15)
    vix = (vix_smooth + rng.exponential(2, n)).clip(10, 60)
    vix.name = "vix"

    # DXY proxy
    dxy = price_data["UUP"]["Close"].rename("dxy")

    # Gold
    gold = price_data["GLD"]["Close"].rename("gold")

    # Long bonds
    long_bonds = price_data["TLT"]["Close"].rename("long_bonds")

    # Oil proxy (correlacionado con crecimiento global)
    oil_ret = rng.normal(0.0003, 0.025, n)
    oil_close = 65 * np.exp(np.cumsum(oil_ret))
    oil = pd.Series(oil_close, index=dates, name="oil")

    return {
        "yield_10y": yield_10y,
        "yield_3m": yield_3m,
        "yield_curve_spread": spread,
        "vix": vix,
        "dxy": dxy,
        "gold": gold,
        "long_bonds": long_bonds,
        "oil": oil,
    }
