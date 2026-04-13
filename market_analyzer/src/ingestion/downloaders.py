"""
Módulo de descarga de datos de mercado.
- yfinance para precios (ajustados por splits y dividendos)
- Caché local en Parquet para evitar re-descargas
- Validación automática de calidad
"""
import hashlib
import json
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

from src.logger import get_logger
from src.config_loader import get_params

logger = get_logger(__name__)
CACHE_DIR = Path(__file__).parent.parent.parent / "data" / "cache"
RAW_DIR = Path(__file__).parent.parent.parent / "data" / "raw"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
RAW_DIR.mkdir(parents=True, exist_ok=True)


def _cache_key(tickers: List[str], start: str, end: str) -> str:
    key = f"{sorted(tickers)}_{start}_{end}"
    return hashlib.md5(key.encode()).hexdigest()[:12]


def _is_cache_valid(cache_path: Path, max_age_hours: int = 6) -> bool:
    if not cache_path.exists():
        return False
    age = datetime.now() - datetime.fromtimestamp(cache_path.stat().st_mtime)
    return age < timedelta(hours=max_age_hours)


def download_prices(
    tickers: List[str],
    start: Optional[str] = None,
    end: Optional[str] = None,
    lookback_years: int = 5,
    use_cache: bool = True,
) -> Dict[str, pd.DataFrame]:
    """
    Descarga precios históricos ajustados para una lista de tickers.

    Args:
        tickers: Lista de símbolos (ej. ['SPY', 'QQQ', '^VIX']).
        start: Fecha inicio 'YYYY-MM-DD'. Si None, usa lookback_years.
        end: Fecha fin 'YYYY-MM-DD'. Si None, usa hoy.
        lookback_years: Años de historia si start es None.
        use_cache: Si True, usa caché local.

    Returns:
        Dict {ticker: DataFrame con OHLCV + columnas de calidad}.
    """
    params = get_params()
    if end is None:
        end = datetime.now().strftime("%Y-%m-%d")
    if start is None:
        start = (datetime.now() - timedelta(days=lookback_years * 365)).strftime("%Y-%m-%d")

    cache_file = CACHE_DIR / f"prices_{_cache_key(tickers, start, end)}.parquet"
    meta_file = CACHE_DIR / f"prices_{_cache_key(tickers, start, end)}_meta.json"

    if use_cache and _is_cache_valid(cache_file, params["data"]["cache_hours"]):
        logger.info(f"Cargando precios desde caché: {cache_file.name}")
        df_all = pd.read_parquet(cache_file)
        return _split_by_ticker(df_all)

    logger.info(f"Descargando {len(tickers)} tickers desde yfinance ({start} -> {end})")
    results = {}
    failed = []

    for ticker in tickers:
        try:
            # Reintentar hasta 3 veces si falla
            raw = None
            for attempt in range(3):
                try:
                    raw = yf.download(
                        ticker,
                        start=start,
                        end=end,
                        auto_adjust=True,
                        progress=False,
                        threads=False,
                        timeout=30,
                    )
                    if raw is not None and not raw.empty:
                        break
                    import time
                    time.sleep(1)
                except Exception:
                    import time
                    time.sleep(2)
            if raw is None or raw.empty:
                logger.warning(f"Sin datos para {ticker} tras 3 intentos")
                failed.append(ticker)
                continue

            # Flatten MultiIndex columns if present
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)

            df = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
            df.index = pd.to_datetime(df.index).tz_localize(None)
            df.index.name = "Date"
            df["ticker"] = ticker
            df = _validate_and_flag(df, ticker)
            results[ticker] = df
            logger.info(f"  [OK] {ticker}: {len(df)} filas ({df.index[0].date()} -> {df.index[-1].date()})")

        except Exception as e:
            logger.error(f"  [X] Error descargando {ticker}: {e}")
            failed.append(ticker)

    if failed:
        logger.warning(f"Tickers fallidos: {failed}")

    # Guardar caché
    if results:
        df_combined = pd.concat(results.values())
        df_combined.to_parquet(cache_file)
        with open(meta_file, "w", encoding='utf-8') as f:
            json.dump({"tickers": tickers, "start": start, "end": end,
                       "downloaded_at": datetime.now().isoformat(), "failed": failed}, f)
        logger.info(f"Caché guardada: {cache_file.name}")

    return results


def _validate_and_flag(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Valida calidad de datos y añade columna quality_flag."""
    params = get_params()
    zscore_threshold = params["data"]["outlier_zscore"]
    max_gap = params["data"]["max_gap_days"]

    df = df.copy()
    df["quality_flag"] = "CLEAN"

    # Detectar NaN
    nan_mask = df[["Open", "High", "Low", "Close", "Volume"]].isna().any(axis=1)
    if nan_mask.any():
        logger.warning(f"{ticker}: {nan_mask.sum()} filas con NaN -- imputando con forward fill")
        df.loc[nan_mask, "quality_flag"] = "IMPUTED"
        df[["Open", "High", "Low", "Close", "Volume"]] = (
            df[["Open", "High", "Low", "Close", "Volume"]].ffill().bfill()
        )

    # Detectar outliers en retornos
    returns = df["Close"].pct_change()
    z_scores = (returns - returns.mean()) / (returns.std() + 1e-10)
    outlier_mask = z_scores.abs() > zscore_threshold
    if outlier_mask.any():
        logger.warning(f"{ticker}: {outlier_mask.sum()} outliers detectados (|Z| > {zscore_threshold})")
        df.loc[outlier_mask, "quality_flag"] = "OUTLIER"

    # Detectar gaps temporales
    if len(df) > 1:
        gaps = df.index.to_series().diff().dt.days
        large_gaps = gaps[gaps > max_gap]
        if len(large_gaps) > 0:
            logger.warning(f"{ticker}: {len(large_gaps)} gaps > {max_gap} días detectados")

    return df


def _split_by_ticker(df_all: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    if "ticker" not in df_all.columns:
        return {}
    return {ticker: group.drop(columns=["ticker"])
            for ticker, group in df_all.groupby("ticker")}


def get_price_matrix(
    price_data: Dict[str, pd.DataFrame],
    column: str = "Close",
) -> pd.DataFrame:
    """
    Construye una matriz de precios: filas=fechas, columnas=tickers.

    Args:
        price_data: Dict retornado por download_prices().
        column: Columna a usar ('Close', 'Volume', etc.).

    Returns:
        DataFrame con precios alineados.
    """
    frames = {ticker: df[column].rename(ticker) for ticker, df in price_data.items()}
    matrix = pd.concat(frames.values(), axis=1)
    matrix = matrix.ffill().dropna(how="all")
    return matrix


def get_returns_matrix(price_matrix: pd.DataFrame) -> pd.DataFrame:
    """Calcula retornos logarítmicos diarios."""
    return np.log(price_matrix / price_matrix.shift(1)).dropna()
