"""
data_manager.py - Gestor inteligente de datos reales vs sinteticos.

Logica:
  1. Intenta descargar datos reales de Yahoo Finance
  2. Si falla (sin internet, error API), usa datos sinteticos como fallback
  3. Informa claramente al usuario que modo esta usando
  4. Cachea datos reales para evitar re-descargas en la misma sesion
"""
import os
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, Optional, Tuple

import pandas as pd

from src.logger import get_logger
from src.config_loader import get_params, get_all_tickers

logger = get_logger(__name__)

CACHE_DIR = Path(__file__).parent.parent.parent / "data" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def check_internet() -> bool:
    """Verifica si hay conexion a internet."""
    try:
        import requests
        r = requests.get("https://query1.finance.yahoo.com", timeout=5)
        return r.status_code < 500
    except Exception:
        return False


def load_real_data(
    tickers: Optional[list] = None,
    lookback_years: int = 5,
    use_cache: bool = True,
) -> Tuple[Dict, Dict, bool]:
    """
    Carga datos reales del mercado con fallback a sinteticos.

    Returns:
        (price_data, macro_data, is_real) donde is_real indica si son datos reales
    """
    from src.ingestion.downloaders import download_prices
    from src.ingestion.macro_data import download_macro_data, build_macro_score, get_macro_context
    from src.ingestion.demo_data import generate_synthetic_market_data, generate_synthetic_macro_data

    if tickers is None:
        # Universo core para datos reales - los mas liquidos y fiables
        tickers = [
            "SPY", "QQQ", "IWM", "DIA",      # indices USA
            "XLK", "XLF", "XLV", "XLE",       # sectores
            "TLT", "IEF", "HYG", "LQD",       # bonos
            "GLD", "SLV", "USO",               # commodities
            "UUP", "FXE",                       # divisas
            "^VIX", "^TNX", "^IRX",            # macro
        ]

    logger.info("Verificando conexion a internet...")
    has_internet = check_internet()

    if not has_internet:
        logger.warning("Sin conexion a internet - usando datos sinteticos")
        price_data = generate_synthetic_market_data()
        macro_data = generate_synthetic_macro_data(price_data)
        return price_data, macro_data, False

    logger.info("Conexion OK - descargando datos reales del mercado...")
    try:
        price_data = download_prices(
            tickers=tickers,
            lookback_years=lookback_years,
            use_cache=use_cache,
        )

        if len(price_data) < 3:
            raise ValueError(f"Solo {len(price_data)} activos descargados - datos insuficientes")

        # Descargar macro
        macro_data = download_macro_data(
            lookback_years=lookback_years,
            use_cache=use_cache,
        )

        logger.info(f"Datos reales cargados: {len(price_data)} activos")
        return price_data, macro_data, True

    except Exception as e:
        logger.error(f"Error descargando datos reales: {e}")
        logger.warning("Fallback a datos sinteticos")
        price_data = generate_synthetic_market_data()
        macro_data = generate_synthetic_macro_data(price_data)
        return price_data, macro_data, False


def get_current_prices(tickers: list) -> Dict[str, float]:
    """
    Obtiene precios actuales (ultimo cierre disponible) para una lista de tickers.
    Usado por el tracker de posiciones para actualizar P&L.
    """
    try:
        import yfinance as yf
        prices = {}
        for ticker in tickers:
            try:
                t = yf.Ticker(ticker)
                hist = t.history(period="2d")
                if not hist.empty:
                    prices[ticker] = round(float(hist["Close"].iloc[-1]), 2)
            except Exception:
                pass
        return prices
    except Exception as e:
        logger.warning(f"No se pudieron obtener precios actuales: {e}")
        return {}


def get_data_status(price_data: Dict, is_real: bool) -> Dict:
    """
    Retorna informacion sobre el estado y calidad de los datos cargados.
    """
    if not price_data:
        return {"status": "ERROR", "message": "Sin datos"}

    # Fecha mas reciente
    latest_dates = []
    for df in price_data.values():
        if hasattr(df, "index") and len(df) > 0:
            latest_dates.append(df.index[-1])

    latest = max(latest_dates) if latest_dates else None
    oldest = min(latest_dates) if latest_dates else None

    # Calcular antiguedad en horas
    if latest:
        age_hours = (datetime.now() - pd.Timestamp(latest).to_pydatetime().replace(tzinfo=None)).total_seconds() / 3600
    else:
        age_hours = 999

    # Determinar si los datos son de hoy o de ayer (mercados cierran a las 16h ET)
    if age_hours < 30:
        freshness = "HOY"
    elif age_hours < 54:
        freshness = "AYER"
    else:
        freshness = f"HACE {int(age_hours/24)} DIAS"

    return {
        "is_real": is_real,
        "mode": "REAL" if is_real else "DEMO (sintetico)",
        "n_assets": len(price_data),
        "latest_date": str(latest.date()) if latest else "N/D",
        "freshness": freshness,
        "age_hours": round(age_hours, 1),
        "warning": None if is_real else "AVISO: Usando datos sinteticos - no operar con dinero real",
    }
