"""
alpaca_broker.py - Conector con Alpaca Markets para paper trading real.

Alpaca ofrece:
  - Paper trading GRATIS con datos reales en tiempo real
  - API REST simple y bien documentada
  - Sin minimo de capital
  - Datos OHLCV historicos y en tiempo real
  - WebSocket para precios en tiempo real

Setup (5 minutos):
  1. Registrate en https://alpaca.markets (gratis)
  2. Ve a Paper Trading -> API Keys
  3. Genera tu API Key y Secret Key
  4. Configura en config/alpaca.yaml o variables de entorno:
       ALPACA_API_KEY=PKxxxxxxxxxxxxxxxx
       ALPACA_SECRET_KEY=xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
  5. Ejecuta: python alpaca_broker.py --test

Uso:
  python alpaca_broker.py --status          # Ver cuenta y posiciones
  python alpaca_broker.py --sync            # Sincronizar con senales del sistema
  python alpaca_broker.py --ejecutar        # Ejecutar senales pendientes en Alpaca
  python alpaca_broker.py --cerrar AAPL     # Cerrar posicion manualmente
  python alpaca_broker.py --test            # Verificar conexion
"""
import sys
import os
import json
import argparse
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests

sys.path.insert(0, str(Path(__file__).parent))

os.environ["PYTHONIOENCODING"] = "utf-8"
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from src.logger import get_logger
logger = get_logger(__name__)

# Alpaca endpoints
PAPER_BASE_URL = "https://paper-api.alpaca.markets"
DATA_BASE_URL  = "https://data.alpaca.markets"

# Config path
ALPACA_CONFIG  = Path(__file__).parent / "config" / "alpaca.yaml"


def load_alpaca_config() -> Dict:
    """Carga credenciales de Alpaca desde archivo o variables de entorno."""
    api_key    = os.environ.get("ALPACA_API_KEY", "")
    secret_key = os.environ.get("ALPACA_SECRET_KEY", "")

    if ALPACA_CONFIG.exists():
        try:
            import yaml
            cfg = yaml.safe_load(open(ALPACA_CONFIG, encoding="utf-8")) or {}
            api_key    = api_key    or cfg.get("api_key", "")
            secret_key = secret_key or cfg.get("secret_key", "")
        except Exception:
            pass

    return {
        "api_key":    api_key,
        "secret_key": secret_key,
        "enabled":    bool(api_key) and api_key != "PEGA_AQUI_TU_API_KEY",
        "base_url":   PAPER_BASE_URL,
    }


def get_headers() -> Dict:
    cfg = load_alpaca_config()
    return {
        "APCA-API-KEY-ID":     cfg["api_key"],
        "APCA-API-SECRET-KEY": cfg["secret_key"],
        "Content-Type":        "application/json",
    }


class AlpacaClient:
    """Cliente para la API de Alpaca Paper Trading."""

    def __init__(self):
        self.cfg = load_alpaca_config()
        self.base = self.cfg["base_url"]
        self.headers = get_headers()

    def _get(self, endpoint: str, params: Dict = None) -> Optional[Dict]:
        try:
            r = requests.get(
                f"{self.base}{endpoint}",
                headers=self.headers,
                params=params,
                timeout=15,
            )
            r.raise_for_status()
            return r.json()
        except requests.exceptions.HTTPError as e:
            logger.error(f"Alpaca API error {r.status_code}: {r.text}")
            return None
        except Exception as e:
            logger.error(f"Alpaca connection error: {e}")
            return None

    def _post(self, endpoint: str, data: Dict) -> Optional[Dict]:
        try:
            r = requests.post(
                f"{self.base}{endpoint}",
                headers=self.headers,
                json=data,
                timeout=15,
            )
            r.raise_for_status()
            return r.json()
        except requests.exceptions.HTTPError as e:
            logger.error(f"Alpaca POST error {r.status_code}: {r.text}")
            return None
        except Exception as e:
            logger.error(f"Alpaca connection error: {e}")
            return None

    def _delete(self, endpoint: str) -> bool:
        try:
            r = requests.delete(
                f"{self.base}{endpoint}",
                headers=self.headers,
                timeout=15,
            )
            return r.status_code in (200, 204)
        except Exception as e:
            logger.error(f"Alpaca DELETE error: {e}")
            return False

    #  CUENTA 

    def get_account(self) -> Optional[Dict]:
        """Obtiene informacion de la cuenta."""
        return self._get("/v2/account")

    def get_buying_power(self) -> float:
        account = self.get_account()
        if account:
            return float(account.get("buying_power", 0))
        return 0.0

    def get_portfolio_value(self) -> float:
        account = self.get_account()
        if account:
            return float(account.get("portfolio_value", 0))
        return 0.0

    #  POSICIONES 

    def get_positions(self) -> List[Dict]:
        """Obtiene todas las posiciones abiertas con P&L en tiempo real."""
        data = self._get("/v2/positions")
        if not data:
            return []
        return data

    def get_position(self, symbol: str) -> Optional[Dict]:
        return self._get(f"/v2/positions/{symbol}")

    def close_position(self, symbol: str) -> bool:
        """Cierra una posicion por completo con orden de mercado."""
        return self._delete(f"/v2/positions/{symbol}")

    def close_all_positions(self) -> bool:
        """Cierra todas las posiciones. USAR CON CUIDADO."""
        return self._delete("/v2/positions")

    #  ORDENES 

    def submit_market_order(
        self,
        symbol: str,
        qty: float,
        side: str,  # "buy" o "sell"
        time_in_force: str = "day",
    ) -> Optional[Dict]:
        """
        Envia orden de mercado.

        Args:
            symbol: ticker (ej: "SPY")
            qty: numero de acciones (puede ser fraccionario)
            side: "buy" o "sell"
            time_in_force: "day" (expira al cierre) o "gtc" (hasta cancelar)
        """
        order = {
            "symbol":        symbol.upper(),
            "qty":           str(round(qty, 2)),
            "side":          side,
            "type":          "market",
            "time_in_force": time_in_force,
        }
        result = self._post("/v2/orders", order)
        if result:
            logger.info(f"Alpaca order: {side.upper()} {qty} {symbol} @ market | ID: {result.get('id','?')}")
        return result

    def submit_bracket_order(
        self,
        symbol: str,
        qty: float,
        side: str,
        stop_loss: float,
        take_profit: float,
    ) -> Optional[Dict]:
        """
        Envia orden bracket (entrada + stop loss + take profit automaticos).
        La forma mas profesional de entrar en una posicion.
        """
        order = {
            "symbol":        symbol.upper(),
            "qty":           str(round(qty, 2)),
            "side":          side,
            "type":          "market",
            "time_in_force": "gtc",
            "order_class":   "bracket",
            "stop_loss":     {"stop_price": str(round(stop_loss, 2))},
            "take_profit":   {"limit_price": str(round(take_profit, 2))},
        }
        result = self._post("/v2/orders", order)
        if result:
            logger.info(
                f"Alpaca bracket: {side.upper()} {qty} {symbol} | "
                f"SL=${stop_loss:.2f} TP=${take_profit:.2f} | "
                f"ID: {result.get('id','?')}"
            )
        return result

    def get_orders(self, status: str = "all", limit: int = 20) -> List[Dict]:
        return self._get("/v2/orders", params={"status": status, "limit": limit}) or []

    def cancel_order(self, order_id: str) -> bool:
        return self._delete(f"/v2/orders/{order_id}")

    #  DATOS DE MERCADO 

    def get_latest_quote(self, symbol: str) -> Optional[Dict]:
        """Obtiene precio actual bid/ask de un activo."""
        try:
            r = requests.get(
                f"{DATA_BASE_URL}/v2/stocks/{symbol}/quotes/latest",
                headers=self.headers,
                timeout=10,
            )
            r.raise_for_status()
            return r.json()
        except Exception:
            return None

    def get_current_price(self, symbol: str) -> Optional[float]:
        """Obtiene el precio actual de mercado."""
        quote = self.get_latest_quote(symbol)
        if quote and "quote" in quote:
            ap = quote["quote"].get("ap")  # ask price
            bp = quote["quote"].get("bp")  # bid price
            if ap and bp:
                return round((float(ap) + float(bp)) / 2, 2)
        # Fallback: ultimo bar
        try:
            r = requests.get(
                f"{DATA_BASE_URL}/v2/stocks/{symbol}/bars/latest",
                headers=self.headers,
                timeout=10,
            )
            r.raise_for_status()
            bar = r.json().get("bar", {})
            return round(float(bar.get("c", 0)), 2)
        except Exception:
            return None

    def get_bars(self, symbol: str, timeframe: str = "1Day", limit: int = 252) -> List[Dict]:
        """Obtiene barras historicas OHLCV."""
        try:
            r = requests.get(
                f"{DATA_BASE_URL}/v2/stocks/{symbol}/bars",
                headers=self.headers,
                params={"timeframe": timeframe, "limit": limit, "adjustment": "all"},
                timeout=15,
            )
            r.raise_for_status()
            return r.json().get("bars", [])
        except Exception:
            return []

    def is_market_open(self) -> bool:
        """Verifica si el mercado esta abierto ahora mismo."""
        clock = self._get("/v2/clock")
        if clock:
            return bool(clock.get("is_open", False))
        return False


#  FUNCIONES DE ALTO NIVEL 

def sync_signals_to_alpaca(min_score: float = 60.0, dry_run: bool = True) -> List[Dict]:
    """
    Sincroniza las senales del sistema con Alpaca Paper Trading.
    Genera las ordenes necesarias basandose en las senales actuales.

    Args:
        min_score: Score minimo para ejecutar (default: 60)
        dry_run: Si True, solo muestra las ordenes sin ejecutarlas

    Returns:
        Lista de acciones tomadas/propuestas.
    """
    import logging
    logging.disable(logging.WARNING)

    client = AlpacaClient()
    if not client.cfg["enabled"]:
        print("Alpaca no configurado. Ver config/alpaca.yaml")
        return []

    # Cargar senales del sistema
    from src.ingestion.data_manager import load_real_data, get_data_status
    from src.ingestion.macro_data import build_macro_score
    from src.features.technical import compute_all_indicators, detect_divergences
    from src.analysis.regime_detector import get_current_regime
    from src.analysis.signal_engine import generate_signals_batch

    print("Cargando datos para sincronizacion con Alpaca...")
    price_data, macro_data, is_real = load_real_data()
    ms = build_macro_score(macro_data)

    ind = {}
    for t, df in price_data.items():
        try:
            ind[t] = detect_divergences(compute_all_indicators(df))
        except Exception:
            pass

    vix_s = macro_data.get("vix")
    spy_k = "SPY" if "SPY" in ind else list(ind.keys())[0]
    regime_info = get_current_regime(ind[spy_k], vix_s)
    regime = regime_info["regime"]
    signals = generate_signals_batch(price_data, ind, ms, regime)

    # Obtener estado actual de Alpaca
    account   = client.get_account()
    positions = client.get_positions()
    open_tickers = {p["symbol"] for p in positions}
    buying_power = float(account.get("buying_power", 0)) if account else 0

    actions = []
    actionable = [s for s in signals if s.get("score", 0) >= min_score
                  and s.get("signal") in ("LONG", "STRONG_LONG")]

    print(f"\nCuenta Alpaca:")
    print(f"  Portfolio value: ${float(account.get('portfolio_value',0)):,.2f}" if account else "  Error leyendo cuenta")
    print(f"  Buying power:    ${buying_power:,.2f}")
    print(f"  Posiciones abiertas: {len(positions)}")
    print(f"\nSenales accionables (score>={min_score}): {len(actionable)}")

    for sig in actionable:
        ticker = sig["ticker"]
        price_info = sig["price"]
        entry  = price_info.get("entry", 0)
        stop   = price_info.get("stop_loss", 0)
        target = price_info.get("target", 0)
        score  = sig.get("score", 0)

        # Obtener precio real de Alpaca si disponible
        real_price = client.get_current_price(ticker)
        if real_price:
            entry = real_price
            risk_per_share = abs(entry - stop)
            if risk_per_share > 0:
                stop  = round(entry - risk_per_share, 2)
                target = round(entry + risk_per_share * 1.5, 2)

        # Calcular shares basado en riesgo 2%
        max_risk = buying_power * 0.02
        max_pos  = buying_power * 0.08
        risk_per_share = abs(entry - stop)
        if risk_per_share > 0:
            shares = min(max_risk / risk_per_share, max_pos / entry)
            shares = max(1, round(shares, 2))
        else:
            shares = round(max_pos / entry, 2)

        action = {
            "ticker":    ticker,
            "signal":    sig["signal"],
            "score":     score,
            "entry":     entry,
            "stop":      stop,
            "target":    target,
            "shares":    shares,
            "invested":  round(shares * entry, 2),
            "in_alpaca": ticker in open_tickers,
        }

        if ticker in open_tickers:
            action["status"] = "SKIP - posicion ya abierta en Alpaca"
        elif not dry_run:
            result = client.submit_bracket_order(ticker, shares, "buy", stop, target)
            action["status"] = "EJECUTADA" if result else "ERROR"
            action["order_id"] = result.get("id") if result else None
        else:
            action["status"] = "SIMULADO (dry_run=True)"

        actions.append(action)
        status_icon = "[OK]" if "EJECUTADA" in action["status"] else "[--]"
        print(f"\n  {status_icon} {sig['signal']:16} {ticker:6} score={score:.0f} "
              f"entrada=${entry:.2f} SL=${stop:.2f} TP=${target:.2f} "
              f"qty={shares} inversion=${shares*entry:,.0f}")
        print(f"     -> {action['status']}")

    return actions


def show_alpaca_status():
    """Muestra el estado completo de la cuenta de Alpaca."""
    client = AlpacaClient()
    if not client.cfg["enabled"]:
        print("\nAlpaca no configurado.")
        print("Edita config/alpaca.yaml con tus credenciales.")
        return

    account = client.get_account()
    if not account:
        print("Error conectando con Alpaca. Verifica tus credenciales.")
        return

    positions = client.get_positions()
    orders    = client.get_orders(status="open")

    print("\n" + "=" * 58)
    print("  ALPACA PAPER TRADING - Estado de cuenta")
    print("=" * 58)
    print(f"\n  Portfolio value:  ${float(account.get('portfolio_value',0)):>12,.2f}")
    print(f"  Equity:           ${float(account.get('equity',0)):>12,.2f}")
    print(f"  Buying power:     ${float(account.get('buying_power',0)):>12,.2f}")
    print(f"  Cash:             ${float(account.get('cash',0)):>12,.2f}")

    pnl_day = float(account.get("unrealized_pl", 0))
    pnl_pct = float(account.get("unrealized_plpc", 0)) * 100
    icon = "[+]" if pnl_day >= 0 else "[-]"
    print(f"  P&L no realizado: ${pnl_day:>+12,.2f} ({pnl_pct:+.2f}%)")

    mkt_open = client.is_market_open()
    print(f"\n  Mercado: {'ABIERTO' if mkt_open else 'CERRADO'}")

    if positions:
        print(f"\n  Posiciones abiertas ({len(positions)}):")
        print(f"  {'Ticker':<8} {'Qty':>6} {'Precio':<10} {'Val.Mkt':>12} {'P&L':>12} {'P&L%':>7}")
        print("  " + "-" * 58)
        for p in positions:
            qty      = float(p.get("qty", 0))
            avg_buy  = float(p.get("avg_entry_price", 0))
            cur_px   = float(p.get("current_price", 0))
            mkt_val  = float(p.get("market_value", 0))
            unreal   = float(p.get("unrealized_pl", 0))
            unreal_p = float(p.get("unrealized_plpc", 0)) * 100
            col = "+" if unreal >= 0 else ""
            print(f"  {p['symbol']:<8} {qty:>6.1f} ${avg_buy:<9.2f} ${mkt_val:>11,.2f} "
                  f"${unreal:>+11,.2f} {col}{unreal_p:.1f}%")

    if orders:
        print(f"\n  Ordenes pendientes ({len(orders)}):")
        for o in orders[:5]:
            print(f"  {o.get('side','').upper():5} {o.get('symbol',''):8} "
                  f"qty={o.get('qty','?')} type={o.get('type','?')}")

    print()


def main():
    parser = argparse.ArgumentParser(description="Alpaca Broker Connector - Market Analyzer v5")
    parser.add_argument("--status",   action="store_true", help="Ver estado de cuenta Alpaca")
    parser.add_argument("--sync",     action="store_true", help="Ver senales propuestas para Alpaca")
    parser.add_argument("--ejecutar", action="store_true", help="Ejecutar senales en Alpaca (REAL)")
    parser.add_argument("--cerrar",   type=str,            help="Cerrar posicion (ej: --cerrar SPY)")
    parser.add_argument("--test",     action="store_true", help="Test de conexion")
    parser.add_argument("--score",    type=float, default=60.0, help="Score minimo (default: 60)")
    args = parser.parse_args()

    if args.test:
        print("\nTestando conexion con Alpaca...")
        client = AlpacaClient()
        if not client.cfg["enabled"]:
            print("[X] Alpaca no configurado.")
            print("    Crea config/alpaca.yaml con:")
            print("    api_key: TU_API_KEY")
            print("    secret_key: TU_SECRET_KEY")
            return
        account = client.get_account()
        if account:
            print(f"[OK] Conectado como: {account.get('id','?')}")
            print(f"     Portfolio: ${float(account.get('portfolio_value',0)):,.2f}")
            print(f"     Estado: {account.get('status','?')}")
        else:
            print("[X] Error conectando. Verifica las credenciales.")

    elif args.status:
        show_alpaca_status()

    elif args.sync:
        print("\nSincronizacion en modo simulado (dry_run=True)...")
        sync_signals_to_alpaca(min_score=args.score, dry_run=True)

    elif args.ejecutar:
        confirm = input("\nEjecutar senales en Alpaca PAPER TRADING? (escribe 'SI' para confirmar): ")
        if confirm.strip().upper() == "SI":
            sync_signals_to_alpaca(min_score=args.score, dry_run=False)
        else:
            print("Cancelado.")

    elif args.cerrar:
        client = AlpacaClient()
        confirm = input(f"Cerrar posicion {args.cerrar.upper()}? (s/n): ")
        if confirm.lower() == "s":
            success = client.close_position(args.cerrar.upper())
            print("[OK] Posicion cerrada." if success else "[X] Error cerrando posicion.")

    else:
        show_alpaca_status()


if __name__ == "__main__":
    main()
