"""
paper_trading.py - Motor de paper trading automatico.

Ejecuta las senales del sistema en una cuenta simulada con dinero ficticio.
Permite validar la estrategia con condiciones reales antes de usar dinero real.

Caracteristicas:
  - Capital inicial configurable (default: 100,000 USD)
  - Ejecuta automaticamente señales LONG/SHORT generadas por el sistema
  - Respeta limites de posicion (max 10% por activo)
  - Aplica comision y slippage reales
  - Registra todas las operaciones en SQLite
  - Genera informe diario de P&L vs benchmark (SPY)
  - Detecta stops y targets automaticamente

Uso:
  python paper_trading.py                 # Ver estado actual
  python paper_trading.py --ejecutar      # Ejecutar senales pendientes
  python paper_trading.py --reset         # Reiniciar con capital inicial
  python paper_trading.py --informe       # Informe detallado de performance
"""
import sys
import os
import sqlite3
import json
import argparse
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

os.environ["PYTHONIOENCODING"] = "utf-8"
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from src.logger import get_logger
from src.config_loader import get_params

logger = get_logger(__name__)

DB_PATH = Path(__file__).parent / "data" / "db" / "paper_trading.db"
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

INITIAL_CAPITAL = 100_000.0
COMMISSION = 0.001   # 0.1%
SLIPPAGE   = 0.0005  # 0.05%
MAX_POSITION_PCT = 0.08  # Max 8% por posicion (reducido de 10% para mejor diversificacion)


class PaperTradingEngine:
    """Motor de paper trading con ejecucion automatica de senales."""

    def __init__(self, initial_capital: float = INITIAL_CAPITAL):
        self.initial_capital = initial_capital
        self._init_db()

    def _conn(self):
        return sqlite3.connect(DB_PATH)

    def _init_db(self):
        with self._conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS pt_account (
                    id INTEGER PRIMARY KEY,
                    cash REAL DEFAULT 100000,
                    initial_capital REAL DEFAULT 100000,
                    created_at TEXT,
                    last_updated TEXT
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS pt_positions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticker TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    shares REAL NOT NULL,
                    entry_price REAL NOT NULL,
                    stop_loss REAL NOT NULL,
                    target REAL NOT NULL,
                    entry_date TEXT NOT NULL,
                    signal_score REAL DEFAULT 0,
                    status TEXT DEFAULT 'OPEN',
                    exit_price REAL,
                    exit_date TEXT,
                    exit_reason TEXT,
                    pnl_amount REAL DEFAULT 0,
                    pnl_pct REAL DEFAULT 0
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS pt_trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticker TEXT,
                    action TEXT,
                    shares REAL,
                    price REAL,
                    commission REAL,
                    date TEXT,
                    notes TEXT
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS pt_daily_pnl (
                    date TEXT PRIMARY KEY,
                    portfolio_value REAL,
                    cash REAL,
                    positions_value REAL,
                    daily_pnl REAL,
                    daily_pnl_pct REAL,
                    benchmark_close REAL
                )
            """)
            # Inicializar cuenta si no existe
            existing = conn.execute("SELECT id FROM pt_account").fetchone()
            if not existing:
                conn.execute("""
                    INSERT INTO pt_account (id, cash, initial_capital, created_at, last_updated)
                    VALUES (1, ?, ?, ?, ?)
                """, (self.initial_capital, self.initial_capital,
                      datetime.now().isoformat(), datetime.now().isoformat()))
            conn.commit()

    #  CUENTA 

    def get_cash(self) -> float:
        with self._conn() as conn:
            row = conn.execute("SELECT cash FROM pt_account WHERE id=1").fetchone()
            return float(row[0]) if row else self.initial_capital

    def _update_cash(self, new_cash: float):
        with self._conn() as conn:
            conn.execute(
                "UPDATE pt_account SET cash=?, last_updated=? WHERE id=1",
                (new_cash, datetime.now().isoformat())
            )
            conn.commit()

    #  EJECUTAR SENAL 

    def execute_signal(self, signal: Dict, current_price: Optional[float] = None) -> Dict:
        """
        Ejecuta una senal del sistema en la cuenta de paper trading.
        Respeta limites de posicion y capital disponible.
        """
        ticker = signal.get("ticker", "")
        sig    = signal.get("signal", "NEUTRAL")
        score  = signal.get("score", 50)
        price_data = signal.get("price", {})

        if sig == "NEUTRAL":
            return {"action": "SKIP", "reason": "Senal NEUTRAL - no operar"}

        entry_price = current_price or price_data.get("entry", 0)
        stop_loss   = price_data.get("stop_loss", entry_price * 0.95)
        target      = price_data.get("target", entry_price * 1.10)

        if entry_price <= 0:
            return {"action": "ERROR", "reason": "Precio invalido"}

        # Verificar limites antes de ejecutar
        MAX_OPEN_POSITIONS = 8
        with self._conn() as conn:
            existing = conn.execute(
                "SELECT id FROM pt_positions WHERE ticker=? AND status='OPEN'",
                (ticker,)
            ).fetchone()
            if existing:
                return {"action": "SKIP", "reason": f"Ya hay posicion abierta en {ticker}"}
            
            total_open = conn.execute(
                "SELECT COUNT(*) FROM pt_positions WHERE status='OPEN'"
            ).fetchone()[0]
            if total_open >= MAX_OPEN_POSITIONS:
                return {"action": "SKIP", "reason": f"Limite de posiciones alcanzado ({MAX_OPEN_POSITIONS})"}
                
            # Verificar riesgo agregado: no mas del 10% del portfolio en riesgo total
            open_rows = conn.execute(
                "SELECT entry_price, stop_loss, shares FROM pt_positions WHERE status='OPEN'"
            ).fetchall()
            total_risk = sum(abs(r[0]-r[1])*r[2] for r in open_rows)
            account_row = conn.execute("SELECT cash, initial_capital FROM pt_account WHERE id=1").fetchone()
            total_capital = float(account_row[1]) if account_row else 100000
            if total_risk / total_capital > 0.10:
                return {"action": "SKIP", "reason": f"Riesgo agregado maximo alcanzado ({total_risk/total_capital*100:.1f}% > 10%)"}

        # Calcular tamaño de posicion basado en riesgo
        # Reducir tamaño automaticamente en semanas de alto riesgo macro
        cash = self.get_cash()
        
        calendar_multiplier = 1.0
        try:
            from src.calendar.economic_calendar import get_upcoming_events, get_risk_assessment
            events = get_upcoming_events(days_ahead=3, min_impact="HIGH")
            cal_risk = get_risk_assessment(events)
            if cal_risk.get("risk_level") == "VERY_HIGH":
                calendar_multiplier = 0.50  # Mitad de tamano en semanas Fed/NFP
            elif cal_risk.get("risk_level") == "HIGH":
                calendar_multiplier = 0.70  # 70% en semanas de alto riesgo
        except Exception:
            pass

        max_invest = cash * MAX_POSITION_PCT * calendar_multiplier
        risk_per_share = abs(entry_price - stop_loss)
        max_risk_pct = 0.02 * calendar_multiplier  # Reducir riesgo en semanas clave
        max_risk_amount = cash * max_risk_pct

        if risk_per_share > 0:
            shares_by_risk = max_risk_amount / risk_per_share
            shares_by_capital = max_invest / entry_price
            shares = min(shares_by_risk, shares_by_capital)
            shares = max(1, int(shares))
        else:
            shares = int(max_invest / entry_price)

        invest_amount = shares * entry_price
        commission_cost = invest_amount * (COMMISSION + SLIPPAGE)
        total_cost = invest_amount + commission_cost

        if total_cost > cash:
            shares = int((cash * 0.95) / (entry_price * (1 + COMMISSION + SLIPPAGE)))
            if shares < 1:
                return {"action": "SKIP", "reason": "Capital insuficiente"}
            total_cost = shares * entry_price * (1 + COMMISSION + SLIPPAGE)

        # Filtro de score minimo - solo ejecutar senales con conviccion suficiente
        if score < 57:
            return {"action": "SKIP", "reason": f"Score insuficiente ({score:.0f} < 57)"}
            
        direction = "LONG" if "LONG" in sig else "SHORT"

        # Registrar posicion y operacion
        with self._conn() as conn:
            conn.execute("""
                INSERT INTO pt_positions
                (ticker, direction, shares, entry_price, stop_loss, target,
                 entry_date, signal_score, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'OPEN')
            """, (ticker, direction, shares, entry_price, stop_loss, target,
                  datetime.now().strftime("%Y-%m-%d %H:%M"), score))

            conn.execute("""
                INSERT INTO pt_trades (ticker, action, shares, price, commission, date, notes)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (ticker, f"BUY_{direction}", shares, entry_price,
                  commission_cost, datetime.now().strftime("%Y-%m-%d %H:%M"),
                  f"Signal score={score:.0f}"))
            conn.commit()

        self._update_cash(cash - total_cost)

        result = {
            "action": "EXECUTED",
            "ticker": ticker,
            "direction": direction,
            "shares": shares,
            "entry_price": round(entry_price, 2),
            "stop_loss": round(stop_loss, 2),
            "target": round(target, 2),
            "invested": round(invest_amount, 2),
            "commission": round(commission_cost, 2),
            "cash_remaining": round(self.get_cash(), 2),
        }
        logger.info(f"PAPER TRADE: {direction} {ticker} x{shares} @ ${entry_price:.2f} | "
                    f"Stop=${stop_loss:.2f} | Target=${target:.2f} | Cash=${self.get_cash():,.0f}")
        return result

    #  ACTUALIZAR POSICIONES 

    def update_positions(self, current_prices: Dict[str, float]) -> List[Dict]:
        """
        Actualiza el valor de las posiciones abiertas.
        Cierra automaticamente las que hayan tocado stop o target.
        """
        closed = []
        with self._conn() as conn:
            cur = conn.execute(
                "SELECT * FROM pt_positions WHERE status='OPEN'"
            )
            cols = [d[0] for d in cur.description]
            positions = [dict(zip(cols, row)) for row in cur.fetchall()]

        for pos in positions:
            ticker = pos["ticker"]
            if ticker not in current_prices:
                continue

            price = current_prices[ticker]
            direction = pos["direction"]
            entry = pos["entry_price"]
            stop  = pos["stop_loss"]
            target = pos["target"]
            shares = pos["shares"]

            if direction == "LONG":
                pnl_pct = (price - entry) / entry * 100
                stop_hit   = price <= stop
                target_hit = price >= target
            else:
                pnl_pct = (entry - price) / entry * 100
                stop_hit   = price >= stop
                target_hit = price <= target

            pnl_amount = pnl_pct / 100 * entry * shares
            exit_reason = None

            if stop_hit:
                exit_reason = "STOP"
            elif target_hit:
                exit_reason = "TARGET"

            if exit_reason:
                commission_cost = price * shares * (COMMISSION + SLIPPAGE)
                proceeds = price * shares - commission_cost
                new_cash = self.get_cash() + proceeds

                with self._conn() as conn:
                    conn.execute("""
                        UPDATE pt_positions SET status='CLOSED', exit_price=?,
                        exit_date=?, exit_reason=?, pnl_amount=?, pnl_pct=?
                        WHERE id=?
                    """, (price, datetime.now().strftime("%Y-%m-%d %H:%M"),
                          exit_reason, round(pnl_amount, 2), round(pnl_pct, 2), pos["id"]))
                    conn.execute("""
                        INSERT INTO pt_trades (ticker, action, shares, price, commission, date, notes)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                    """, (ticker, f"SELL_{exit_reason}", shares, price,
                          commission_cost, datetime.now().strftime("%Y-%m-%d %H:%M"),
                          f"P&L={pnl_pct:+.1f}%"))
                    conn.commit()

                self._update_cash(new_cash)
                closed.append({
                    "ticker": ticker, "exit_reason": exit_reason,
                    "pnl_pct": round(pnl_pct, 2), "pnl_amount": round(pnl_amount, 2),
                    "winner": pnl_pct > 0,
                })
                icon = "[OK]" if pnl_pct > 0 else "[X]"
                logger.info(f"PAPER CLOSE {icon}: {ticker} {exit_reason} | P&L={pnl_pct:+.1f}% (${pnl_amount:+.0f})")

        return closed

    #  RESUMEN 

    def get_summary(self, current_prices: Optional[Dict] = None) -> Dict:
        """Resumen completo del portfolio de paper trading."""
        with self._conn() as conn:
            cash_row = conn.execute("SELECT cash, initial_capital FROM pt_account WHERE id=1").fetchone()
            cash = float(cash_row[0]) if cash_row else self.initial_capital
            initial = float(cash_row[1]) if cash_row else self.initial_capital

            cur = conn.execute("SELECT * FROM pt_positions WHERE status='OPEN'")
            cols = [d[0] for d in cur.description]
            open_pos = [dict(zip(cols, row)) for row in cur.fetchall()]

            cur2 = conn.execute("SELECT * FROM pt_positions WHERE status='CLOSED' ORDER BY exit_date DESC")
            cols2 = [d[0] for d in cur2.description]
            closed_pos = [dict(zip(cols2, row)) for row in cur2.fetchall()]

        # Calcular valor posiciones abiertas
        positions_value = 0.0
        for pos in open_pos:
            ticker = pos["ticker"]
            price = (current_prices or {}).get(ticker, pos["entry_price"])
            positions_value += price * pos["shares"]

        total_value = cash + positions_value
        total_pnl = total_value - initial
        total_pnl_pct = (total_pnl / initial) * 100

        # Estadisticas trades cerrados
        winners = [p for p in closed_pos if p.get("pnl_pct", 0) > 0]
        losers  = [p for p in closed_pos if p.get("pnl_pct", 0) <= 0]
        win_rate = len(winners) / len(closed_pos) * 100 if closed_pos else 0

        avg_win  = np.mean([p["pnl_pct"] for p in winners]) if winners else 0
        avg_loss = abs(np.mean([p["pnl_pct"] for p in losers])) if losers else 1
        pf = (avg_win * len(winners)) / (avg_loss * len(losers) + 1e-8) if closed_pos else 0

        return {
            "cash": round(cash, 2),
            "positions_value": round(positions_value, 2),
            "total_value": round(total_value, 2),
            "initial_capital": initial,
            "total_pnl": round(total_pnl, 2),
            "total_pnl_pct": round(total_pnl_pct, 2),
            "open_positions": len(open_pos),
            "closed_positions": len(closed_pos),
            "win_rate": round(win_rate, 1),
            "profit_factor": round(pf, 2),
            "avg_win_pct": round(avg_win, 2),
            "avg_loss_pct": round(avg_loss, 2),
            "positions_detail": open_pos,
            "last_trades": closed_pos[:10],
        }

    def reset(self):
        """Reinicia el portfolio con capital inicial."""
        with self._conn() as conn:
            conn.execute("UPDATE pt_account SET cash=?, last_updated=? WHERE id=1",
                        (self.initial_capital, datetime.now().isoformat()))
            conn.execute("UPDATE pt_positions SET status='RESET' WHERE status='OPEN'")
            conn.commit()
        logger.info(f"Paper trading reiniciado con ${self.initial_capital:,.0f}")


def run_paper_trading(show_report: bool = False):
    """Ejecuta el ciclo completo de paper trading con datos reales."""
    print("\n" + "=" * 55)
    print("  PAPER TRADING - Market Analyzer v5")
    print("=" * 55)

    engine = PaperTradingEngine(INITIAL_CAPITAL)

    # Cargar datos y generar senales
    import logging
    logging.disable(logging.WARNING)

    from src.ingestion.data_manager import load_real_data, get_current_prices, get_data_status
    from src.ingestion.macro_data import build_macro_score
    from src.features.technical import compute_all_indicators, detect_divergences
    from src.analysis.regime_detector import get_current_regime
    from src.analysis.signal_engine import generate_signals_batch
    from src.analysis.scenario_builder import build_scenarios

    print("\nCargando datos del mercado...")
    price_data, macro_data, is_real = load_real_data()
    status = get_data_status(price_data, is_real)
    print(f"  {status['mode']} | {status['n_assets']} activos | {status['freshness']}")

    ms = build_macro_score(macro_data)
    macro = float(ms.iloc[-1])
    ind = {}
    for t, df in price_data.items():
        try:
            ind[t] = detect_divergences(compute_all_indicators(df))
        except Exception:
            pass

    vix_s = macro_data.get("vix")
    spy_key = "SPY" if "SPY" in ind else list(ind.keys())[0]
    regime_info = get_current_regime(ind[spy_key], vix_s)
    regime = regime_info["regime"]

    signals = generate_signals_batch(price_data, ind, ms, regime)

    # Obtener precios actuales para actualizar posiciones
    open_tickers = [p["ticker"] for p in engine.get_summary()["positions_detail"]]
    current_prices = {}
    if open_tickers:
        print(f"\nActualizando precios de {len(open_tickers)} posiciones abiertas...")
        current_prices = get_current_prices(open_tickers)
        if not current_prices:
            # Fallback a precios del dataset
            current_prices = {
                t: float(price_data[t]["Close"].iloc[-1])
                for t in open_tickers if t in price_data
            }

    # Cerrar posiciones que tocaron stop o target
    closed = engine.update_positions(current_prices)
    if closed:
        print(f"\nPosiciones cerradas automaticamente: {len(closed)}")
        for c in closed:
            icon = "[OK]" if c["winner"] else "[X]"
            print(f"  {icon} {c['ticker']} {c['exit_reason']} | P&L: {c['pnl_pct']:+.1f}%")

    # Ejecutar nuevas senales accionables
    actionable = [s for s in signals if s.get("signal") in ("LONG", "STRONG_LONG", "SHORT", "STRONG_SHORT")]
    executed = 0
    print(f"\nSenales accionables: {len(actionable)}")

    for sig in actionable:
        ticker = sig["ticker"]
        price = float(price_data[ticker]["Close"].iloc[-1]) if ticker in price_data else None
        result = engine.execute_signal(sig, current_price=price)
        if result["action"] == "EXECUTED":
            executed += 1
            print(f"  EJECUTADO: {result['direction']} {ticker} x{result['shares']} @ ${result['entry_price']}")
            print(f"    Stop=${result['stop_loss']} | Target=${result['target']} | Cash=${result['cash_remaining']:,.0f}")
        elif result["action"] == "SKIP":
            print(f"  SKIP: {ticker} - {result['reason']}")

    # Resumen final
    summary = engine.get_summary(current_prices)
    print(f"\n{'=' * 55}")
    print("  RESUMEN PAPER TRADING")
    print(f"{'=' * 55}")
    print(f"  Capital inicial:    ${summary['initial_capital']:>10,.0f}")
    print(f"  Cash disponible:    ${summary['cash']:>10,.2f}")
    print(f"  Valor posiciones:   ${summary['positions_value']:>10,.2f}")
    print(f"  Valor total:        ${summary['total_value']:>10,.2f}")
    print(f"  P&L total:          ${summary['total_pnl']:>+10,.2f}  ({summary['total_pnl_pct']:+.1f}%)")
    print(f"  Posiciones abiertas: {summary['open_positions']}")
    print(f"  Trades cerrados:    {summary['closed_positions']}")
    if summary['closed_positions'] > 0:
        print(f"  Win Rate:           {summary['win_rate']:.0f}%")
        print(f"  Profit Factor:      {summary['profit_factor']:.2f}")
    print()

    if summary["positions_detail"]:
        print("  Posiciones abiertas:")
        for pos in summary["positions_detail"]:
            ticker = pos["ticker"]
            price = current_prices.get(ticker, pos["entry_price"])
            pnl = (price - pos["entry_price"]) / pos["entry_price"] * 100
            if pos["direction"] == "SHORT":
                pnl = -pnl
            icon = "[+]" if pnl >= 0 else "[-]"
            print(f"    {icon} {ticker:6s} {pos['direction']:5s} x{pos['shares']:3.0f} @ ${pos['entry_price']:.2f} -> ${price:.2f} | P&L: {pnl:+.1f}%")

    return summary


def main():
    parser = argparse.ArgumentParser(description="Paper Trading - Market Analyzer v5")
    parser.add_argument("--ejecutar", action="store_true", help="Ejecutar senales del dia")
    parser.add_argument("--reset", action="store_true", help="Reiniciar portfolio")
    parser.add_argument("--informe", action="store_true", help="Ver informe de performance")
    parser.add_argument("--capital", type=float, default=INITIAL_CAPITAL,
                       help=f"Capital inicial (default: {INITIAL_CAPITAL:,.0f})")
    args = parser.parse_args()

    engine = PaperTradingEngine(args.capital)

    if args.reset:
        confirm = input(f"Reiniciar portfolio con ${args.capital:,.0f}? (s/n): ")
        if confirm.lower() == "s":
            engine.reset()
            print("Portfolio reiniciado.")
        return

    run_paper_trading(show_report=args.informe)


if __name__ == "__main__":
    main()
