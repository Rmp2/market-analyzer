"""
Tracker de posiciones reales.

Registra posiciones abiertas y cerradas en SQLite.
Calcula P&L en tiempo real, compara con benchmark y
detecta cuando una posición alcanza stop-loss o target.

Uso básico:
  tracker = PositionTracker()
  tracker.open_position("AAPL", "LONG", entry_price=175.0, shares=10, stop=165.0, target=195.0)
  tracker.update_prices({"AAPL": 182.0})
  summary = tracker.get_portfolio_summary()
"""
import sqlite3
import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.logger import get_logger

logger = get_logger(__name__)

DB_PATH = Path(__file__).parent.parent.parent / "data" / "db" / "positions.db"


class PositionTracker:
    """Gestiona el registro y seguimiento de posiciones de inversión."""

    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _conn(self):
        return sqlite3.connect(self.db_path)

    def _init_db(self):
        """Crea las tablas si no existen."""
        with self._conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS positions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticker TEXT NOT NULL,
                    direction TEXT NOT NULL,        -- LONG / SHORT
                    entry_price REAL NOT NULL,
                    shares REAL NOT NULL,
                    stop_loss REAL NOT NULL,
                    target REAL NOT NULL,
                    entry_date TEXT NOT NULL,
                    signal_score REAL DEFAULT 0,
                    signal_reason TEXT DEFAULT '',
                    notes TEXT DEFAULT '',
                    status TEXT DEFAULT 'OPEN',     -- OPEN / CLOSED
                    exit_price REAL DEFAULT NULL,
                    exit_date TEXT DEFAULT NULL,
                    exit_reason TEXT DEFAULT NULL,  -- TARGET / STOP / MANUAL
                    current_price REAL DEFAULT NULL,
                    last_updated TEXT DEFAULT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS price_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticker TEXT NOT NULL,
                    price REAL NOT NULL,
                    date TEXT NOT NULL
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS portfolio_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    date TEXT NOT NULL,
                    total_value REAL,
                    cash REAL,
                    invested REAL,
                    unrealized_pnl REAL,
                    realized_pnl REAL,
                    benchmark_value REAL,
                    snapshot_data TEXT
                )
            """)
            conn.commit()
        logger.info("Base de datos de posiciones inicializada")

    #  ABRIR POSICIÓN 

    def open_position(
        self,
        ticker: str,
        direction: str,
        entry_price: float,
        shares: float,
        stop_loss: float,
        target: float,
        signal_score: float = 0,
        signal_reason: str = "",
        notes: str = "",
    ) -> int:
        """
        Registra una nueva posición abierta.

        Returns:
            ID de la posición creada.
        """
        with self._conn() as conn:
            cursor = conn.execute("""
                INSERT INTO positions
                (ticker, direction, entry_price, shares, stop_loss, target,
                 entry_date, signal_score, signal_reason, notes,
                 status, current_price, last_updated)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'OPEN', ?, ?)
            """, (
                ticker.upper(), direction.upper(), entry_price, shares,
                stop_loss, target,
                datetime.now().strftime("%Y-%m-%d %H:%M"),
                signal_score, signal_reason, notes,
                entry_price,
                datetime.now().strftime("%Y-%m-%d %H:%M"),
            ))
            pos_id = cursor.lastrowid
            conn.commit()

        risk_amount = abs(entry_price - stop_loss) * shares
        potential_gain = abs(target - entry_price) * shares
        logger.info(
            f"Posición abierta: {direction} {ticker} x{shares} @ ${entry_price} | "
            f"Stop: ${stop_loss} | Target: ${target} | "
            f"Riesgo: ${risk_amount:.0f} | Potencial: ${potential_gain:.0f}"
        )
        return pos_id

    #  CERRAR POSICIÓN 

    def close_position(
        self,
        position_id: int,
        exit_price: float,
        exit_reason: str = "MANUAL",
    ) -> Dict:
        """Cierra una posición y registra el resultado."""
        with self._conn() as conn:
            cur = conn.execute(
                "SELECT * FROM positions WHERE id = ?", (position_id,)
            )
            row = cur.fetchone()
            if not row:
                return {}
            cols = [d[0] for d in cur.description]
            pos = dict(zip(cols, row))

            direction = pos["direction"]
            entry = pos["entry_price"]
            shares = pos["shares"]

            if direction == "LONG":
                pnl_pct = (exit_price - entry) / entry
            else:
                pnl_pct = (entry - exit_price) / entry

            pnl_amount = pnl_pct * entry * shares

            conn.execute("""
                UPDATE positions
                SET status = 'CLOSED', exit_price = ?, exit_date = ?,
                    exit_reason = ?, current_price = ?, last_updated = ?
                WHERE id = ?
            """, (
                exit_price,
                datetime.now().strftime("%Y-%m-%d %H:%M"),
                exit_reason, exit_price,
                datetime.now().strftime("%Y-%m-%d %H:%M"),
                position_id,
            ))
            conn.commit()

        result = {
            "ticker": pos["ticker"],
            "direction": direction,
            "entry_price": entry,
            "exit_price": exit_price,
            "shares": shares,
            "pnl_pct": round(pnl_pct * 100, 2),
            "pnl_amount": round(pnl_amount, 2),
            "exit_reason": exit_reason,
            "winner": pnl_pct > 0,
        }
        emoji = "[OK]" if pnl_pct > 0 else "[X]"
        logger.info(
            f"{emoji} Posición cerrada: {direction} {pos['ticker']} | "
            f"P&L: {pnl_pct*100:+.1f}% (${pnl_amount:+.0f}) | Razón: {exit_reason}"
        )
        return result

    #  ACTUALIZAR PRECIOS 

    def update_prices(self, prices: Dict[str, float]) -> List[Dict]:
        """
        Actualiza los precios actuales de las posiciones abiertas.
        Detecta si alguna ha alcanzado stop-loss o target.

        Returns:
            Lista de posiciones que necesitan acción (stop hit / target hit).
        """
        alerts = []
        with self._conn() as conn:
            cur2 = conn.execute("SELECT * FROM positions WHERE status = 'OPEN'")
            cols = [d[0] for d in cur2.description]
            open_positions = cur2.fetchall()

            for row in open_positions:
                pos = dict(zip(cols, row))
                ticker = pos["ticker"]
                if ticker not in prices:
                    continue

                current = prices[ticker]
                direction = pos["direction"]
                stop = pos["stop_loss"]
                target = pos["target"]
                entry = pos["entry_price"]

                # Calcular P&L
                if direction == "LONG":
                    pnl_pct = (current - entry) / entry * 100
                    stop_hit = current <= stop
                    target_hit = current >= target
                else:
                    pnl_pct = (entry - current) / entry * 100
                    stop_hit = current >= stop
                    target_hit = current <= target

                conn.execute("""
                    UPDATE positions SET current_price = ?, last_updated = ?
                    WHERE id = ?
                """, (current, datetime.now().strftime("%Y-%m-%d %H:%M"), pos["id"]))

                if stop_hit or target_hit:
                    alerts.append({
                        "position_id": pos["id"],
                        "ticker": ticker,
                        "direction": direction,
                        "entry_price": entry,
                        "current_price": current,
                        "stop_loss": stop,
                        "target": target,
                        "unrealized_pnl_pct": round(pnl_pct, 2),
                        "stop_hit": stop_hit,
                        "target_hit": target_hit,
                    })
                    action = "STOP" if stop_hit else "TARGET"
                    logger.info(f"[ALERTA] {ticker}: {action} alcanzado @ ${current} | P&L: {pnl_pct:+.1f}%")

            conn.commit()

        return alerts

    #  OBTENER POSICIONES 

    def get_open_positions(self) -> List[Dict]:
        """Retorna todas las posiciones abiertas con P&L calculado."""
        with self._conn() as conn:
            cur = conn.execute(
                "SELECT * FROM positions WHERE status = 'OPEN' ORDER BY entry_date DESC"
            )
            cols = [d[0] for d in cur.description]
            rows = cur.fetchall()

        positions = []
        for row in rows:
            pos = dict(zip(cols, row))
            entry = pos["entry_price"]
            current = pos.get("current_price") or entry
            direction = pos["direction"]
            shares = pos["shares"]

            if direction == "LONG":
                pnl_pct = (current - entry) / entry * 100
            else:
                pnl_pct = (entry - current) / entry * 100

            pnl_amount = pnl_pct / 100 * entry * shares
            invested = entry * shares

            pos["unrealized_pnl_pct"] = round(pnl_pct, 2)
            pos["unrealized_pnl_amount"] = round(pnl_amount, 2)
            pos["invested_amount"] = round(invested, 2)
            pos["current_value"] = round(current * shares, 2)
            pos["days_open"] = (
                datetime.now() - datetime.strptime(pos["entry_date"][:10], "%Y-%m-%d")
            ).days

            positions.append(pos)

        return positions

    def get_closed_positions(self, last_n: int = 50) -> List[Dict]:
        """Retorna las últimas N posiciones cerradas."""
        with self._conn() as conn:
            cur = conn.execute(
                "SELECT * FROM positions WHERE status = 'CLOSED' ORDER BY exit_date DESC LIMIT ?",
                (last_n,)
            )
            cols = [d[0] for d in cur.description]
            rows = cur.fetchall()

        positions = []
        for row in rows:
            pos = dict(zip(cols, row))
            entry = pos["entry_price"]
            exit_p = pos.get("exit_price") or entry
            direction = pos["direction"]
            shares = pos["shares"]

            if direction == "LONG":
                pnl_pct = (exit_p - entry) / entry * 100
            else:
                pnl_pct = (entry - exit_p) / entry * 100

            pos["realized_pnl_pct"] = round(pnl_pct, 2)
            pos["realized_pnl_amount"] = round(pnl_pct / 100 * entry * shares, 2)
            pos["winner"] = pnl_pct > 0
            positions.append(pos)

        return positions

    #  RESUMEN DEL PORTFOLIO 

    def get_portfolio_summary(self, initial_capital: float = 100_000) -> Dict:
        """
        Calcula el resumen completo del portfolio.

        Returns:
            Dict con métricas: P&L total, win rate, Sharpe, drawdown...
        """
        open_pos = self.get_open_positions()
        closed_pos = self.get_closed_positions()

        # P&L no realizado
        unrealized_pnl = sum(p["unrealized_pnl_amount"] for p in open_pos)
        total_invested = sum(p["invested_amount"] for p in open_pos)

        # P&L realizado
        realized_pnl = sum(p["realized_pnl_amount"] for p in closed_pos)

        # Win rate
        if closed_pos:
            winners = sum(1 for p in closed_pos if p["winner"])
            win_rate = winners / len(closed_pos)
            avg_win = np.mean([p["realized_pnl_pct"] for p in closed_pos if p["winner"]]) if winners else 0
            avg_loss = np.mean([abs(p["realized_pnl_pct"]) for p in closed_pos if not p["winner"]]) if (len(closed_pos) - winners) > 0 else 1
            profit_factor = (avg_win * winners) / (avg_loss * (len(closed_pos) - winners) + 1e-10)
        else:
            win_rate = 0
            avg_win = 0
            avg_loss = 0
            profit_factor = 0

        # Exposición actual
        exposure_pct = total_invested / initial_capital * 100 if initial_capital > 0 else 0

        summary = {
            "open_positions": len(open_pos),
            "closed_positions": len(closed_pos),
            "total_trades": len(open_pos) + len(closed_pos),
            "unrealized_pnl": round(unrealized_pnl, 2),
            "unrealized_pnl_pct": round(unrealized_pnl / initial_capital * 100, 2),
            "realized_pnl": round(realized_pnl, 2),
            "realized_pnl_pct": round(realized_pnl / initial_capital * 100, 2),
            "total_pnl": round(unrealized_pnl + realized_pnl, 2),
            "total_pnl_pct": round((unrealized_pnl + realized_pnl) / initial_capital * 100, 2),
            "total_invested": round(total_invested, 2),
            "exposure_pct": round(exposure_pct, 1),
            "win_rate": round(win_rate * 100, 1),
            "avg_win_pct": round(avg_win, 2),
            "avg_loss_pct": round(avg_loss, 2),
            "profit_factor": round(profit_factor, 2),
            "positions": open_pos,
            "closed_positions_detail": closed_pos[:10],
        }

        return summary

    def add_demo_positions(self):
        """Añade posiciones de ejemplo para demostración."""
        demo = [
            {
                "ticker": "SPY", "direction": "LONG",
                "entry_price": 520.0, "shares": 10,
                "stop_loss": 495.0, "target": 560.0,
                "signal_score": 67, "notes": "Señal sistema  régimen alcista",
            },
            {
                "ticker": "GLD", "direction": "LONG",
                "entry_price": 185.0, "shares": 15,
                "stop_loss": 178.0, "target": 198.0,
                "signal_score": 58, "notes": "Cobertura macro  incertidumbre elevada",
            },
            {
                "ticker": "QQQ", "direction": "LONG",
                "entry_price": 440.0, "shares": 5,
                "stop_loss": 418.0, "target": 475.0,
                "signal_score": 72, "notes": "Sector tech  momentum positivo",
            },
        ]
        for p in demo:
            self.open_position(**p)
        logger.info(f"Añadidas {len(demo)} posiciones de demostración")
