"""
Sistema de logging estructurado para todo el proyecto.
Escribe a consola y a archivo de log con rotación.
"""
import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOG_DIR = Path(__file__).parent.parent / "logs"
LOG_DIR.mkdir(exist_ok=True)


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """
    Retorna un logger configurado con handlers de consola y archivo.

    Args:
        name: Nombre del módulo (usa __name__).
        level: Nivel de logging (default: INFO).

    Returns:
        Logger configurado.
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(level)
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Console handler
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    # File handler with rotation (5 MB max, 3 backups)
    fh = RotatingFileHandler(
        LOG_DIR / "market_analyzer.log",
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger
