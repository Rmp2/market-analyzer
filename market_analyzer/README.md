#  Market Analyzer v3

Sistema profesional de análisis de mercados financieros con alertas Telegram,
calendario económico y tracking de posiciones reales.

---

## Instalación rápida

```bash
cd market_analyzer
python -m venv venv
source venv/bin/activate      # Mac/Linux
venv\Scripts\activate         # Windows
pip install -r requirements.txt
```

---

## Uso

```bash
# Demo completo (sin internet, datos sintéticos)
python demo_run.py

# Dashboard web interactivo completo
streamlit run dashboard_v3.py

# Pipeline real con datos de Yahoo Finance
python main.py

# Configurar y probar alertas Telegram
python setup_telegram.py
```

---

## Activar alertas Telegram (@DiegoMartinB)

### Paso 1 -- Crear el bot (2 minutos)
1. Abre Telegram y busca **@BotFather**
2. Escribe `/newbot`
3. Nombre: `Market Analyzer Diego`
4. Username: `market_diego_bot` (debe acabar en `bot`)
5. Copia el **TOKEN** que te da (ej: `7123456789:AAFxxxxxxxxxx`)

### Paso 2 -- Obtener tu Chat ID (1 minuto)
1. Busca **@userinfobot** en Telegram
2. Escríbele cualquier cosa
3. Copia el número **Id** que te responde (ej: `123456789`)

### Paso 3 -- Configurar
Abre `config/alerts.yaml` y rellena:
```yaml
telegram:
  enabled: true
  token: "7123456789:AAFxxxxxxxxxx"     # <- tu token
  chat_id: "123456789"                  # <- tu chat id
```

### Paso 4 -- Verificar
```bash
python setup_telegram.py
```
Recibirás un mensaje de prueba en **@DiegoMartinB** 

---

## Qué alertas recibirás

| Alerta | Cuándo |
|---|---|
|  Fuerte señal de compra | Activo supera score 72 con cambio de señal |
|  Cambio de régimen | RANGING -> BULL_TREND -> BEAR_STRESS |
|  VIX spike | VIX supera 25 o 32 |
|  Oportunidad del escáner | Activo con score > 72 detectado por primera vez |
|  Eventos macro mañana | Cada tarde si hay eventos HIGH impact |
|  Resumen diario | Cada mañana a las 8:30h (si ejecutas `--summary`) |

---

## Estructura del proyecto

```
market_analyzer/
+-- main.py                    <- Pipeline principal (v3 con alertas)
+-- demo_run.py                <- Demo con datos sintéticos
+-- dashboard_v3.py            <- Dashboard Streamlit completo
+-- setup_telegram.py          <- Configurar y probar Telegram
+-- requirements.txt
|
+-- config/
|   +-- alerts.yaml            <-  Configurar aquí Telegram
|   +-- assets.yaml            <- ETFs y activos monitorizados
|   +-- parameters.yaml        <- Parámetros de indicadores
|   +-- universe.yaml          <- 80+ acciones para el escáner
|
+-- src/
|   +-- ingestion/             <- Descarga de datos (precios + macro)
|   +-- features/              <- Indicadores técnicos (RSI, MACD, BB...)
|   +-- analysis/              <- Señales, régimen, escenarios, correlaciones
|   +-- scanner/               <- Escáner oportunidades + rotación sectorial
|   +-- backtesting/           <- Backtest simple + walk-forward
|   +-- portfolio/             <- Optimizador de cartera (Sharpe)
|   +-- ai/                    <- Análisis narrativo con Claude IA
|   +-- alerts/                <- Alertas Telegram
|   +-- calendar/              <- Calendario económico macro
|   +-- tracking/              <- Tracker de posiciones reales (SQLite)
|   +-- reporting/             <- Informe HTML profesional
|
+-- data/
|   +-- db/positions.db        <- Base de datos de tus posiciones reales
|   +-- cache/                 <- Caché de datos (se regenera automáticamente)
|
+-- reports/
    +-- market_report_latest.html  <- Último informe generado
```

---

## Tracker de posiciones reales

Registra tus inversiones reales y el sistema hace seguimiento automático:

```python
from src.tracking.position_tracker import PositionTracker

tracker = PositionTracker()

# Registrar una posición
tracker.open_position(
    ticker="AAPL",
    direction="LONG",
    entry_price=175.0,
    shares=10,
    stop_loss=165.0,
    target=195.0,
    notes="Señal del escáner -- RSI rebote"
)

# Ver resumen del portfolio
summary = tracker.get_portfolio_summary(initial_capital=100_000)
print(f"P&L: {summary['total_pnl_pct']:+.1f}%")
```

O usa el dashboard visual: `streamlit run dashboard_v3.py` -> página "Mis posiciones"

---

## Disclaimer

Uso exclusivamente informativo. No constituye asesoramiento de inversión.
Los resultados pasados no garantizan rendimientos futuros.
