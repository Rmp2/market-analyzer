"""
scheduler.py - Programador de ejecucion automatica diaria.

Modos:
  1. Scheduler interno (loop Python) - se queda corriendo en segundo plano
  2. Generador de tarea de Windows (Task Scheduler) - lo mas fiable en Windows
  3. Ejecucion puntual con hora programada

Uso:
  python scheduler.py                    # Modo loop continuo
  python scheduler.py --setup-windows    # Crear tarea en Windows Task Scheduler
  python scheduler.py --run-now          # Ejecutar analisis ahora mismo
  python scheduler.py --hora 08:30       # Loop que ejecuta a las 08:30 cada dia
"""
import sys
import os
import subprocess
import argparse
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

# Fix encoding Windows
os.environ["PYTHONIOENCODING"] = "utf-8"
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def is_weekday() -> bool:
    """Verifica que es dia laborable (lunes-viernes)."""
    return datetime.now().weekday() < 5


def run_daily_analysis():
    """Ejecuta el analisis completo del dia."""
    from src.logger import get_logger
    logger = get_logger(__name__)

    # Verificar dia laborable
    if not is_weekday():
        print(f"  Sabado/Domingo - analisis omitido (mercados cerrados)")
        return False

    print(f"\n[{datetime.now().strftime('%d/%m/%Y %H:%M')}] Iniciando analisis diario automatico...")

    try:
        import logging
        logging.disable(logging.WARNING)

        from src.ingestion.data_manager import load_real_data, get_data_status
        from src.ingestion.macro_data import build_macro_score, get_macro_context
        from src.features.technical import compute_all_indicators, detect_divergences
        from src.analysis.regime_detector import get_current_regime
        from src.analysis.signal_engine import generate_signals_batch
        from src.analysis.scenario_builder import build_scenarios
        from src.scanner.opportunity_scanner import run_scanner_with_synthetic_data
        from src.calendar.economic_calendar import get_upcoming_events, get_risk_assessment
        from src.alerts.telegram_alerts import check_and_send_alerts

        # Cargar datos reales
        print("  Descargando datos del mercado...")
        price_data, macro_data, is_real = load_real_data(use_cache=False)
        status = get_data_status(price_data, is_real)
        print(f"  Modo: {status['mode']} | {status['n_assets']} activos | {status['freshness']}")

        # Pipeline completo
        ms = build_macro_score(macro_data)
        ctx = get_macro_context(macro_data)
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
        vix_now = float(vix_s.iloc[-1]) if vix_s is not None else None
        avg_tech = sum(s["tech_score"] for s in signals) / len(signals) if signals else 50.0
        scen = build_scenarios(macro, avg_tech, vix_now, regime, ctx.get("yield_curve_spread"))

        opps = run_scanner_with_synthetic_data(regime, macro, top_n=10)
        events = get_upcoming_events(7, "HIGH")
        risk = get_risk_assessment(events)

        # Enviar alertas con resumen diario
        result = check_and_send_alerts(
            signals=signals,
            regime_info=regime_info,
            macro_score=macro,
            scenarios=scenarios,
            opportunities=opps,
            vix_current=vix_now,
            macro_events_tomorrow=events[:3],
            send_daily_summary=True,
        )

        total_alerts = sum(result.values())
        print(f"  Analisis completado: {total_alerts} alertas enviadas a Telegram")
        print(f"  Macro: {macro:.0f}/100 | Regimen: {regime} | Senales LONG: {sum(1 for s in signals if 'LONG' in s.get('signal',''))}")

        if risk["risk_level"] in ("HIGH", "VERY_HIGH"):
            print(f"  AVISO EVENTOS: {risk['recommendation']}")

        return True

    except Exception as e:
        print(f"  ERROR en analisis diario: {e}")
        import traceback
        traceback.print_exc()
        # Log to file for silent failures
        try:
            from pathlib import Path
            log_dir = Path(__file__).parent / "logs"
            log_dir.mkdir(exist_ok=True)
            with open(log_dir / "scheduler_errors.log", "a", encoding="utf-8") as f:
                f.write(f"{datetime.now().isoformat()} ERROR: {e}\n")
                traceback.print_exc(file=f)
        except Exception:
            pass
        return False


def setup_windows_task(hora: str = "08:30"):
    """
    Crea una tarea en Windows Task Scheduler para ejecucion diaria.
    Requiere permisos de administrador.
    """
    script_path = Path(__file__).parent / "scheduler.py"
    python_path = sys.executable
    task_name = "MarketAnalyzerDaily"

    # Comando para crear la tarea
    cmd = [
        "schtasks", "/create",
        "/tn", task_name,
        "/tr", f'"{python_path}" "{script_path}" --run-now',
        "/sc", "DAILY",
        "/st", hora,
        "/f",  # Forzar sobreescribir si existe
    ]

    print(f"\nCreando tarea programada en Windows...")
    print(f"  Nombre: {task_name}")
    print(f"  Hora: {hora} cada dia")
    print(f"  Script: {script_path}")

    try:
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0:
            print(f"\nTarea creada correctamente.")
            print(f"El analisis se ejecutara automaticamente a las {hora} cada dia.")
            print(f"Recibiras el resumen en Telegram (@DiegoMartinB).")
            print(f"\nPara eliminar la tarea: schtasks /delete /tn {task_name} /f")
        else:
            print(f"\nError creando tarea: {result.stderr}")
            print("\nAlternativa manual:")
            print("1. Abre el Programador de tareas de Windows")
            print("2. Accion -> Crear tarea basica")
            print(f"3. Nombre: {task_name}")
            print("4. Desencadenador: Diariamente")
            print(f"5. Hora: {hora}")
            print(f"6. Accion: Iniciar programa")
            print(f"7. Programa: {python_path}")
            print(f"8. Argumentos: \"{script_path}\" --run-now")
    except Exception as e:
        print(f"Error: {e}")
        print("\nEjecuta este comando como Administrador en PowerShell:")
        cmd_str = " ".join(f'"{c}"' if " " in c else c for c in cmd)
        print(f"  {cmd_str}")


def run_loop(hora: str = "08:30"):
    """
    Loop continuo que ejecuta el analisis a la hora especificada cada dia.
    Mantener la terminal abierta o ejecutar en segundo plano.
    """
    print(f"\nScheduler iniciado - ejecutara analisis cada dia a las {hora}")
    print("Mantener esta terminal abierta (o usar Task Scheduler para ejecucion automatica)")
    print("Ctrl+C para detener\n")

    hora_h, hora_m = int(hora.split(":")[0]), int(hora.split(":")[1])
    last_run = None

    import time
    while True:
        now = datetime.now()
        target = now.replace(hour=hora_h, minute=hora_m, second=0, microsecond=0)

        # Si ya paso la hora hoy, programar para manana
        if now >= target:
            target += timedelta(days=1)

        # Verificar si ya ejecutamos hoy
        today = now.date()
        if last_run == today:
            wait_seconds = (target - now).total_seconds()
            print(f"  Siguiente ejecucion: manana {hora} ({wait_seconds/3600:.1f}h)")
            time.sleep(min(wait_seconds, 3600))  # Despertar cada hora max
            continue

        wait_seconds = (target - now).total_seconds()
        if wait_seconds > 60:
            print(f"  Esperando... proxima ejecucion a las {hora} ({wait_seconds/3600:.1f}h)")
            time.sleep(min(wait_seconds - 60, 3600))
            continue

        # Es hora de ejecutar
        print(f"\n[{now.strftime('%H:%M')}] Ejecutando analisis programado...")
        success = run_daily_analysis()
        last_run = today
        if success:
            print("  Analisis completado. Proximo analisis manana.")
        time.sleep(120)  # Esperar 2 min antes de volver al loop


def main():
    parser = argparse.ArgumentParser(description="Market Analyzer - Programador diario")
    parser.add_argument("--setup-windows", action="store_true",
                        help="Crear tarea en Windows Task Scheduler")
    parser.add_argument("--run-now", action="store_true",
                        help="Ejecutar analisis ahora mismo")
    parser.add_argument("--hora", default="08:30",
                        help="Hora de ejecucion diaria HH:MM (default: 08:30)")
    args = parser.parse_args()

    if args.run_now:
        run_daily_analysis()
    elif args.setup_windows:
        setup_windows_task(args.hora)
    else:
        run_loop(args.hora)


if __name__ == "__main__":
    main()
