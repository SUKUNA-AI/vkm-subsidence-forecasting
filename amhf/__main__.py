"""Локальный расчёт AMHF. Данные проверки принимаются отдельной командой."""

import argparse
import csv
from pathlib import Path
import sys

from . import __version__


def _parser():
    parser = argparse.ArgumentParser(
        prog="python -m amhf", description="Прогноз приращений оседания вдоль профильной линии."
    )
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True, title="Действия")

    def command(name, description):
        sub = commands.add_parser(name, help=description, description=description)
        sub.add_argument("--out", type=Path, required=True, help="новая или пустая папка для результата")
        return sub

    demo = command("demo", "Учебный расчёт на синтетических данных")
    demo.add_argument("--config", type=Path, help="параметры примера в JSON")
    demo.add_argument("--development", type=Path, help="учебные окна демонстрации")
    demo.add_argument("--test-history", type=Path, help="ранние съёмки примера")
    demo.add_argument("--test-truth", type=Path, help="отдельная проверка примера после прогноза")
    survey = command("survey", "Прогноз по трём съёмкам без механики и сети")
    survey.add_argument("--input", type=Path, required=True, help="три съёмки одной линии (CSV)")
    fit = command("fit", "Обучение AMHF на описанных в JSON окнах")
    fit.add_argument("--development", type=Path, required=True, help="перечень учебных окон (JSON)")
    full = command("forecast", "Прогноз с механикой участка и совместимыми весами AMHF")
    full.add_argument("--survey", type=Path, required=True, help="три съёмки одной линии (CSV)")
    for sub in (survey, full):
        sub.add_argument("--horizon", type=float, nargs="+", required=True, metavar="YEARS",
                         help="сроки от последней съёмки в годах, например 3 6")
    for sub in (fit, full):
        sub.add_argument("--site", type=Path, required=True, help="модель участка и история работ (JSON)")
        sub.add_argument("--checkpoint", type=Path, required=sub is full, help="файл весов из fit")
        sub.add_argument("--checkpoint-sha256", required=sub is full, help="ожидаемая SHA-256 весов")
    score = command("score", "Сопоставление готового прогноза с контрольными приращениями")
    score.add_argument("--forecast", type=Path, required=True, help="сохранённый forecast.csv")
    score.add_argument("--observed", type=Path, required=True, help="контрольные приращения в мм (CSV)")
    plot = command("plot", "Графики профиля и планы при наличии координат")
    plot.add_argument("--input", type=Path, required=True, help="forecast.csv или errors.csv")
    return parser


def _execute(a):
    if a.command == "survey":
        from .survey import forecast
        forecast(a.input, a.out, a.horizon)
    elif a.command == "score":
        from .survey import score
        score(a.forecast, a.observed, a.out)
    elif a.command == "plot":
        from .plots import plot
        plot(a.input, a.out)
    else:
        import torch
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        torch.sparse.check_sparse_tensor_invariants.enable()
        if a.command == "demo":
            from .pipeline import run
            summary = run(a.out, config=a.config, development=a.development,
                          test_history=a.test_history, test_truth=a.test_truth)
            print(f"Учебный пример. Реперов {summary['station_count']}, "
                  f"контрольных профилей {len(summary['test_ids'])}.")
        else:
            from .full import fit_full, run_full
            common = dict(site=a.site, checkpoint=a.checkpoint, checkpoint_sha256=a.checkpoint_sha256)
            if a.command == "fit":
                report = fit_full(a.out, development=a.development, **common)
                print("SHA-256", report["checkpoint_sha256"])
            else:
                run_full(a.out, survey=a.survey, horizons=a.horizon, **common)
    print("Результат", a.out)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    # Keep the original synthetic entry point for published vkr-2026.1 commands.
    if args and args[0].split("=")[0] in {"--out", "--config", "--development", "--test-history", "--test-truth"}:
        args.insert(0, "demo")
    parser = _parser()
    a = parser.parse_args(args)
    if a.command == "fit" and bool(a.checkpoint) != bool(a.checkpoint_sha256):
        parser.error("Для начальных весов укажите вместе --checkpoint и --checkpoint-sha256.")
    try:
        _execute(a)
    except ImportError as exc:
        parser.exit(2, f"amhf: {exc}. См. INSTALL_RU.md, раздел установки зависимостей.\n")
    except (ValueError, OSError, ArithmeticError, RuntimeError, csv.Error) as exc:
        parser.exit(2, f"amhf: {exc}\n")


if __name__ == "__main__":
    main()
