"""Read-only P12 console dashboard and foreground wrapper for the qualified launcher."""

from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path
import shutil
import subprocess
import sys
import textwrap
import time


def read_json(path):
    try:
        return json.loads(path.read_bytes())
    except (OSError, ValueError):
        return {}


def tail_json(path, key):
    """Read recent complete rows without traversing a long optimizer log."""
    try:
        with path.open("rb") as stream:
            size = stream.seek(0, 2)
            offset = max(size - 64 * 1024, 0)
            stream.seek(offset)
            data = stream.read()
    except OSError:
        return None
    lines = data.split(b"\n")
    for line in reversed(lines[bool(offset):-1]):
        if not line.lstrip().startswith(b"{"):
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if key in row:
            return row
    return None


def attempts(root):
    return {path for path in (root / "attempts").glob("*") if path.is_dir()}


def clock(seconds):
    seconds = max(int(seconds), 0)
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}"


def selection_label(step):
    if step == 0:
        return "исходный P12"
    return f"шаг {step}" if step is not None else "—"


class Dashboard:
    def __init__(self, report):
        self.report = report
        self.report_stamp = None
        self.training = {}
        self.last = None
        self.last_dev = None
        self.start_step = None
        self.start_display = None
        self.rendered = 0
        self.tty = sys.stdout.isatty()
        self.ansi = False
        if self.tty and sys.platform == "win32":
            import msvcrt

            handle = ctypes.c_void_p(msvcrt.get_osfhandle(sys.stdout.fileno()))
            mode = ctypes.c_ulong()
            kernel = ctypes.windll.kernel32
            self.ansi = bool(kernel.GetConsoleMode(handle, ctypes.byref(mode))
                             and kernel.SetConsoleMode(handle, mode.value | 4))

    def clear(self):
        if self.rendered:
            if self.ansi:
                print("\r\x1b[2K" + "\x1b[1A\r\x1b[2K" * (self.rendered - 1), end="", flush=True)
            else:
                print("\r" + " " * self.rendered + "\r", end="", flush=True)
            self.rendered = 0

    def update_report(self):
        try:
            stamp = self.report.stat().st_mtime_ns
        except OSError:
            return
        if stamp != self.report_stamp:
            record = read_json(self.report)
            if record:
                self.training = record
                self.report_stamp = stamp

    def show(self, attempt, *, snapshot=False, finish=False):
        if attempt is None:
            self.status("Подготовка P12 · проверка квитанции и ожидание GPU", permanent=finish)
            return
        self.update_report()
        lease = read_json(attempt / "GPU_LEASE_RECEIPT.json")
        current = tail_json(attempt / "job.log", "step")
        sample = tail_json(attempt / "telemetry.jsonl", "board")
        step = current["step"] if current else None
        host_clock = time.time()
        if current and self.start_step is None:
            self.start_step = step
            self.start_display = host_clock

        development = self.training.get("development_steps", [])
        if development:
            event = development[-1]
            self.development(event["step"], event.get("development"), self.training.get("selected_optimizer_step"),
                             event.get("selection", {}))
        elif self.training.get("initial"):
            self.development("исходный", self.training["initial"], self.training.get("selected_optimizer_step"), {})

        if (attempt / "STOP").is_file() or lease.get("stop_at", float("inf")) <= host_clock < lease.get("hard_cutoff", 0):
            phase = "Сохранение"
        elif current:
            phase = "Обучение"
        elif lease.get("status") == "RUNNING":
            phase = "Подготовка носителя / B08"
        else:
            phase = "Подготовка"
        if finish or snapshot:
            phase = (lease["status"] if lease.get("status") == "FAILED_OR_INTERRUPTED"
                     else self.training.get("status") or lease.get("status") or "Нет итоговой квитанции")
            if phase == "RUNNING":
                phase = lease.get("status", "RUNNING")

        parts = [phase]
        begin, end = lease.get("start_at"), lease.get("hard_cutoff")
        if begin is not None and end is not None and end > begin:
            elapsed = lease.get("elapsed_s", host_clock - begin) if finish or snapshot else host_clock - begin
            fraction = min(max(elapsed / (end - begin), 0.), 1.)
            fill = int(fraction * 10)
            parts.append(f"[{'#' * fill}{'-' * (10-fill)}] {fraction:.0%} времени")
            if not (finish or snapshot):
                parts.append(f"ост. {clock(end - host_clock)}")
        if current:
            parts.extend((f"эп. {current['epoch']} / шаг {step}", f"loss {current['loss']:.4g}",
                          f"LR {current['learning_rate']:.3g}"))
            if current.get("tasks"):
                parts.append(current["tasks"][0]["family"])
            if not snapshot and step > self.start_step and host_clock > self.start_display:
                parts.append(f"{(step-self.start_step)/(host_clock-self.start_display):.1f} шаг/с")
        if sample:
            board = sample["board"]
            parts.append(f"GPU {board['gpu_utilization_percent']}%")
            used = (board["vram_total_mib"] - board["vram_free_mib"]) / 1024
            parts.append(f"VRAM карты {used:.1f}/{board['vram_total_mib']/1024:.1f} ГиБ")
            if sample.get("temperature_C") is not None:
                parts.append(f"{sample['temperature_C']:.0f}°C")
            if "worker_tree_rss_bytes" in sample:
                parts.append(f"RAM {sample['worker_tree_rss_bytes']/2**30:.1f} ГиБ")
        self.status(" · ".join(parts), permanent=finish or snapshot)
        if finish or snapshot:
            durable = self.training.get("durable_optimizer_steps")
            if durable is not None:
                print(f"Сохранён шаг {durable} · выбран {selection_label(self.training.get('selected_optimizer_step'))}")
            if lease and lease.get("exit_code", 0) != 0:
                print(f"Код выхода {lease['exit_code']} · журнал {attempt / 'job.log'}")

    def development(self, step, record, selected, decision):
        if not record or step == self.last_dev:
            return
        raw = record.get("metrics", {}).get("raw_residual", {})
        energy = record.get("metrics", {}).get("guarded_energy", {})
        gain = record.get("original_residual_gain_fraction", {})
        if record.get("task_count") != 32 or not (raw and energy and gain):
            return
        self.last_dev = step
        self.clear()
        verdict = "выбран" if decision.get("improved") else "исходные веса" if step == "исходный" else "сохранён прежний"
        labels = {"raw_residual_max":"максимум", "raw_residual_p95":"p95",
                  "mean_guarded_original_gain":"выигрыш", "resolved_useful_count":"число улучшений"}
        vetoes = ", ".join(labels.get(key,key) for key in decision.get("vetoes", []))
        print(f"B08 32/32 · шаг {step} · p50 {raw['p50']:.4g} / p95 {raw['p95']:.4g} / max {raw['max']:.4g}"
              f" · энергия {energy['mean']:.4g} · выигрыш {gain['mean']:.1%}", flush=True)
        print(f"Отбор: {verdict} · выбран {selection_label(selected)}"
              f"{' · причина: '+vetoes if vetoes else ''}", flush=True)

    def status(self, line, *, permanent=False):
        if self.tty and not permanent:
            width = max(shutil.get_terminal_size((120, 25)).columns - 1, 25)
            if self.ansi:
                self.clear()
                lines = textwrap.wrap(line, width=width)
                print("\n".join(lines), end="", flush=True)
                self.rendered = len(lines)
                self.last = line
                return
            if len(line) > width:
                # A narrow terminal scrolls each changed status, preserving every metric.
                self.clear()
            else:
                print("\r" + line.ljust(self.rendered), end="", flush=True)
                self.rendered = len(line)
                self.last = line
                return
        if line != self.last or permanent:
            self.clear()
            print(line, flush=True)
            self.last = line


def find_latest(paths):
    return max(paths, default=None, key=lambda path: path.stat().st_mtime_ns)


def show_until_exit(process, root, prior, interval):
    import psutil

    dashboard = Dashboard(root / "model" / "TRAINING.json")
    attempt = None
    stopping = False
    requested = False
    while True:
        try:
            code = process.poll()
            if code is not None:
                if attempt is None and code != 0:
                    dashboard.clear()
                    print(f"Действующий launcher завершился с кодом {code}.", flush=True)
                    return code
                dashboard.show(attempt, finish=True)
                return code
            if attempt is None:
                try:
                    owned = {child.pid for child in psutil.Process(process.pid).children(recursive=True)}
                except psutil.NoSuchProcess:
                    owned = set()
                candidate = next((path for path in attempts(root) - prior
                                  if read_json(path / "PROGRAM.json").get("parent_pid") in owned), None)
                attempt = candidate
            if stopping and attempt is not None and not requested:
                (attempt / "STOP").touch()
                requested = True
                print(f"Запрошено сохранение и штатная остановка. {attempt}", flush=True)
            dashboard.show(attempt)
            time.sleep(interval)
        except KeyboardInterrupt:
            dashboard.clear()
            if stopping:
                print("Штатная остановка уже запрошена. Идёт сохранение.", flush=True)
            else:
                stopping = True
                print("Запрошена остановка на ближайшей границе записи.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    start = modes.add_parser("start", help="run the prequalified launcher in this console")
    start.add_argument("--launcher", type=Path, required=True)
    start.add_argument("--powershell", default=shutil.which("pwsh"),
                       help="PowerShell 7 executable if pwsh is not on PATH")
    start.add_argument("--readiness", type=Path, required=True)
    start.add_argument("--run-directory", type=Path, required=True)
    start.add_argument("--start-date", help=argparse.SUPPRESS)
    start.add_argument("--authorize-session", action="store_true", required=True)
    start.add_argument("--resume", action="store_true")
    watch = modes.add_parser("watch", help="read an already running job without affecting it")
    watch.add_argument("run_directory", type=Path)
    snapshot = modes.add_parser("snapshot", help="render an existing attempt once")
    snapshot.add_argument("attempt", type=Path)
    snapshot.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "snapshot":
        Dashboard(args.report).show(args.attempt, snapshot=True)
        return 0
    root = args.run_directory.resolve()
    if args.mode == "watch":
        dashboard = Dashboard(root / "model" / "TRAINING.json")
        attempt = None
        try:
            while True:
                attempt = attempt or find_latest(attempts(root))
                dashboard.show(attempt)
                if attempt:
                    status = read_json(attempt / "GPU_LEASE_RECEIPT.json").get("status")
                    if status in {"FAILED_OR_INTERRUPTED", "EXITED_VERIFY_OUTPUT"}:
                        dashboard.show(attempt, finish=True)
                        return 0
                time.sleep(3)
        except KeyboardInterrupt:
            dashboard.clear()
            print("Монитор закрыт.")
            return 0
    ready = read_json(args.readiness)
    if not args.powershell:
        start.error("PowerShell 7 is needed to read the UTF-8 launcher. Pass --powershell with its path.")
    command = [args.powershell, "-NoProfile", "-File", str(args.launcher.resolve(strict=True)),
               "-Readiness", str(args.readiness.resolve(strict=True)), "-Python", sys.executable,
               "-GpuLeaseProvider", ready["lease_provider"]["path"], "-RunDirectory", str(root),
               "-AuthorizeSession"]
    if args.resume:
        command.append("-Resume")
    # Check the observer dependency before starting the qualified child.
    import psutil

    psutil.Process()
    before = attempts(root)
    print("AMHF P12 · шаги оптимизатора и проверка B08 | Ctrl+C — сохранить и остановить", flush=True)
    process = subprocess.Popen(command, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
    return show_until_exit(process, root, before, interval=3)


if __name__ == "__main__":
    raise SystemExit(main())
