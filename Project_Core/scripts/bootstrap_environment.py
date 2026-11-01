"""Create the local environment and capture every installation command/output."""

import os
import subprocess
import sys
import venv
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    log_dir = ROOT / "Logs" / "setup"
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    log_path = log_dir / f"environment_{stamp}.log"
    environment = ROOT / ".venv"
    interpreter = environment / "Scripts" / "python.exe"
    with log_path.open("w", encoding="utf-8") as log:

        def record(line):
            print(line, flush=True)
            log.write(line + "\n")
            log.flush()

        def run(args):
            record("COMMAND: " + subprocess.list2cmdline([str(a) for a in args]))
            process = subprocess.Popen(
                [str(a) for a in args],
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env={**os.environ, "PYTHONUTF8": "1"},
            )
            for line in process.stdout:
                record(line.rstrip())
            code = process.wait()
            record(f"EXIT_CODE: {code}")
            if code:
                raise SystemExit(code)

        record(f"ROOT: {ROOT}")
        record(f"BOOTSTRAP_PYTHON: {sys.version}")
        if not interpreter.exists():
            record("Creating project-local .venv")
            venv.EnvBuilder(with_pip=True).create(environment)
        run([interpreter, "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"])
        run(
            [
                interpreter,
                "-m",
                "pip",
                "install",
                "-r",
                ROOT / "Project_Core/requirements-torch.txt",
            ]
        )
        run([interpreter, "-m", "pip", "install", "-e", ROOT / "Project_Core"])
        run([interpreter, "-m", "pip", "check"])
        frozen = subprocess.check_output(
            [str(interpreter), "-m", "pip", "freeze", "--exclude-editable"],
            cwd=ROOT,
            text=True,
            encoding="utf-8",
        )
        lock = ROOT / "Project_Core/requirements-lock.txt"
        lock.write_text(
            "# Actual installed versions. Install with the cu128 extra index; see ENVIRONMENT.md.\n"
            + frozen,
            encoding="utf-8",
        )
        record(f"LOCK: {lock}")
        record("INSTALLATION_COMPLETE")
    print(f"SETUP_LOG: {log_path}", flush=True)


if __name__ == "__main__":
    main()
