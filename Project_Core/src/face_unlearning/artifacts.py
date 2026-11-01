"""Append-only run directories, provenance, metrics, stdout/stderr and failure traces."""

import hashlib
import json
import platform
import re
import subprocess
import sys
import time
import traceback
import uuid
from contextlib import redirect_stderr, redirect_stdout
from datetime import UTC, datetime
from pathlib import Path

from .paths import CORE, ROOT, RUNS


def utc_now():
    return datetime.now(UTC).isoformat()


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def environment_snapshot():
    data = {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "command_argv": sys.argv,
        "cwd": str(Path.cwd()),
    }
    import torch

    data.update(
        torch=torch.__version__,
        cuda_runtime=torch.version.cuda,
        cuda_available=torch.cuda.is_available(),
    )
    if torch.cuda.is_available():
        data["gpu"] = torch.cuda.get_device_name(0)
        data["gpu_total_bytes"] = torch.cuda.get_device_properties(0).total_memory
    return data


class Tee:
    def __init__(self, primary, log):
        self.primary, self.log = primary, log

    def write(self, value):
        self.primary.write(value)
        self.log.write(value)
        self.flush()
        return len(value)

    def flush(self):
        self.primary.flush()
        self.log.flush()


class Run:
    def __init__(self, label, config, kind, base=RUNS):
        self.label = re.sub(r"[^a-zA-Z0-9_-]+", "_", label)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        self.path = Path(base) / kind / f"{stamp}_{self.label}_{uuid.uuid4().hex[:6]}"
        self.path.mkdir(parents=True, exist_ok=False)
        for directory in ("plots", "tables", "checkpoints"):
            (self.path / directory).mkdir()
        self.meta = {
            "run_id": self.path.name,
            "kind": kind,
            "status": "created",
            "started_utc": utc_now(),
            "config": config,
        }
        write_json(self.path / "metadata.json", self.meta)

    def __enter__(self):
        self.start = time.perf_counter()
        self.console = (self.path / "console.log").open("a", encoding="utf-8")
        self.out = redirect_stdout(Tee(sys.stdout, self.console))
        self.err = redirect_stderr(Tee(sys.stderr, self.console))
        self.out.__enter__()
        self.err.__enter__()
        self.meta["status"] = "running"
        write_json(self.path / "metadata.json", self.meta)
        try:
            write_json(self.path / "environment.json", environment_snapshot())
            sources = {}
            for pattern in (
                "src/**/*.py",
                "configs/*",
                "pyproject.toml",
                "requirements*.txt",
                "requirements.in",
            ):
                for path in CORE.glob(pattern):
                    if path.is_file():
                        sources[str(path.relative_to(ROOT))] = file_sha256(path)
            write_json(self.path / "source_hashes.json", sources)
            frozen = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
            (self.path / "pip-freeze.txt").write_text(frozen, encoding="utf-8")
            print("RUN:", self.path)
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise
        return self

    def metric(self, step, **values):
        record = {"timestamp_utc": utc_now(), "step": step, **values}
        line = json.dumps(record, allow_nan=False)
        with (self.path / "metrics.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    def __exit__(self, exc_type, exc, tb):
        self.meta.update(
            status="failed" if exc_type else "completed",
            finished_utc=utc_now(),
            wall_seconds=time.perf_counter() - self.start,
        )
        if exc_type:
            failure = "".join(traceback.format_exception(exc_type, exc, tb))
            (self.path / "failure.txt").write_text(failure, encoding="utf-8")
            print(failure, file=sys.stderr)
        write_json(self.path / "metadata.json", self.meta)
        self.err.__exit__(exc_type, exc, tb)
        self.out.__exit__(exc_type, exc, tb)
        self.console.close()
        return False
