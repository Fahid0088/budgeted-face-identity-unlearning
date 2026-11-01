"""Record the installed environment and require a real CUDA operation when available."""

import shutil
import subprocess

import torch

from .artifacts import Run, write_json
from .paths import ROOT


def main():
    with Run("environment_check", {}, "setup") as run:
        info = {
            "disk_free_gib": shutil.disk_usage(ROOT).free / 2**30,
            "cuda_available": torch.cuda.is_available(),
        }
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            a = torch.randn(256, 256, device="cuda")
            value = (a @ a.T).mean()
            value.item()
            torch.cuda.synchronize()
            info.update(
                cuda_operation_passed=True,
                device=torch.cuda.get_device_name(0),
                compute_capability=list(torch.cuda.get_device_capability(0)),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            )
        else:
            info["cuda_operation_passed"] = False
        try:
            output = subprocess.check_output(["nvidia-smi"], text=True, stderr=subprocess.STDOUT)
            (run.path / "nvidia-smi.txt").write_text(output, encoding="utf-8")
        except (OSError, subprocess.CalledProcessError) as exc:
            info["nvidia_smi_error"] = str(exc)
        write_json(run.path / "diagnostics.json", info)
        print(info)
        if not info["cuda_operation_passed"]:
            raise RuntimeError("CUDA verification failed; do not start GPU research runs")


if __name__ == "__main__":
    main()
