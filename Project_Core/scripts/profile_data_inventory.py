"""Measure a fixed 256-image CPU fingerprint pilot before full inventory; no model scores."""

import json
import time
from collections import Counter

from face_unlearning.artifacts import Run, file_sha256, write_json
from face_unlearning.data_inventory import fingerprint
from face_unlearning.data_protocol import csv_bytes
from face_unlearning.paths import ROOT


def main():
    image_root = ROOT / "Data/raw/img_align_celeba"
    paths = sorted(image_root.glob("*.jpg"))
    if len(paths) != 202599:
        raise ValueError("Run the complete verified extraction before profiling inventory")
    sample = [paths[i * len(paths) // 256] for i in range(256)]
    config = {
        "operation": "CPU content/pixel/perceptual hashing",
        "images": 256,
        "sampling": "equally spaced sorted image filenames",
        "gpu_used": False,
    }
    with Run("data_inventory_pilot", config, "data_preparation") as run:
        write_json(run.path / "resolved_config.json", config)
        write_json(run.path / "script_hash.json", {str(__file__): file_sha256(__file__)})
        start = time.perf_counter()
        rows = [{"image_id": p.name, **fingerprint(p)} for p in sample]
        elapsed = time.perf_counter() - start
        dimensions = Counter(f"{r['width']}x{r['height']}" for r in rows)
        result = {
            "images": len(rows),
            "wall_seconds": elapsed,
            "fingerprints_per_second": len(rows) / elapsed,
            "linear_full_inventory_estimate_seconds": elapsed * len(paths) / len(rows),
            "estimate_excludes": "full directory traversal, cache/CSV IO and duplicate component search",
            "dimensions": dict(dimensions),
            "gpu_used": False,
            "gpu_allocated_bytes": 0,
        }
        (run.path / "tables/pilot_fingerprints.csv").write_bytes(
            csv_bytes(
                rows, ["image_id", "sha256", "pixel_sha256", "dhash", "ahash", "width", "height"]
            )
        )
        write_json(run.path / "summary.json", result)
        run.metric(0, **result)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
