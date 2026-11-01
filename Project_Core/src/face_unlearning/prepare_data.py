r"""Inspect, inventory, prepare and validate the local CelebA retrieval protocol.

Examples (PowerShell, project root):
  .\.venv\Scripts\python.exe -m face_unlearning.prepare_data inspect
  .\.venv\Scripts\python.exe -m face_unlearning.prepare_data prepare --force-rehash
  .\.venv\Scripts\python.exe -m face_unlearning.prepare_data validate --bundle Data/manifests/celeba100_HASH --verify-inputs
"""

import argparse
import json
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

import yaml

from .artifacts import Run, file_sha256, write_json
from .data_inventory import duplicate_audit, inventory, validate_provenance
from .data_protocol import (
    build_manifests,
    csv_bytes,
    digest,
    json_bytes,
    publish_bundle,
    validate_bundle,
    validate_config,
)
from .data_visuals import data_figures
from .paths import CORE, ROOT


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("action", choices=["inspect", "inventory", "prepare", "validate"])
    parser.add_argument("--image-root", type=Path, default=ROOT / "Data/raw/img_align_celeba")
    parser.add_argument("--labels", type=Path, default=ROOT / "Data/raw/identity_CelebA.txt")
    parser.add_argument("--provenance", type=Path, default=ROOT / "Data/raw/acquisition.json")
    parser.add_argument("--config", type=Path, default=CORE / "configs/data_protocol.json")
    parser.add_argument("--cache", type=Path, default=ROOT / "Data/cache/inventory.sqlite")
    parser.add_argument("--manifests", type=Path, default=ROOT / "Data/manifests")
    parser.add_argument(
        "--bundle", type=Path, help="Exact immutable bundle directory for validation"
    )
    parser.add_argument(
        "--verify-inputs",
        action="store_true",
        help="Rehash all selected raw files, labels and provenance",
    )
    parser.add_argument(
        "--force-rehash", action="store_true", help="Bypass inventory fingerprint cache"
    )
    parser.add_argument(
        "--recursive-images",
        action="store_true",
        help="Scan nested image directories; default is the official flat JPEG folder. Nested duplicate basenames are rejected.",
    )
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    validate_config(config)
    command = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    with Run(
        "phase01_" + args.action, {"protocol": config, "arguments": command}, "data_preparation"
    ) as run:
        (run.path / "resolved_config.yaml").write_text(
            yaml.safe_dump({"protocol": config, "arguments": command}, sort_keys=False),
            encoding="utf-8",
        )
        audit = {
            "classification": "data_protocol_preparation_not_research_results",
            "run": str(run.path.relative_to(ROOT)),
            "disk_free_bytes": shutil.disk_usage(ROOT).free,
            "gpu_used": False,
            "gpu_peak_allocated_bytes": 0,
            "checkpoints": "not applicable: no model execution",
            "required_inputs": {
                "images": str(args.image_root),
                "labels": str(args.labels),
                "provenance": str(args.provenance),
            },
            "missing_inputs": [
                str(p) for p in (args.image_root, args.labels, args.provenance) if not p.exists()
            ],
            "phase1_gate": "pending",
            "real_manifests_generated": False,
        }
        write_json(run.path / "data_audit.json", audit)
        print("Input inspection:", json.dumps(audit, indent=2))
        if args.action == "inspect":
            data_figures(run.path)
            run.metric(0, missing_inputs=len(audit["missing_inputs"]), manifests_generated=False)
            print(
                "Inspect records availability only; planned figures are not measured data counts."
            )
            return 2 if audit["missing_inputs"] else 0
        if args.action == "validate":
            if args.bundle is None:
                raise ValueError("--bundle is required for validation")
            result = validate_bundle(
                args.bundle,
                args.image_root if args.verify_inputs else None,
                args.labels if args.verify_inputs else None,
                args.provenance if args.verify_inputs else None,
            )
            write_json(run.path / "validation.json", result)
            run.metric(0, **result)
            print("Validation:", json.dumps(result, indent=2))
            return 0
        if audit["missing_inputs"]:
            raise FileNotFoundError(
                "Required licensed inputs absent: " + "; ".join(audit["missing_inputs"])
            )
        provenance = validate_provenance(json.loads(args.provenance.read_text(encoding="utf-8")))
        write_json(run.path / "label_provenance.json", provenance)
        start = time.perf_counter()
        rows, details = inventory(
            args.image_root,
            args.labels,
            args.cache,
            args.force_rehash,
            recursive=args.recursive_images,
        )
        (run.path / "tables/inventory.csv").write_bytes(
            csv_bytes(
                rows,
                [
                    "image_id",
                    "identity",
                    "relative_path",
                    "bytes",
                    "sha256",
                    "pixel_sha256",
                    "dhash",
                    "ahash",
                    "width",
                    "height",
                ],
            )
        )
        eligible, edges, exclusions = duplicate_audit(rows, config["near_duplicate_rule"])
        (run.path / "tables/duplicate_edges.csv").write_bytes(
            csv_bytes(
                edges, ["image_id_a", "image_id_b", "reason", "dhash_distance", "ahash_distance"]
            )
        )
        (run.path / "tables/duplicate_exclusions.csv").write_bytes(
            csv_bytes(exclusions, ["image_id", "identity", "cluster_id", "reason"])
        )
        (run.path / "tables/decode_exclusions.csv").write_bytes(
            csv_bytes(details["decode_exclusions"], ["image_id", "reason", "detail"])
        )
        counts = Counter(r["identity"] for r in eligible)
        source = {
            "labels_sha256": file_sha256(args.labels),
            "provenance_sha256": file_sha256(args.provenance),
            "inventory_sha256": digest(json_bytes(rows)),
            "config_sha256": file_sha256(args.config),
            "dataset_version": provenance["dataset_version"],
            "decoded_images": len(rows),
            "duplicate_rule": config["near_duplicate_rule"],
            "eligible_images": len(eligible),
        }
        write_json(run.path / "input_hashes.json", source)
        audit.update(
            details,
            eligible_images=len(eligible),
            duplicate_edges=len(edges),
            duplicate_exclusions=len(exclusions),
            identities_with_24_eligible=sum(n >= 24 for n in counts.values()),
            inventory_and_duplicate_seconds=time.perf_counter() - start,
            residual_leakage_limitation="Perceptual hashes audit visual near copies, not all photo sessions. No session labels exist in this input; semantic session independence is not certified.",
        )
        write_json(run.path / "data_audit.json", audit)
        if args.action == "inventory":
            run.metric(
                0,
                eligible_images=len(eligible),
                eligible_identities=audit["identities_with_24_eligible"],
            )
            return 0
        bundle_hash, files = build_manifests(eligible, config, source)
        bundle, reused = publish_bundle(args.manifests, bundle_hash, files)
        # All 2400 selected inputs are re-decoded and rehashed, independent of the cache.
        validation = validate_bundle(bundle, args.image_root, args.labels, args.provenance)
        second_hash, second_files = build_manifests(eligible, config, source)
        if second_hash != bundle_hash or second_files != files:
            raise RuntimeError("Repeated manifest generation was not byte-identical")
        second_path, second_reused = publish_bundle(args.manifests, second_hash, second_files)
        if not second_reused or second_path != bundle:
            raise RuntimeError("Repeated publication did not reuse immutable bundle")
        audit.update(
            phase1_gate="data_split_gate_passed_metric_evidence_required_separately",
            real_manifests_generated=True,
            bundle=str(bundle.relative_to(ROOT)) if bundle.is_relative_to(ROOT) else str(bundle),
            bundle_sha256=bundle_hash,
            reused_bundle=reused,
            repeated_preparation_byte_identical=True,
            validation=validation,
        )
        write_json(run.path / "data_audit.json", audit)
        write_json(run.path / "validation.json", validation)
        data_figures(run.path, bundle)
        run.metric(0, **validation, repeated_preparation_byte_identical=True)
        (run.path / "tables/preparation_metrics.csv").write_bytes(
            csv_bytes(
                [
                    {
                        "metric": "inventory_and_duplicate_seconds",
                        "value": audit["inventory_and_duplicate_seconds"],
                    },
                    {"metric": "eligible_images", "value": len(eligible)},
                    {"metric": "identities", "value": 100},
                ],
                ["metric", "value"],
            )
        )
        print("Prepared immutable bundle:", bundle)
        return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
