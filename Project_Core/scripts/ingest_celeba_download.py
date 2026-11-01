"""Verify and extract the user's official aligned-JPEG download without overwrites."""

import argparse
import json
import shutil
import sys
import time
import zipfile
from datetime import UTC, datetime
from pathlib import Path

from face_unlearning.artifacts import Run, file_sha256, write_json
from face_unlearning.data_inventory import read_labels
from face_unlearning.paths import ROOT

PAGE = "https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html"
OFFICIAL_LISTING = "Runs/data_acquisition/20261018T154823018167Z_celeba_acquisition_e76c92"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "Data/raw/img_align_celeba.zip")
    parser.add_argument("--labels", type=Path, default=ROOT / "Data/raw/identity_CelebA.txt")
    args = parser.parse_args()
    config = {
        "archive": str(args.archive),
        "labels": str(args.labels),
        "source": "user_download_after_official_links",
        "pilot_members": 256,
        "no_raw_pixels_in_reports": True,
    }
    with Run("ingest_official_celeba", config, "data_acquisition") as run:
        write_json(run.path / "resolved_config.json", config)
        write_json(
            run.path / "script_hash.json",
            {str(Path(__file__).relative_to(ROOT)): file_sha256(__file__)},
        )
        labels = read_labels(args.labels)
        if len(labels) != 202599 or len(set(labels.values())) != 10177:
            raise ValueError("Unexpected CelebA identity annotation counts")
        with zipfile.ZipFile(args.archive) as zipped:
            infos = zipped.infolist()
            images = [info for info in infos if not info.is_dir()]
            names = [Path(info.filename).name for info in images]
            if len(images) != 202599 or len(set(names)) != len(images) or set(names) != set(labels):
                raise ValueError(
                    "ZIP images do not match unique identity annotation filenames exactly"
                )
            raw = ROOT / "Data/raw"
            raw.mkdir(exist_ok=True)
            root = raw.resolve()
            expected = root / "img_align_celeba"
            for info in infos:
                target = (root / info.filename).resolve()
                if not target.is_relative_to(expected) or (
                    not info.is_dir() and not info.filename.lower().endswith(".jpg")
                ):
                    raise ValueError(f"Unexpected/unsafe archive member: {info.filename}")
            total = sum(info.file_size for info in images)
            free = shutil.disk_usage(raw).free
            if free < total + 2 * 1024**3:
                raise ValueError("Insufficient free bytes for extraction and 2 GiB reserve")
            print("Hashing local source archive and labels...", flush=True)
            hashes = {
                "archive_sha256": file_sha256(args.archive),
                "labels_sha256": file_sha256(args.labels),
            }
            write_json(run.path / "input_hashes.json", hashes)
            start = time.perf_counter()
            reused = 0
            for index, info in enumerate(images, 1):
                target = (root / info.filename).resolve()
                target.parent.mkdir(parents=True, exist_ok=True)
                # ZipExtFile read verifies each member CRC. Exact bytes also verify reused files.
                value = zipped.read(info)
                if target.exists():
                    if target.read_bytes() != value:
                        raise ValueError(f"Existing extraction differs: {target}; never overwrite")
                    reused += 1
                else:
                    with target.open("xb") as stream:
                        stream.write(value)
                if index == 256:
                    elapsed = time.perf_counter() - start
                    pilot = {
                        "actual_images": index,
                        "wall_seconds": elapsed,
                        "linear_estimate_total_seconds": elapsed * len(images) / index,
                        "estimate_limitation": "filesystem cache and file-size variation can change full runtime",
                    }
                    write_json(run.path / "extraction_pilot.json", pilot)
                    print("Extraction pilot:", json.dumps(pilot), flush=True)
                if index % 10000 == 0:
                    print(f"Extracted and CRC-verified {index}/{len(images)}", flush=True)
            elapsed = time.perf_counter() - start
        current_files = {p.name for p in expected.rglob("*.jpg")}
        if current_files != set(labels):
            raise ValueError("Extracted image names differ from labels")
        source_access = ROOT / OFFICIAL_LISTING / "source_access.json"
        listing = ROOT / OFFICIAL_LISTING / "drive_Anno.html"
        if "identity_CelebA.txt" not in listing.read_text(encoding="utf-8"):
            raise ValueError("Saved official listing does not establish public annotation route")
        provenance = {
            "source_url": PAGE,
            "terms_url": PAGE,
            "acquired_utc": datetime.fromtimestamp(args.archive.stat().st_mtime, UTC).isoformat(),
            "acquisition_time_basis": "local download file mtime, not verified browser transfer time",
            "verified_utc": datetime.now(UTC).isoformat(),
            "dataset_version": "CelebA official original aligned/cropped JPEG release; publisher revision unspecified",
            "image_variant": "official_align_cropped_jpeg",
            "noncommercial_research_only": True,
            "archive_filename": args.archive.name,
            **hashes,
            "download_origin_basis": "User reported completion after being given the two exact official author-linked file URLs; browser history was not inspected",
            "identity_access": {
                "approved": False,
                "individual_author_grant_claimed": False,
                "basis": "official_author_linked_public_release",
                "public_listing_observed": True,
                "reference": str(source_access.relative_to(ROOT)),
                "listing_sha256": file_sha256(listing),
                "terms_note": "Official page retains research-request wording. Public annotation file is in the author-linked Anno listing; this records that route, not a separate personal grant.",
            },
            "image_count": len(images),
            "identity_count": len(set(labels.values())),
            "integrity": "Every image read with ZIP CRC validation; local SHA256 saved; no publisher SHA256 claimed",
            "ingestion_run": str(run.path.relative_to(ROOT)),
        }
        provenance_file = raw / "acquisition.json"
        if provenance_file.exists():
            previous = json.loads(provenance_file.read_text(encoding="utf-8"))
            if any(previous.get(k) != value for k, value in hashes.items()):
                raise ValueError("Existing acquisition provenance names different input hashes")
            print("Existing acquisition.json retained without overwrite")
        else:
            write_json(provenance_file, provenance)
        summary = {
            "images": len(images),
            "identities": len(set(labels.values())),
            "bytes_extracted": total,
            "wall_seconds": elapsed,
            "reused_files": reused,
            "image_root": str(expected),
            "provenance": str(provenance_file),
            **hashes,
            "source_access_sha256": file_sha256(source_access),
        }
        write_json(run.path / "summary.json", summary)
        run.metric(0, **summary)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
