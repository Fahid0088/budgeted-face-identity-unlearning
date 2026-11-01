"""Audit official CelebA sharing links; optionally acquire the official image archive.

Never signs in, bypasses access controls, substitutes a mirror, or grants label approval.
"""

import argparse
import json
import re
import shutil
import sys
import time
import zipfile
from pathlib import Path
from urllib.parse import urlencode

import gdown
import requests
from bs4 import BeautifulSoup

from face_unlearning.artifacts import Run, file_sha256, utc_now, write_json
from face_unlearning.paths import ROOT

PAGE = "https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html"
FOLDER = "https://drive.google.com/drive/folders/0B7EVK8r0v71pWEZsZE9oNnFzTm8?resourcekey=0-5BR16BdXnb8hVj6CNHKzLg&usp=sharing"


def resource_key(html, file_id):
    match = re.search(re.escape(file_id) + r'"\],null,"([^"]+)"', html)
    return match[1] if match else None


def entries(html):
    soup = BeautifulSoup(html, "html.parser")
    result = {}
    for node in soup.select("[data-id]"):
        title = node.get("data-tooltip")
        if title:
            label = node.find("strong")
            name = label.get_text(strip=True) if label else title.removesuffix(" Shared folder")
            result[node["data-id"]] = {
                "id": node["data-id"],
                "name": name,
                "resourcekey": resource_key(html, node["data-id"]),
            }
    return list(result.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--download-images",
        action="store_true",
        help="Download only the official aligned JPEG ZIP if openly accessible",
    )
    parser.add_argument(
        "--download-labels",
        action="store_true",
        help="Acquire identity text only if listed publicly in the official annotation folder",
    )
    args = parser.parse_args()
    config = {
        **vars(args),
        "official_page": PAGE,
        "official_root": FOLDER,
        "identity_access": "not granted by this script",
        "minimum_free_gib_before_download": 9,
    }
    with Run("celeba_acquisition", config, "data_acquisition") as run:
        write_json(run.path / "resolved_config.json", config)
        write_json(
            run.path / "script_hash.json",
            {str(Path(__file__).relative_to(ROOT)): file_sha256(__file__)},
        )
        session = requests.Session()
        registry = []

        def fetch(url, name):
            response = session.get(url, timeout=(15, 45))
            response.raise_for_status()
            target = run.path / (name + ".html")
            target.write_bytes(response.content)
            registry.append(
                {
                    "requested_url": url,
                    "final_url": response.url,
                    "http_status": response.status_code,
                    "sha256": file_sha256(target),
                    "snapshot": str(target.relative_to(ROOT)),
                    "accessed_utc": utc_now(),
                }
            )
            write_json(run.path / "source_access.json", registry)
            return response

        page = fetch(PAGE, "celeba_official")
        if FOLDER.split("?")[0] not in page.text:
            raise ValueError(
                "Official page no longer links this folder; inspect before acquisition"
            )
        root = fetch(FOLDER, "drive_root")
        root_entries = entries(root.text)
        print("Official root entries:", root_entries)
        all_entries = {}
        for item in root_entries:
            if item["name"] not in {"Img", "Anno"}:
                continue
            url = "https://drive.google.com/drive/folders/" + item["id"]
            if item["resourcekey"]:
                url += "?" + urlencode({"resourcekey": item["resourcekey"]})
            response = fetch(url, "drive_" + item["name"])
            listed = entries(response.text)
            all_entries[item["name"]] = listed
            print(item["name"], "entries:", listed, "final URL:", response.url)
        write_json(run.path / "official_entries.json", all_entries)
        free = shutil.disk_usage(ROOT).free
        print("Free bytes:", free, "Estimated reserve before ZIP download/extraction: 9 GiB")
        label_entries = [v for v in all_entries.get("Anno", []) if "identity_CelebA" in v["name"]]
        write_json(
            run.path / "label_access.json",
            {
                "official_public_listing": label_entries,
                "approved_identity_access_evidence": None,
                "terms": "Official page states identity labels are released upon research request. Obtain author access; this script does not contact authors.",
            },
        )
        images = [v for v in all_entries.get("Img", []) if v["name"] == "img_align_celeba.zip"]
        result = {
            "images_downloaded": False,
            "identity_annotations_downloaded": False,
            "disk_free_before_bytes": free,
            "official_image_entries": images,
        }
        errors = []
        try:
            if args.download_labels and label_entries:
                label = label_entries[0]
                raw = ROOT / "Data" / "raw"
                raw.mkdir(parents=True, exist_ok=True)
                target = raw / "identity_CelebA.txt"
                query = {"id": label["id"], "export": "download"}
                if label["resourcekey"]:
                    query["resourcekey"] = label["resourcekey"]
                label_url = "https://drive.google.com/uc?" + urlencode(query)
                if not target.exists():
                    temporary = raw / "identity_CelebA.txt.partial"
                    downloaded = gdown.download(label_url, str(temporary), quiet=True)
                    if downloaded is None:
                        raise RuntimeError("Official identity annotation download failed")
                    from face_unlearning.data_inventory import read_labels

                    labels = read_labels(temporary)
                    if len(labels) != 202599:
                        raise ValueError("Official identity file has unexpected row count")
                    temporary.rename(target)
                result.update(
                    identity_annotations_downloaded=True,
                    labels_sha256=file_sha256(target),
                    identity_source_url=label_url,
                    identity_access_basis="public file linked in official author-hosted Anno folder; no individual author grant claimed",
                )
        except (
            gdown.exceptions.FileURLRetrievalError,
            requests.RequestException,
            OSError,
            ValueError,
            RuntimeError,
            zipfile.BadZipFile,
        ) as error:
            errors.append({"artifact": "identity_CelebA.txt", "error": str(error)})
            print("Identity acquisition failed:", error, file=sys.stderr)
        try:
            if args.download_images:
                if not images:
                    result["reason"] = (
                        "Official aligned ZIP not accessible in listing; use signed-in official folder. No mirror substituted."
                    )
                else:
                    if free < 9 * 1024**3:
                        raise ValueError("Less than estimated 9 GiB free; do not start acquisition")
                    item = images[0]
                    query = {"id": item["id"], "export": "download"}
                    if item["resourcekey"]:
                        query["resourcekey"] = item["resourcekey"]
                    url = "https://drive.google.com/uc?" + urlencode(query)
                    raw = ROOT / "Data" / "raw"
                    raw.mkdir(parents=True, exist_ok=True)
                    archive = raw / "img_align_celeba.zip"
                    partial = raw / "img_align_celeba.zip.partial"
                    started = time.perf_counter()
                    if not archive.exists():
                        print("Downloading official aligned archive:", url, flush=True)
                        downloaded = gdown.download(url, str(partial), quiet=True, resume=True)
                        if downloaded is None:
                            raise RuntimeError("Official download failed; preserve partial file")
                        if not zipfile.is_zipfile(partial):
                            raise ValueError(
                                "Downloaded response is not a ZIP; preserve for diagnosis"
                            )
                        partial.rename(archive)
                    with zipfile.ZipFile(archive) as zipped:
                        infos = zipped.infolist()
                        total = sum(i.file_size for i in infos)
                        if shutil.disk_usage(ROOT).free < total + 2 * 1024**3:
                            raise ValueError(
                                "Insufficient space for measured uncompressed ZIP plus 2 GiB reserve"
                            )
                        for info in infos:
                            target = (raw / info.filename).resolve()
                            if not target.is_relative_to(raw.resolve()):
                                raise ValueError("Unsafe archive member")
                        bad = zipped.testzip()
                        if bad:
                            raise ValueError(f"ZIP CRC failure: {bad}")
                        image_root = raw / "img_align_celeba"
                        if image_root.exists():
                            existing = sum(1 for p in image_root.rglob("*.jpg"))
                            if existing != sum(i.filename.lower().endswith(".jpg") for i in infos):
                                raise ValueError(
                                    "Existing extraction incomplete; preserve and inspect instead of overwriting"
                                )
                        else:
                            zipped.extractall(raw)
                    result.update(
                        images_downloaded=True,
                        archive_sha256=file_sha256(archive),
                        archive_bytes=archive.stat().st_size,
                        extracted_bytes=total,
                        archive_entries=len(infos),
                        image_root=str(image_root),
                        acquisition_wall_seconds=time.perf_counter() - started,
                        source_url=url,
                        acquired_utc=utc_now(),
                        dataset_version="CelebA official original aligned/cropped JPEG release",
                        archive_integrity="ZIP CRC checked; local SHA256 recorded, no publisher SHA256 claimed",
                    )
                    write_json(raw / f"image_acquisition_{run.path.name}.json", result)
        except (
            gdown.exceptions.FileURLRetrievalError,
            requests.RequestException,
            OSError,
            ValueError,
            RuntimeError,
            zipfile.BadZipFile,
        ) as error:
            errors.append({"artifact": "img_align_celeba.zip", "error": str(error)})
            print("Image acquisition failed:", error, file=sys.stderr)
        result["errors"] = errors
        write_json(run.path / "summary.json", result)
        print(json.dumps(result, indent=2))
        run.metric(0, **result)
        if errors:
            raise RuntimeError(
                "Acquisition failed; see summary.json for independent artifact errors"
            )


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
