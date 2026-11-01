"""Local-only CelebA inventory, cached content fingerprints, deterministic exclusions.

No face pixels leave the image root. Near matches are a conservative hash heuristic,
not proof of absence of photo-session or semantic leakage.
"""

import hashlib
import json
import os
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .artifacts import file_sha256

FINGERPRINT_VERSION = "rgb-exif-dhash-ahash-v1"


def read_labels(path):
    labels = {}
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        parts = line.split()
        if len(parts) != 2 or not re.fullmatch(r"\d{6}\.jpg", parts[0]):
            raise ValueError(f"Invalid identity annotation line {number}")
        if not parts[1].isdigit() or int(parts[1]) <= 0 or parts[0] in labels:
            raise ValueError(f"Duplicate filename or invalid identity on line {number}")
        labels[parts[0]] = str(int(parts[1]))
    if not labels:
        raise ValueError("Empty identity annotation file")
    return labels


def validate_provenance(value):
    for key in ("source_url", "acquired_utc", "dataset_version", "image_variant", "terms_url"):
        if not isinstance(value.get(key), str) or not value[key].strip():
            raise ValueError(f"Acquisition provenance needs {key}")
    if value["image_variant"] != "official_align_cropped_jpeg":
        raise ValueError("This protocol requires official aligned/cropped JPEG images")
    if value.get("noncommercial_research_only") is not True:
        raise ValueError("Record the applicable noncommercial research restriction")
    access = value.get("identity_access", {})
    author_grant = access.get("approved") is True
    public_release = (
        access.get("basis") == "official_author_linked_public_release"
        and access.get("public_listing_observed") is True
    )
    if not (author_grant or public_release) or not access.get("reference"):
        raise ValueError(
            "Approved identity-label access and a local evidence reference are required"
        )
    return value


def _bits(array):
    return f"{int(''.join('1' if x else '0' for x in array.ravel()), 2):016x}"


def fingerprint(path):
    content_hash = file_sha256(path)
    with Image.open(path) as source:
        source.load()
        image = ImageOps.exif_transpose(source).convert("RGB")
        width, height = image.size
        gray = image.convert("L")
        small = np.asarray(gray.resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
        average = np.asarray(gray.resize((8, 8), Image.Resampling.LANCZOS), dtype=np.int16)
        pixel_hash = hashlib.sha256(f"{width}x{height}:RGB:".encode() + image.tobytes()).hexdigest()
        return {
            "sha256": content_hash,
            "pixel_sha256": pixel_hash,
            "dhash": _bits(small[:, 1:] > small[:, :-1]),
            "ahash": _bits(average > average.mean()),
            "width": width,
            "height": height,
        }


def inventory(image_root, labels_path, cache_path, force_rehash=False, recursive=False):
    root = Path(image_root).resolve(strict=True)
    labels = read_labels(labels_path)
    paths = {}
    unlabelled = []
    with os.scandir(root) as entries:
        subdirectories = sorted(
            entry.name for entry in entries if entry.is_dir(follow_symlinks=False)
        )
    iterator = root.rglob("*") if recursive else root.glob("*")
    for path in sorted(iterator):
        if not path.is_file():
            continue
        if not path.resolve().is_relative_to(root):
            raise ValueError(f"Image symlink leaves the image root: {path}")
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        if path.name not in labels:
            unlabelled.append(path.relative_to(root).as_posix())
            continue
        if path.name in paths:
            raise ValueError(f"Ambiguous duplicate basename in image root: {path.name}")
        paths[path.name] = path
    Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
    rows, excluded, cache_hits = [], [], 0
    with sqlite3.connect(cache_path) as cache:
        cache.execute("CREATE TABLE IF NOT EXISTS fingerprints (key TEXT PRIMARY KEY, value TEXT)")
        for index, (name, path) in enumerate(sorted(paths.items()), 1):
            stat = path.stat()
            key = json.dumps(
                [str(path.resolve()), stat.st_size, stat.st_mtime_ns, FINGERPRINT_VERSION]
            )
            hit = (
                None
                if force_rehash
                else cache.execute("SELECT value FROM fingerprints WHERE key=?", (key,)).fetchone()
            )
            try:
                info = json.loads(hit[0]) if hit else fingerprint(path)
                if not hit:
                    cache.execute(
                        "INSERT OR REPLACE INTO fingerprints VALUES (?,?)", (key, json.dumps(info))
                    )
                else:
                    cache_hits += 1
                rows.append(
                    {
                        "image_id": name,
                        "identity": labels[name],
                        "relative_path": path.relative_to(root).as_posix(),
                        "bytes": stat.st_size,
                        **info,
                    }
                )
            except (OSError, ValueError, UnidentifiedImageError) as error:
                excluded.append({"image_id": name, "reason": "decode_error", "detail": str(error)})
            if index % 2000 == 0:
                cache.commit()
                print(f"Inventory: {index}/{len(paths)}, cache hits={cache_hits}", flush=True)
    missing = sorted(set(labels) - set(paths))
    return rows, {
        "scan_scope": "recursive" if recursive else "direct children of the explicit image root",
        "ignored_subdirectories": [] if recursive else subdirectories,
        "labelled_entries": len(labels),
        "present_labelled_files": len(paths),
        "decoded_files": len(rows),
        "cache_hits": cache_hits,
        "missing_labelled_files": missing,
        "unlabelled_files": unlabelled,
        "decode_exclusions": excluded,
        "fingerprint_version": FINGERPRINT_VERSION,
        "cache_policy": "absolute path + byte size + mtime_ns + fingerprint version; --force-rehash bypasses",
    }


def duplicate_audit(rows, rule):
    """Connected components globally; drop ambiguous identity components entirely.

    For distance <=t, at least one of t+1 disjoint hash bands is identical.
    Band indexing gives exact candidate recall for the declared dHash threshold.
    """
    rows = sorted(rows, key=lambda r: r["image_id"])
    size = len(rows)
    parent = list(range(size))
    edges = []

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j, reason, dh=0, ah=0):
        left, right = find(i), find(j)
        if left != right:
            parent[max(left, right)] = min(left, right)
        edges.append(
            {
                "image_id_a": rows[j]["image_id"],
                "image_id_b": rows[i]["image_id"],
                "reason": reason,
                "dhash_distance": dh,
                "ahash_distance": ah,
            }
        )

    by_file, by_pixel = {}, {}
    for i, row in enumerate(rows):
        for field, index, reason in (
            ("sha256", by_file, "exact_bytes"),
            ("pixel_sha256", by_pixel, "exact_decoded_pixels"),
        ):
            key = row[field]
            if key in index:
                union(i, index[key], reason)
            else:
                index[key] = i
    threshold = rule["dhash_max_distance"]
    if not 0 <= threshold <= 8 or not 0 <= rule["ahash_max_distance"] <= 64:
        raise ValueError("Unsupported fingerprint distance threshold")
    bands = threshold + 1
    bounds = [(b * 64 // bands, (b + 1) * 64 // bands) for b in range(bands)]
    buckets = defaultdict(list)
    dhashes = [int(row["dhash"], 16) for row in rows]
    ahashes = [int(row["ahash"], 16) for row in rows]
    for i, value in enumerate(dhashes):
        candidates = set()
        keys = []
        for band, (start, end) in enumerate(bounds):
            key = (band, (value >> start) & ((1 << (end - start)) - 1))
            keys.append(key)
            candidates.update(buckets[key])
        for j in sorted(candidates):
            if rows[i]["sha256"] == rows[j]["sha256"]:
                continue
            dh = (value ^ dhashes[j]).bit_count()
            if dh <= threshold:
                ah = (ahashes[i] ^ ahashes[j]).bit_count()
                if ah <= rule["ahash_max_distance"]:
                    union(i, j, "near_hash", dh, ah)
        for key in keys:
            buckets[key].append(i)
    components = defaultdict(list)
    for i, row in enumerate(rows):
        components[find(i)].append(row)
    eligible, exclusions = [], []
    for component in components.values():
        canonical = min(component, key=lambda r: (r["sha256"], r["image_id"]))
        cluster = min(row["image_id"] for row in component)
        ambiguous = len({row["identity"] for row in component}) > 1
        for row in component:
            if ambiguous or row is not canonical:
                exclusions.append(
                    {
                        "image_id": row["image_id"],
                        "identity": row["identity"],
                        "cluster_id": cluster,
                        "reason": "cross_identity_duplicate_component"
                        if ambiguous
                        else "noncanonical_duplicate_component",
                    }
                )
            else:
                eligible.append({**row, "cluster_id": cluster})
    return sorted(eligible, key=lambda r: r["image_id"]), edges, exclusions
