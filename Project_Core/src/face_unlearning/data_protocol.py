"""Deterministic, content-addressed manifests. No filesystem or model-based selection."""

import csv
import hashlib
import io
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from .artifacts import file_sha256

IMAGE_FIELDS = [
    "image_id",
    "identity",
    "group",
    "relative_path",
    "sha256",
    "pixel_sha256",
    "cluster_id",
    "dhash",
    "ahash",
    "width",
    "height",
    "candidate_index",
    "role",
]
GROUP_FIELDS = ["identity", "group", "imbalanced_train", "balanced_train"]


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def digest(value):
    return hashlib.sha256(value).hexdigest()


def derived_seed(seed, namespace):
    return int(digest(f"{seed}:{namespace}".encode())[:16], 16)


def csv_bytes(rows, fields):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n", extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def validate_config(config):
    if config["identities"] != 100 or config["candidates_per_identity"] != 24:
        raise ValueError("This frozen phase requires 100 identities and 24 candidates each")
    if config["validation_per_identity"] != 4 or config["test_per_identity"] != 4:
        raise ValueError("This phase requires 4 validation and 4 test images per identity")
    if config["balanced_train_per_identity"] != 8:
        raise ValueError("Balanced condition requires 8 training images per identity")
    actual = [(r["group"], r["identities"], r["train"]) for r in config["groups"]]
    if actual != [("high", 50, 16), ("medium", 30, 8), ("low", 20, 4)]:
        raise ValueError("Count-group protocol changed; use a separately versioned protocol")
    seeds = list(config["seeds"].values())
    if len(set(seeds)) != len(seeds) or set(seeds) & set(config["training_seeds"]):
        raise ValueError("Split, request, selection and training seed values must be distinct")
    if config["forget_counts"] != [1, 5] or config["requests_per_group_and_k"] < 3:
        raise ValueError("Require K1/K5 and at least three requests per stratum")


def build_manifests(eligible, config, source):
    validate_config(config)
    by_identity = defaultdict(list)
    for row in eligible:
        by_identity[str(row["identity"])].append(row)
    candidates = sorted(identity for identity, rows in by_identity.items() if len(rows) >= 24)
    if len(candidates) < 100:
        raise ValueError(
            f"Need 100 identities with >=24 independent eligible images; found {len(candidates)}"
        )
    selection_seed = config["seeds"]["selection"]
    random.Random(derived_seed(selection_seed, "identity_selection")).shuffle(candidates)
    identities = sorted(candidates[:100])
    assignment = identities.copy()
    random.Random(derived_seed(config["seeds"]["split"], "group_assignment")).shuffle(assignment)
    groups = []
    cursor = 0
    for spec in config["groups"]:
        for identity in assignment[cursor : cursor + spec["identities"]]:
            groups.append(
                {
                    "identity": identity,
                    "group": spec["group"],
                    "imbalanced_train": spec["train"],
                    "balanced_train": 8,
                }
            )
        cursor += spec["identities"]
    groups.sort(key=lambda r: r["identity"])
    lookup = {r["identity"]: r for r in groups}
    selected, train, balanced, validation, test = [], [], [], [], []
    for identity in identities:
        pool = sorted(by_identity[identity], key=lambda r: r["image_id"])
        random.Random(derived_seed(selection_seed, f"candidates:{identity}")).shuffle(pool)
        pool = pool[:24]
        random.Random(derived_seed(config["seeds"]["split"], f"partition:{identity}")).shuffle(pool)
        group = lookup[identity]
        for index, original in enumerate(pool):
            role = "train_candidate" if index < 16 else "validation" if index < 20 else "test"
            row = {**original, "group": group["group"], "candidate_index": index, "role": role}
            selected.append(row)
            if index < group["imbalanced_train"]:
                train.append(row)
            if index < 8:
                balanced.append(row)
            if role == "validation":
                validation.append(row)
            elif role == "test":
                test.append(row)
    image_tables = {
        "candidates.csv": selected,
        "train_imbalanced.csv": train,
        "train_balanced.csv": balanced,
        "validation.csv": validation,
        "test.csv": test,
        "validation_queries.csv": validation,
        "validation_gallery.csv": validation,
        "test_queries.csv": test,
        "test_gallery.csv": test,
    }
    files = {name: csv_bytes(rows, IMAGE_FIELDS) for name, rows in image_tables.items()}
    files["groups.csv"] = csv_bytes(groups, GROUP_FIELDS)
    split_hash = digest(b"".join(files[name] for name in sorted(files)))
    requests = []
    for spec in config["groups"]:
        pool = sorted(r["identity"] for r in groups if r["group"] == spec["group"])
        for k in config["forget_counts"]:
            count = config["requests_per_group_and_k"]
            if k * count > len(pool):
                raise ValueError(
                    "Not enough stratum identities for disjoint requests within each K"
                )
            request_pool = pool.copy()
            block_seed = derived_seed(config["seeds"]["requests"], f"K{k}:{spec['group']}")
            random.Random(block_seed).shuffle(request_pool)
            for repetition in range(count):
                forgotten = sorted(request_pool[repetition * k : (repetition + 1) * k])
                requests.append(
                    {
                        "request_id": f"K{k}_{spec['group']}_{repetition:02d}",
                        "k": k,
                        "stratum": spec["group"],
                        "repetition": repetition,
                        "request_seed": block_seed,
                        "request_seed_namespace": f"K{k}:{spec['group']}",
                        "split_sha256": split_hash,
                        "forgotten_identities": forgotten,
                        "retained_identities": sorted(set(identities) - set(forgotten)),
                        "imbalanced_train_counts": {
                            i: lookup[i]["imbalanced_train"] for i in forgotten
                        },
                        "balanced_train_counts": dict.fromkeys(forgotten, 8),
                    }
                )
    files["requests.json"] = json_bytes(requests)
    files["protocol.json"] = json_bytes(
        {
            "config": config,
            "source": source,
            "split_sha256": split_hash,
            "evaluation": {
                "similarity": "exact normalized cosine",
                "self_exclusion": "image_id",
                "tie_breaking": "stable gallery manifest order",
                "gallery": "all 400 held-outs",
                "positives_per_query_after_self_exclusion": 3,
                "forgotten_gallery_positives": "retained",
                "ap_denominator": "all eligible positives",
                "macro_unit": "identity",
                "validation_and_test_separate": True,
            },
        }
    )
    hashes = {name: digest(content) for name, content in sorted(files.items())}
    bundle_hash = digest(json_bytes(hashes))
    files["hashes.json"] = json_bytes({"bundle_sha256": bundle_hash, "files": hashes})
    return bundle_hash, files


def publish_bundle(parent, bundle_hash, files):
    """Create once; byte-identical reruns reuse it; changed/corrupt bundles are errors."""
    path = Path(parent) / f"celeba100_{bundle_hash}"
    if path.exists():
        if {p.name for p in path.iterdir()} != set(files):
            raise ValueError("Existing immutable bundle file list differs")
        if any((path / name).read_bytes() != value for name, value in files.items()):
            raise ValueError("Existing immutable bundle bytes differ; do not overwrite")
        return path, True
    path.mkdir(parents=True, exist_ok=False)
    for name, value in files.items():
        with (path / name).open("xb") as stream:
            stream.write(value)
    return path, False


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_bundle(path, image_root=None, labels_path=None, provenance_path=None):
    """Validate actual files, not just target counts; optionally rehash selected raw images."""
    path = Path(path)
    registry = json.loads((path / "hashes.json").read_text())
    _require(
        digest(json_bytes(registry["files"])) == registry["bundle_sha256"], "Bundle hash mismatch"
    )
    _require(
        {p.name for p in path.iterdir()} == {*registry["files"], "hashes.json"},
        "Unexpected bundle files",
    )
    for name, expected in registry["files"].items():
        _require(Path(name).name == name, "Unsafe manifest filename")
        _require(file_sha256(path / name) == expected, f"Hash mismatch: {name}")
    protocol = json.loads((path / "protocol.json").read_text())
    validate_config(protocol["config"])
    candidates = read_csv(path / "candidates.csv")
    groups = read_csv(path / "groups.csv")
    _require(
        len(groups) == 100 and len({r["identity"] for r in groups}) == 100, "Invalid identity table"
    )
    group_map = {r["identity"]: r for r in groups}
    _require(
        Counter(r["group"] for r in groups) == {"high": 50, "medium": 30, "low": 20}, "Group counts"
    )
    for group in groups:
        _require(
            int(group["imbalanced_train"]) == {"high": 16, "medium": 8, "low": 4}[group["group"]]
            and int(group["balanced_train"]) == 8,
            "Group training counts",
        )
    _require(
        len(candidates) == 2400
        and Counter(r["identity"] for r in candidates) == dict.fromkeys(group_map, 24),
        "Candidate counts",
    )
    for field in ("image_id", "sha256", "pixel_sha256", "cluster_id", "relative_path"):
        _require(len({r[field] for r in candidates}) == 2400, f"Candidate duplicate: {field}")
    by_id = {r["image_id"]: r for r in candidates}
    for row in candidates:
        _require(row["group"] == group_map[row["identity"]]["group"], "Candidate group mismatch")
        index = int(row["candidate_index"])
        _require(0 <= index < 24, "Invalid candidate index")
        expected_role = "train_candidate" if index < 16 else "validation" if index < 20 else "test"
        _require(row["role"] == expected_role, "Candidate role mismatch")
        relative = Path(row["relative_path"])
        _require(not relative.is_absolute() and ".." not in relative.parts, "Unsafe image path")
    for identity in group_map:
        _require(
            {int(r["candidate_index"]) for r in candidates if r["identity"] == identity}
            == set(range(24)),
            "Candidate indices repeated",
        )
    tables = {}
    expected_sizes = {
        "train_imbalanced": 1120,
        "train_balanced": 800,
        "validation": 400,
        "test": 400,
    }
    for name, size in expected_sizes.items():
        table = read_csv(path / f"{name}.csv")
        tables[name] = table
        _require(
            len(table) == size and len({r["image_id"] for r in table}) == size, f"{name} counts"
        )
        _require(all(by_id.get(r["image_id"]) == r for r in table), f"{name} candidate mismatch")
        if name.startswith("train"):
            field = "imbalanced_train" if name == "train_imbalanced" else "balanced_train"
            expected = {i: int(g[field]) for i, g in group_map.items()}
            wanted = {
                r["image_id"]
                for r in candidates
                if int(r["candidate_index"]) < expected[r["identity"]]
            }
        else:
            expected = dict.fromkeys(group_map, 4)
            wanted = {r["image_id"] for r in candidates if r["role"] == name}
        _require(Counter(r["identity"] for r in table) == expected, f"{name} per-identity counts")
        _require({r["image_id"] for r in table} == wanted, f"{name} selection mismatch")
    for condition in ("train_imbalanced", "train_balanced"):
        for field in ("image_id", "sha256", "pixel_sha256", "cluster_id"):
            pools = [{r[field] for r in tables[name]} for name in (condition, "validation", "test")]
            _require(
                not any(pools[i] & pools[j] for i, j in ((0, 1), (0, 2), (1, 2))),
                f"Split leakage: {condition}/{field}",
            )
    # Recompute hash-neighbor exclusions on candidates: catches inconsistent cluster annotations.
    from .data_inventory import duplicate_audit

    _, edges, excluded = duplicate_audit(candidates, protocol["config"]["near_duplicate_rule"])
    _require(not edges and not excluded, "Selected candidates contain hash-duplicate neighbors")
    for split in ("validation", "test"):
        queries = read_csv(path / f"{split}_queries.csv")
        gallery = read_csv(path / f"{split}_gallery.csv")
        _require(
            queries == tables[split] and gallery == tables[split], f"{split} query/gallery differs"
        )
        _require(
            all(
                sum(
                    g["identity"] == q["identity"] and g["image_id"] != q["image_id"]
                    for g in gallery
                )
                == 3
                for q in queries
            ),
            "No-positive or wrong positive count",
        )
    split_files = sorted(
        [f"{n}.csv" for n in tables]
        + ["candidates.csv", "groups.csv"]
        + [f"{s}_{role}.csv" for s in ("validation", "test") for role in ("queries", "gallery")]
    )
    split_hash = digest(b"".join((path / n).read_bytes() for n in split_files))
    _require(split_hash == protocol["split_sha256"], "Split reference hash mismatch")
    requests = json.loads((path / "requests.json").read_text())
    expected_request_count = 6 * protocol["config"]["requests_per_group_and_k"]
    _require(
        len(requests) == expected_request_count
        and len({r["request_id"] for r in requests}) == expected_request_count,
        "Request count/IDs",
    )
    strata = Counter((r["k"], r["stratum"]) for r in requests)
    _require(
        strata
        == {
            (k, g): protocol["config"]["requests_per_group_and_k"]
            for k in (1, 5)
            for g in ("high", "medium", "low")
        },
        "Request strata",
    )
    used = defaultdict(set)
    for request in requests:
        forgot = set(request["forgotten_identities"])
        _require(
            len(forgot) == request["k"] == len(request["forgotten_identities"]),
            "Request K mismatch",
        )
        _require(
            forgot <= set(group_map)
            and all(group_map[i]["group"] == request["stratum"] for i in forgot),
            "Request group mismatch",
        )
        _require(
            set(request["retained_identities"]) == set(group_map) - forgot, "Retained complement"
        )
        _require(request["split_sha256"] == split_hash, "Request split reference")
        _require(
            request["imbalanced_train_counts"]
            == {i: int(group_map[i]["imbalanced_train"]) for i in forgot}
            and request["balanced_train_counts"] == dict.fromkeys(forgot, 8),
            "Request train counts",
        )
        key = (request["k"], request["stratum"])
        _require(not used[key] & forgot, "Within-stratum/K request overlap")
        used[key].update(forgot)
    if labels_path is not None:
        _require(
            file_sha256(labels_path) == protocol["source"]["labels_sha256"], "Label file changed"
        )
        from .data_inventory import read_labels

        labels = read_labels(labels_path)
        _require(
            all(labels.get(r["image_id"]) == r["identity"] for r in candidates),
            "Raw labels mismatch",
        )
    if provenance_path is not None:
        _require(
            file_sha256(provenance_path) == protocol["source"]["provenance_sha256"],
            "Provenance changed",
        )
    if image_root is not None:
        from .data_inventory import fingerprint

        root = Path(image_root).resolve(strict=True)
        for row in candidates:
            raw = (root / row["relative_path"]).resolve(strict=True)
            _require(raw.is_relative_to(root), "Image leaves root")
            info = fingerprint(raw)
            _require(
                all(str(info[k]) == str(row[k]) for k in info), f"Changed input: {row['image_id']}"
            )
    return {
        "bundle_sha256": registry["bundle_sha256"],
        "counts": expected_sizes,
        "identities": 100,
        "candidates": 2400,
        "queries_per_split": 400,
        "positives_per_query": 3,
        "requests": len(requests),
        "raw_images_rehashed": image_root is not None,
        "labels_rehashed": labels_path is not None,
        "provenance_rehashed": provenance_path is not None,
    }
