"""Build the immutable Phase5 extended-evaluation bundle, sealed test part and rotated splits."""

import argparse
import json
import random
from collections import Counter, defaultdict

from face_unlearning.artifacts import Run, file_sha256, write_json
from face_unlearning.data_protocol import (
    GROUP_FIELDS,
    IMAGE_FIELDS,
    csv_bytes,
    derived_seed,
    digest,
    json_bytes,
    publish_bundle,
    read_csv,
    validate_bundle,
)
from face_unlearning.paths import ROOT

BASE = "Data/manifests/celeba100_5579340b202fd4d0ba21e3cf33b5657c08db6eb14463bd0251d8e406f5d0dcac"
PREPARATION = "Runs/data_preparation/20261019T084811777926Z_phase01_prepare_8cbe91/tables"
EXPECTED_ELIGIBLE = 200080
EXT_SEED = 45001
ROTATION_SEED = 45002
SIZES = {
    "val_unseen_identities": 200,
    "test_unseen_identities": 200,
    "proxy_identities": 400,
    "val_distractor_identities": 1000,
    "test_distractor_identities": 1000,
}
EXT_FIELDS = [
    "image_id",
    "identity",
    "relative_path",
    "sha256",
    "pixel_sha256",
    "dhash",
    "ahash",
    "width",
    "height",
    "role",
    "extra_source",
    "candidate_index",
]


def eligible_rows():
    excluded = {r["image_id"] for r in read_csv(ROOT / PREPARATION / "duplicate_exclusions.csv")}
    decode = {r["image_id"] for r in read_csv(ROOT / PREPARATION / "decode_exclusions.csv")}
    rows = [
        r
        for r in read_csv(ROOT / PREPARATION / "inventory.csv")
        if r["image_id"] not in excluded and r["image_id"] not in decode
    ]
    if len(rows) != EXPECTED_ELIGIBLE:
        raise ValueError(f"Eligible count {len(rows)} differs from Phase1 {EXPECTED_ELIGIBLE}")
    return rows


def publish(prefix, files):
    hashes = {name: digest(content) for name, content in sorted(files.items())}
    bundle = digest(json_bytes(hashes))
    path = ROOT / "Data/manifests" / f"{prefix}_{bundle}"
    payload = {**files, "hashes.json": json_bytes({"bundle_sha256": bundle, "files": hashes})}
    if path.exists():
        for name, value in payload.items():
            if (path / name).read_bytes() != value:
                raise ValueError("Existing immutable bundle differs; do not overwrite")
        return path, bundle
    path.mkdir(parents=True, exist_ok=False)
    for name, value in payload.items():
        with (path / name).open("xb") as stream:
            stream.write(value)
    return path, bundle


def build_extended():
    rows = eligible_rows()
    candidates = read_csv(ROOT / BASE / "candidates.csv")
    core = {r["identity"] for r in candidates}
    used = {r["image_id"] for r in candidates}
    by_identity = defaultdict(list)
    for row in rows:
        by_identity[row["identity"]].append(row)
    for values in by_identity.values():
        values.sort(key=lambda r: r["image_id"])

    # Extra forgotten queries: beyond-24 images and training candidates a low count leaves unused.
    # Indices 0 to 3 always train, so they never appear; active n filters the rest at load time.
    val_extra, test_extra = [], []
    candidate_index = defaultdict(list)
    for row in candidates:
        if row["role"] == "train_candidate" and int(row["candidate_index"]) >= 4:
            candidate_index[row["identity"]].append(row)
    for identity in sorted(core):
        pool = [
            {**r, "extra_source": "beyond_24", "candidate_index": ""}
            for r in by_identity[identity]
            if r["image_id"] not in used
        ]
        pool += [
            {**r, "extra_source": "unused_candidate"} for r in candidate_index[identity]
        ]
        pool.sort(key=lambda r: r["image_id"])
        random.Random(derived_seed(EXT_SEED, f"extra:{identity}")).shuffle(pool)
        for index, row in enumerate(pool):
            part = val_extra if index % 2 == 0 else test_extra
            part.append({**row, "role": "extra_query"})

    # Other identities: disjoint partitions, so no person appears in two roles.
    others = sorted(i for i, v in by_identity.items() if i not in core and len(v) >= 4)
    random.Random(derived_seed(EXT_SEED, "other_identities")).shuffle(others)
    cursor = 0
    partition = {}
    for key, size in SIZES.items():
        partition[key] = others[cursor : cursor + size]
        cursor += size
    if cursor > len(others):
        raise ValueError("Not enough other identities")

    def pick(identities, per_identity, role, namespace):
        chosen = []
        for identity in identities:
            pool = list(by_identity[identity])
            random.Random(derived_seed(EXT_SEED, f"{namespace}:{identity}")).shuffle(pool)
            chosen += [
                {**r, "role": role, "extra_source": "", "candidate_index": ""}
                for r in pool[:per_identity]
            ]
        return chosen

    val_unseen = pick(partition["val_unseen_identities"], 4, "unseen", "val_unseen")
    test_unseen = pick(partition["test_unseen_identities"], 4, "unseen", "test_unseen")
    proxy = pick(partition["proxy_identities"], 1, "proxy", "proxy")
    val_distractors = pick(partition["val_distractor_identities"], 2, "distractor", "val_dist")
    test_distractors = pick(partition["test_distractor_identities"], 2, "distractor", "test_dist")

    sealed_files = {
        "test_distractors.csv": csv_bytes(test_distractors, EXT_FIELDS),
        "test_unseen.csv": csv_bytes(test_unseen, EXT_FIELDS),
        "test_extra.csv": csv_bytes(test_extra, EXT_FIELDS),
    }
    sealed_path, sealed_hash = publish("phase5_ext_SEALED_TEST", sealed_files)
    extra_counts = Counter(r["identity"] for r in val_extra)
    protocol = {
        "classification": "phase5_extended_evaluation_protocol",
        "seed": EXT_SEED,
        "base_bundle": BASE,
        "sizes": SIZES,
        "images_per_distractor_identity": 2,
        "images_per_unseen_identity": 4,
        "images_per_proxy_identity": 1,
        "sealed_test_bundle_sha256": sealed_hash,
        "sealed_test_rule": "Phase6 only, after selections are sealed. Phase5 code must not read it.",
        "source_tables": PREPARATION,
        "duplicate_rule": "Global Phase1 duplicate exclusions already applied to the eligible pool",
    }
    files = {
        "val_distractors.csv": csv_bytes(val_distractors, EXT_FIELDS),
        "val_unseen.csv": csv_bytes(val_unseen, EXT_FIELDS),
        "val_extra.csv": csv_bytes(val_extra, EXT_FIELDS),
        "proxy_pool.csv": csv_bytes(proxy, EXT_FIELDS),
        "protocol.json": json_bytes(protocol),
    }
    path, bundle = publish("phase5_ext", files)
    checks = {
        "identity_partitions_disjoint": len(set().union(*map(set, partition.values())))
        == sum(SIZES.values()),
        "no_core_identity_in_partitions": not (core & set().union(*map(set, partition.values()))),
        "no_image_overlap_with_candidates_except_extra": not (
            {r["image_id"] for r in val_distractors + val_unseen + proxy} & used
        ),
        "val_test_extra_disjoint": not (
            {r["image_id"] for r in val_extra} & {r["image_id"] for r in test_extra}
        ),
    }
    if not all(checks.values()):
        raise AssertionError(checks)
    return {
        "bundle": str(path.relative_to(ROOT)),
        "bundle_sha256": bundle,
        "sealed_bundle": str(sealed_path.relative_to(ROOT)),
        "sealed_bundle_sha256": sealed_hash,
        "val_distractor_images": len(val_distractors),
        "val_unseen_images": len(val_unseen),
        "proxy_images": len(proxy),
        "val_extra_images": len(val_extra),
        "val_extra_per_identity_min": min(extra_counts.get(i, 0) for i in core),
        "val_extra_per_identity_max": max(extra_counts.values()),
        "checks": checks,
    }


def rotated_groups(name, base_groups, targets):
    """Fixed before any result. Keeps group sizes 50/30/20 and moves the development targets."""
    old = defaultdict(list)
    for row in base_groups:
        old[row["group"]].append(row["identity"])
    rng = random.Random(derived_seed(ROTATION_SEED, name))
    assignment = {}
    if name == "rot1":
        for identity in old["low"] + old["medium"]:
            assignment[identity] = "high"
        pool = sorted(old["high"], key=lambda i: (i != targets["high"], i))
        head, rest = pool[:1], pool[1:]
        rng.shuffle(rest)
        for identity in head + rest[:19]:
            assignment[identity] = "low"
        for identity in rest[19:]:
            assignment[identity] = "medium"
    elif name == "rot2":
        for identity in old["low"]:
            assignment[identity] = "medium"
        pool = sorted(old["medium"], key=lambda i: (i != targets["medium"], i))
        head, rest = pool[:1], pool[1:]
        rng.shuffle(rest)
        for identity in head + rest[:19]:
            assignment[identity] = "low"
        for identity in rest[19:]:
            assignment[identity] = "medium"
        for identity in old["high"]:
            assignment[identity] = "high"
    else:
        raise ValueError(name)
    return assignment


def build_rotated(name, targets):
    base = ROOT / BASE
    base_groups = read_csv(base / "groups.csv")
    assignment = rotated_groups(name, base_groups, targets)
    if Counter(assignment.values()) != {"high": 50, "medium": 30, "low": 20}:
        raise AssertionError("Rotated group sizes changed")
    counts = {"high": 16, "medium": 8, "low": 4}
    groups = sorted(
        (
            {
                "identity": r["identity"],
                "group": assignment[r["identity"]],
                "imbalanced_train": counts[assignment[r["identity"]]],
                "balanced_train": 8,
            }
            for r in base_groups
        ),
        key=lambda r: r["identity"],
    )
    candidates = read_csv(base / "candidates.csv")
    selected, train, balanced, validation, test = [], [], [], [], []
    for row in candidates:
        identity, index = row["identity"], int(row["candidate_index"])
        new = {**row, "group": assignment[identity]}
        selected.append(new)
        if row["role"] == "train_candidate":
            if index < counts[assignment[identity]]:
                train.append(new)
            if index < 8:
                balanced.append(new)
        elif row["role"] == "validation":
            validation.append(new)
        elif row["role"] == "test":
            test.append(new)
    tables = {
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
    files = {n: csv_bytes(rows, IMAGE_FIELDS) for n, rows in tables.items()}
    files["groups.csv"] = csv_bytes(groups, GROUP_FIELDS)
    split_hash = digest(b"".join(files[n] for n in sorted(files)))
    protocol = json.loads((base / "protocol.json").read_text())
    protocol.update(
        split_sha256=split_hash,
        rotation={"name": name, "seed": ROTATION_SEED, "base_bundle": BASE, "dev_targets": targets},
    )
    identities = sorted(assignment)
    requests = []
    target_set = set(targets.values())
    for spec in protocol["config"]["groups"]:
        pool = sorted(i for i, g in assignment.items() if g == spec["group"])
        for k in protocol["config"]["forget_counts"]:
            ordered = pool.copy()
            seed = derived_seed(ROTATION_SEED, f"{name}:K{k}:{spec['group']}")
            random.Random(seed).shuffle(ordered)
            if k == 1:
                # Development targets go first so the same person is studied at a new count.
                ordered.sort(key=lambda i: i not in target_set)
            for repetition in range(protocol["config"]["requests_per_group_and_k"]):
                forgotten = sorted(ordered[repetition * k : (repetition + 1) * k])
                requests.append(
                    {
                        "request_id": f"K{k}_{spec['group']}_{repetition:02d}",
                        "k": k,
                        "stratum": spec["group"],
                        "repetition": repetition,
                        "request_seed": seed,
                        "request_seed_namespace": f"{name}:K{k}:{spec['group']}",
                        "split_sha256": split_hash,
                        "forgotten_identities": forgotten,
                        "retained_identities": sorted(set(identities) - set(forgotten)),
                        "imbalanced_train_counts": dict.fromkeys(forgotten, spec["train"]),
                        "balanced_train_counts": dict.fromkeys(forgotten, 8),
                    }
                )
    files["requests.json"] = json_bytes(requests)
    files["protocol.json"] = json_bytes(protocol)
    hashes = {n: digest(content) for n, content in sorted(files.items())}
    bundle_hash = digest(json_bytes(hashes))
    files["hashes.json"] = json_bytes({"bundle_sha256": bundle_hash, "files": hashes})
    path, reused = publish_bundle(ROOT / "Data/manifests", bundle_hash, files)
    validation_result = validate_bundle(path)
    where = {}
    for key, target in targets.items():
        request = next(
            r for r in requests if r["k"] == 1 and r["forgotten_identities"] == [target]
        )
        where[key] = {"request_id": request["request_id"], "n": counts[assignment[target]]}
    return {
        "name": name,
        "bundle": str(path.relative_to(ROOT)),
        "bundle_sha256": bundle_hash,
        "split_sha256": split_hash,
        "reused": reused,
        "validated": validation_result["requests"] == 18,
        "development_targets": where,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    config = {"classification": "phase5_bundle_preparation", "ext_seed": EXT_SEED}
    with Run("phase5_bundles", config, "data_preparation") as run:
        requests = json.loads((ROOT / BASE / "requests.json").read_text())
        targets = {
            stratum: next(
                r["forgotten_identities"][0]
                for r in requests
                if r["request_id"] == f"K1_{stratum}_00"
            )
            for stratum in ("high", "medium", "low")
        }
        extended = build_extended()
        rotated = [build_rotated(name, targets) for name in ("rot1", "rot2")]
        result = {
            "extended": extended,
            "rotated": rotated,
            "inventory_table_sha256": file_sha256(ROOT / PREPARATION / "inventory.csv"),
        }
        write_json(run.path / "summary.json", result)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
