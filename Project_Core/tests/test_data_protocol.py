"""SYNTHETIC METADATA / NON-FACE PIXEL FIXTURES ONLY. Not local research results."""

import copy
import hashlib
import json

import numpy as np
import pytest
from PIL import Image

from face_unlearning.data_inventory import (
    duplicate_audit,
    inventory,
    read_labels,
    validate_provenance,
)
from face_unlearning.data_protocol import (
    build_manifests,
    digest,
    json_bytes,
    publish_bundle,
    read_csv,
    validate_bundle,
    validate_config,
)
from face_unlearning.paths import CORE


@pytest.fixture
def config():
    return json.loads((CORE / "configs/data_protocol.json").read_text())


def metadata_rows(identities=105, photos=26):
    rows = []
    for identity in range(1, identities + 1):
        for image in range(photos):
            number = (identity - 1) * photos + image + 1
            name = f"{number:06d}.jpg"
            h = hashlib.sha256(f"SYNTHETIC_METADATA_ONLY:{name}".encode()).hexdigest()
            rows.append(
                {
                    "image_id": name,
                    "identity": str(identity),
                    "relative_path": name,
                    "sha256": h,
                    "pixel_sha256": h,
                    "cluster_id": name,
                    "dhash": h[:16],
                    "ahash": h[16:32],
                    "width": 178,
                    "height": 218,
                }
            )
    return rows


@pytest.fixture
def bundle(tmp_path, config):
    h, files = build_manifests(metadata_rows(), config, {"fixture": "SYNTHETIC_METADATA_ONLY"})
    path, _ = publish_bundle(tmp_path, h, files)
    return path


def test_full_protocol_counts_requests_and_positive_coverage(bundle):
    result = validate_bundle(bundle)
    assert result["counts"] == {
        "train_imbalanced": 1120,
        "train_balanced": 800,
        "validation": 400,
        "test": 400,
    }
    assert result["requests"] == 18
    groups = {r["identity"]: r["group"] for r in read_csv(bundle / "groups.csv")}
    imbalanced = read_csv(bundle / "train_imbalanced.csv")
    balanced = read_csv(bundle / "train_balanced.csv")
    for identity, group in groups.items():
        a = {r["image_id"] for r in imbalanced if r["identity"] == identity}
        b = {r["image_id"] for r in balanced if r["identity"] == identity}
        assert b <= a if group == "high" else a <= b
    assert (bundle / "validation.csv").read_bytes() == (
        bundle / "validation_gallery.csv"
    ).read_bytes()
    assert (bundle / "test.csv").read_bytes() == (bundle / "test_queries.csv").read_bytes()


def test_repeated_preparation_byte_identical_order_invariant_and_immutable(tmp_path, config):
    rows = metadata_rows()
    first, files = build_manifests(rows, config, {})
    second, again = build_manifests(list(reversed(rows)), config, {})
    assert first == second and files == again
    path, reused = publish_bundle(tmp_path, first, files)
    assert not reused
    assert publish_bundle(tmp_path, second, again) == (path, True)
    (path / "test.csv").write_text("tampered")
    with pytest.raises(ValueError, match="bytes differ"):
        publish_bundle(tmp_path, first, files)
    with pytest.raises(ValueError, match="Hash mismatch"):
        validate_bundle(path)


def test_seed_changes_are_explicit(config):
    h, files = build_manifests(metadata_rows(), config, {})
    other = copy.deepcopy(config)
    other["seeds"]["split"] += 20
    changed, changed_files = build_manifests(metadata_rows(), other, {})
    assert h != changed and files["groups.csv"] != changed_files["groups.csv"]
    other["seeds"]["requests"] = other["training_seeds"][0]
    with pytest.raises(ValueError, match="distinct"):
        validate_config(other)


def test_insufficient_real_inputs_never_generate_substitute(config):
    with pytest.raises(ValueError, match="found 99"):
        build_manifests(metadata_rows(identities=99), config, {})
    with pytest.raises(ValueError, match="found 0"):
        build_manifests(metadata_rows(identities=100, photos=23), config, {})


def resign_bundle(path):
    registry = json.loads((path / "hashes.json").read_text())
    registry["files"] = {n: digest((path / n).read_bytes()) for n in registry["files"]}
    registry["bundle_sha256"] = digest(json_bytes(registry["files"]))
    (path / "hashes.json").write_bytes(json_bytes(registry))


def test_validator_rejects_leakage_even_when_hash_registry_is_updated(bundle):
    train = (bundle / "train_imbalanced.csv").read_text().splitlines()
    held_out = (bundle / "test.csv").read_text().splitlines()
    train[1] = held_out[1]
    (bundle / "train_imbalanced.csv").write_text("\n".join(train) + "\n")
    resign_bundle(bundle)
    with pytest.raises(ValueError, match="counts|selection"):
        validate_bundle(bundle)


def test_validator_rejects_bad_query_gallery_even_when_resigned(bundle):
    (bundle / "test_gallery.csv").write_bytes((bundle / "validation.csv").read_bytes())
    resign_bundle(bundle)
    with pytest.raises(ValueError, match="query/gallery"):
        validate_bundle(bundle)


def test_global_exact_and_cross_identity_transitive_components(config):
    rows = metadata_rows(identities=2, photos=3)
    # Deliberate same-byte collision across identities, not only within an identity.
    rows[3]["sha256"] = rows[0]["sha256"]
    rows[1]["pixel_sha256"] = rows[0]["pixel_sha256"]
    eligible, edges, excluded = duplicate_audit(rows, config["near_duplicate_rule"])
    assert {r["image_id"] for r in eligible} == {rows[i]["image_id"] for i in (2, 4, 5)}
    assert len(excluded) == 3
    assert all(r["reason"] == "cross_identity_duplicate_component" for r in excluded)
    assert {r["reason"] for r in edges} >= {"exact_bytes", "exact_decoded_pixels"}


def test_near_duplicate_band_search_matches_brute_force(config):
    rows = metadata_rows(identities=1, photos=40)
    for index, row in enumerate(rows):
        base = int(rows[index // 4 * 4]["dhash"], 16)
        row["dhash"] = f"{base ^ ((1 << (index % 4)) - 1):016x}"
        row["ahash"] = "123456789abcdef0"
    _, edges, _ = duplicate_audit(rows, config["near_duplicate_rule"])
    found = {(e["image_id_a"], e["image_id_b"]) for e in edges if e["reason"] == "near_hash"}
    expected = {
        (a["image_id"], b["image_id"])
        for j, b in enumerate(rows)
        for a in rows[:j]
        if (int(a["dhash"], 16) ^ int(b["dhash"], 16)).bit_count() <= 2
    }
    assert found == expected


def test_cache_reuse_force_rehash_corrupt_missing_and_unlabelled(tmp_path):
    root = tmp_path / "images"
    root.mkdir()
    labels = tmp_path / "identity_CelebA.txt"
    labels.write_text("000001.jpg 1\n000002.jpg 1\n000003.jpg 2\n")
    rng = np.random.default_rng(7)
    Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(root / "000001.jpg")
    (root / "000002.jpg").write_bytes(b"CORRUPT NONFACE UNIT FIXTURE")
    Image.new("RGB", (8, 8)).save(root / "unlabelled.jpg")
    cache = tmp_path / "cache.sqlite"
    first, report = inventory(root, labels, cache)
    again, cached = inventory(root, labels, cache)
    forced, force_report = inventory(root, labels, cache, force_rehash=True)
    assert first == again == forced
    assert cached["cache_hits"] == 1 and force_report["cache_hits"] == 0
    assert report["missing_labelled_files"] == ["000003.jpg"]
    assert report["unlabelled_files"] == ["unlabelled.jpg"]
    assert report["decode_exclusions"][0]["image_id"] == "000002.jpg"
    Image.new("RGB", (10, 10), color=(12, 40, 80)).save(root / "000001.jpg")
    changed, _ = inventory(root, labels, cache)
    assert first[0]["sha256"] != changed[0]["sha256"]


@pytest.mark.parametrize(
    "text", ["000001.jpg 1\n000001.jpg 2", "../000001.jpg 1", "000001.jpg 0", "", "header identity"]
)
def test_invalid_or_ambiguous_label_files(tmp_path, text):
    path = tmp_path / "labels.txt"
    path.write_text(text)
    with pytest.raises(ValueError):
        read_labels(path)


def test_provenance_requires_actual_access_record():
    with pytest.raises(ValueError):
        validate_provenance({})
    provenance = {
        "source_url": "https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html",
        "acquired_utc": "2026-10-18",
        "dataset_version": "test only",
        "image_variant": "official_align_cropped_jpeg",
        "terms_url": "official URL",
        "noncommercial_research_only": True,
        "identity_access": {"approved": False, "reference": ""},
    }
    with pytest.raises(ValueError, match="identity-label access"):
        validate_provenance(provenance)


def test_official_public_release_does_not_fabricate_individual_author_grant():
    value = {
        "source_url": "https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html",
        "acquired_utc": "2026-10-19T08:31:01Z",
        "dataset_version": "official JPEG release",
        "image_variant": "official_align_cropped_jpeg",
        "terms_url": "official terms",
        "noncommercial_research_only": True,
        "identity_access": {
            "approved": False,
            "basis": "official_author_linked_public_release",
            "public_listing_observed": True,
            "reference": "saved official listing",
        },
    }
    assert validate_provenance(value)["identity_access"]["approved"] is False
    value["identity_access"]["public_listing_observed"] = False
    with pytest.raises(ValueError, match="identity-label access"):
        validate_provenance(value)


def test_official_flat_inventory_reports_nested_copy_without_using_it(tmp_path):
    root = tmp_path / "images"
    nested = root / "nested_copy"
    nested.mkdir(parents=True)
    Image.new("RGB", (8, 8), color=(12, 31, 40)).save(root / "000001.jpg")
    (nested / "000001.jpg").write_bytes((root / "000001.jpg").read_bytes())
    labels = tmp_path / "identity_CelebA.txt"
    labels.write_text("000001.jpg 1\n")
    rows, report = inventory(root, labels, tmp_path / "cache.sqlite")
    assert len(rows) == 1 and rows[0]["relative_path"] == "000001.jpg"
    assert report["ignored_subdirectories"] == ["nested_copy"]
    assert report["scan_scope"] == "direct children of the explicit image root"
    with pytest.raises(ValueError, match="Ambiguous duplicate basename"):
        inventory(root, labels, tmp_path / "cache.sqlite", recursive=True)
