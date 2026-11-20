"""Phase 6 hooks: request extension, firewall, per-request proxy draw and sealed test embeddings.

Only entries with ``phase == 6`` reach this module, so Phase 5 behaviour and the hash-locked science files
(train_protected, protected_support, losses, budget, unlearn_base, metrics, unlearning_data, unlearning_eval)
are unchanged. Test images are embedded into ``<run>/sealed_test`` at the endpoint; no test metric is computed
here. Metrics are computed only by the Phase 6 release script after the selection seal exists.
"""

import json
import random
import time

import numpy as np
import torch

from . import train_protected
from .artifacts import file_sha256, write_json
from .data_protocol import derived_seed, digest, json_bytes, read_csv
from .paths import ROOT
from .robust_eval import embed_tensors, extended_tensors
from .training_data import identity_mapping
from .unlearn_base import read_json, verify_inputs

SEALED_BUNDLE = "Data/manifests/phase5_ext_SEALED_TEST_fdf2cc83830e79166db7566e69af8e0247d205a25ce8a9def388f84a74ea9b10"
SEALED_SHA256 = "fdf2cc83830e79166db7566e69af8e0247d205a25ce8a9def388f84a74ea9b10"
DEVELOPMENT = {f"K1_{s}_{r}" for s in ("high", "medium", "low") for r in ("00", "01")}
SEED42 = "98812e3284495b030e4c52e9130ec45a5223a84dfe88f36c5f0b1a4a95319391"
PROXY_SEED = 45003


def make_context(entry):
    """Same steps and seeding as train_protected.context, but the request comes from the frozen Phase 6
    extension (or the registry entry it copies) and the training file may be the balanced one."""
    request = entry["request_def"]
    train_file = entry.get("train_file", "train_imbalanced.csv")

    def context(config, request_id):
        if request_id != request["request_id"]:
            raise ValueError("Phase6 request mismatch")
        if read_json(ROOT / "Project_Guides/phase03_gate.json")["next_phase"] != 4:
            raise ValueError("Phase3 prerequisite not passed")
        bundle, hashes = verify_inputs(config)
        if str(bundle.relative_to(ROOT)).replace("\\", "/") != request["bundle"]:
            raise ValueError("Phase6 request belongs to a different bundle")
        original = torch.load(ROOT / config["original_checkpoint"], map_location="cpu", weights_only=False)
        if original["split_sha256"] != config["split_sha256"]:
            raise ValueError("Checkpoint/split mismatch")
        seed = derived_seed(config["unlearning_seed"], request_id)
        random.seed(seed)
        np.random.seed(seed % 2**32)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.set_num_threads(config["threads"])
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        groups = {r["identity"]: r["group"] for r in read_csv(bundle / "groups.csv")}
        train = read_csv(bundle / train_file)
        forgotten = set(request["forgotten_identities"])
        frows = [r for r in train if r["identity"] in forgotten]
        rrows = [r for r in train if r["identity"] not in forgotten]
        if not frows:
            raise ValueError("Target has no training images in this split")
        shared = {
            "image_root": ROOT / config["image_root"],
            "identity_to_label": identity_mapping(bundle),
            "preprocessing": original["config"]["preprocessing"],
            "training": False,
        }
        return bundle, hashes, request, original, seed, groups, forgotten, frows, rrows, shared

    return context


def install(entry, module):
    """Point both the runner and the pilot builder at the Phase 6 context for this process only."""
    ctx = make_context(entry)
    train_protected.context = ctx
    module.context = ctx


def firewall(request, config, entry):
    if request["k"] != 1:
        raise ValueError("Phase6 firewall: K1 only")
    if config.get("test_allowed"):
        raise ValueError("Phase6 never computes test metrics inside a run")
    if entry["role"] not in ("primary", "comparator", "diagnostic"):
        raise ValueError("Phase6 firewall: unknown role")
    if request["request_id"] in DEVELOPMENT and config["original_sha256"] == SEED42:
        raise ValueError("Phase6 firewall: development cells are not rerun")
    if config["original_sha256"] != entry["overrides"]["original_sha256"]:
        raise ValueError("Phase6 firewall: original differs from the frozen plan")


def proxy_seed(request_id):
    """Declared in the frozen spec: each Phase 6 target gets its own proxy draw."""
    return derived_seed(PROXY_SEED, f"proxy_order:{request_id}")


def write_sealed_test(model, config, bundle, shared, target, run_path):
    """Embed the base test split and the sealed extended test parts; no metric is computed."""
    started = time.perf_counter()
    path = ROOT / SEALED_BUNDLE
    registry = json.loads((path / "hashes.json").read_text(encoding="utf-8"))
    if registry["bundle_sha256"] != SEALED_SHA256 or digest(json_bytes(registry["files"])) != SEALED_SHA256:
        raise ValueError("Sealed bundle registry mismatch")
    parts = {}
    for name in ("test_distractors.csv", "test_unseen.csv", "test_extra.csv"):
        if file_sha256(path / name) != registry["files"][name]:
            raise ValueError(f"Changed sealed manifest: {name}")
        parts[name.removesuffix(".csv")] = read_csv(path / name)
    parts["test_extra"] = [r for r in parts["test_extra"] if r["identity"] == target]
    base_test = read_csv(bundle / "test.csv")
    cache = ROOT / "Data/cache" / f"phase6_sealed_{SEALED_SHA256[:16]}"
    preprocessing = shared["preprocessing"]
    arrays, ids = {}, {}
    rows_by_part = {"base_test": base_test, **parts}
    for name, rows in rows_by_part.items():
        cache_file = cache / (f"{name}.pt" if name != "test_extra" else f"test_extra_{target}.pt")
        if name == "base_test":
            cache_file = cache / f"base_test_{config['bundle_sha256'][:16]}.pt"
        tensors = extended_tensors(rows, cache_file, ROOT / config["image_root"], preprocessing) if rows else None
        z = embed_tensors(model, tensors, config["amp"]) if rows else torch.zeros(0, 512)
        arrays[name] = z.numpy().astype(np.float16)
        ids[name] = [r["image_id"] for r in rows]
    out = run_path / "sealed_test"
    out.mkdir(exist_ok=False)
    np.savez_compressed(out / "embeddings.npz", **arrays)
    write_json(out / "ids.json", ids)
    write_json(out / "SEALED.json", {"note": "Do not read before Project_Guides/phase06_selection_seal.json exists.",
                                     "sealed_bundle_sha256": SEALED_SHA256, "base_test_rows": len(base_test),
                                     "target": target})
    return {"sealed_test_sha256": file_sha256(out / "embeddings.npz"),
            "sealed_test_seconds": time.perf_counter() - started}
