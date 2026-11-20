"""Phase5 components: count-aware margin, anchors, probe scores, access and firewall checks."""

import math
import random

import torch
from torch.nn import functional as F
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from .budget import AccessLedger
from .data_protocol import derived_seed
from .losses import dispersion_loss
from .unlearning_data import CachedDataset

DEVELOPMENT_ORIGINAL_SHA256 = "98812e3284495b030e4c52e9130ec45a5223a84dfe88f36c5f0b1a4a95319391"
DEVELOPMENT_REPETITIONS = (0, 1)
SCORED_METHODS = {
    "damage_count": ("ce", "damage_count"),
    "damage_only": ("ce", "damage_only"),
    "shuffled_damage": ("ce", "shuffled_damage"),
    "score_probe_drift": ("drift", "damage_only"),
    "score_head_cosine": ("head_cosine", "damage_only"),
    "score_probe_target_cosine": ("probe_target_cosine", "damage_only"),
}


def assert_development(request, original_sha256, entry):
    """Stop any Phase5 run from touching cells reserved for Phase6 confirmation."""
    if request["k"] != 1:
        raise ValueError("Phase5 firewall: K1 requests only")
    if entry.get("rotated_seed42_control"):
        if entry["stage"] != "E":
            raise ValueError("Phase5 firewall: rotated splits are Stage E only")
        return
    if original_sha256 != DEVELOPMENT_ORIGINAL_SHA256:
        raise ValueError("Phase5 firewall: development uses original seed 42 only")
    if request["repetition"] not in DEVELOPMENT_REPETITIONS:
        raise ValueError("Phase5 firewall: repetition reserved for confirmation")


def saturation_margin(n):
    """Largest margin whose HardDisp hinge can reach zero for n unit vectors."""
    if n < 2:
        raise ValueError("Dispersion needs at least two images")
    return 1.0 / (n - 1)


def count_aware_margin(n, m0=0.2, delta=0.05):
    return max(m0, saturation_margin(n) + delta)


def forget_objective(embeddings, labels, image_ids, rule):
    """HardDisp with a selectable margin rule; base and fixed call the Phase3 loss unchanged."""
    if rule["kind"] == "base":
        return dispersion_loss(embeddings, labels, rule["m0"], True, image_ids)
    if rule["kind"] == "fixed":
        return dispersion_loss(embeddings, labels, rule["m"], True, image_ids)
    if rule["kind"] != "count_aware":
        raise ValueError(f"Unknown margin rule {rule['kind']}")
    if len(set(map(str, image_ids))) != len(image_ids):
        raise ValueError("Count-aware margin needs distinct images in the batch")
    with torch.autocast(device_type=embeddings.device.type, enabled=False):
        z = F.normalize(embeddings.float(), dim=1)
        similarities = z @ z.T
    positive = labels[:, None].eq(labels[None, :])
    positive.fill_diagonal_(False)
    valid = positive.any(dim=1)
    if not valid.any():
        return embeddings.float().sum() * 0.0
    counts = (positive.sum(dim=1) + 1).tolist()
    margins = similarities.new_tensor(
        [count_aware_margin(n, rule["m0"], rule["delta"]) if n > 1 else 0.0 for n in counts]
    )
    nearest = similarities.masked_fill(~positive, float("-inf")).max(dim=1).values
    return F.relu(margins[valid] + nearest[valid]).mean()


def margin_used(rule, n):
    if rule["kind"] == "base":
        return rule["m0"]
    if rule["kind"] == "fixed":
        return rule["m"]
    return count_aware_margin(n, rule["m0"], rule["delta"])


def augment_view(tensor, preprocessing, seed, step, image_id):
    """Step-keyed square crop and photometric jitter; parameters frozen in the run plan."""
    rng = random.Random(derived_seed(seed, f"forget_aug:{step}:{image_id}"))
    size = tensor.shape[-1]
    side = max(2, round(size * math.sqrt(rng.uniform(0.7, 1.0))))
    top, left = rng.randint(0, size - side), rng.randint(0, size - side)
    brightness, contrast = rng.uniform(0.8, 1.2), rng.uniform(0.8, 1.2)
    mean = torch.tensor(preprocessing["mean"]).view(3, 1, 1)
    std = torch.tensor(preprocessing["std"]).view(3, 1, 1)
    crop = TF.resized_crop(
        tensor, top, left, side, side, [size, size], InterpolationMode.BILINEAR, antialias=True
    )
    pixels = ((crop * std + mean) * brightness).clamp(0.0, 1.0)
    center = pixels.mean(dim=(1, 2), keepdim=True)
    return ((center + (pixels - center) * contrast).clamp(0.0, 1.0) - mean) / std


def mean_preservation_loss(current, original):
    """Preserve only the batch mean of normalized embeddings, not each image."""
    if current.shape != original.shape or current.ndim != 2 or not len(current):
        raise ValueError("Need matching nonempty [N,D] embeddings")
    with torch.autocast(device_type=current.device.type, enabled=False):
        z = F.normalize(current.float(), dim=1)
        z0 = F.normalize(original.detach().float(), dim=1)
        return (z.mean(dim=0) - z0.mean(dim=0)).square().sum()


def select_anchor_subset(rows, budget, seed, method="random_cover"):
    """Below R: at most one image per identity. Sets are nested across budgets for one seed."""
    pools = {}
    for row in rows:
        if row["role"] != "train_candidate":
            raise ValueError("Selection includes nontraining images")
        pools.setdefault(row["identity"], []).append(row["image_id"])
    if not isinstance(budget, int) or not 1 <= budget <= len(pools):
        raise ValueError("Anchor budget must be between 1 and the retained identity count")
    identities = sorted(pools)
    rng = random.Random(seed)
    rng.shuffle(identities)
    if method == "random_cover":
        chosen = identities[:budget]
    elif method == "stratified_cover":
        groups = {r["identity"]: r["group"] for r in rows}
        strata = {}
        for identity in identities:
            strata.setdefault(groups[identity], []).append(identity)
        quotas = {g: budget * len(v) / len(identities) for g, v in strata.items()}
        slots = {g: math.floor(q) for g, q in quotas.items()}
        order = sorted(quotas, key=lambda g: (-(quotas[g] - slots[g]), g))
        for group in order[: budget - sum(slots.values())]:
            slots[group] += 1
        chosen = [i for g in sorted(strata) for i in strata[g][: slots[g]]]
    else:
        raise ValueError(f"Unknown anchor selector {method}")
    pick = random.Random(derived_seed(seed, "anchor_image"))
    selected = {}
    for identity in sorted(pools):
        image = pick.choice(sorted(pools[identity]))
        if identity in chosen:
            selected[identity] = [image]
    return {
        "method": method,
        "seed": seed,
        "budget": budget,
        "probes": {},
        "selected": selected,
        "allocations": {k: 1 for k in selected},
        "covered_identities": len(selected),
    }


def select_proxy(pool_rows, size, seed):
    """Proxy anchors from identities outside the training set; nested across sizes."""
    rows = sorted(pool_rows, key=lambda r: r["image_id"])
    if not isinstance(size, int) or not 1 <= size <= len(rows):
        raise ValueError("Proxy size must fit the pool")
    random.Random(seed).shuffle(rows)
    return rows[:size]


class ProxyDataset(CachedDataset):
    """Proxy anchors have their own ledger P and never touch the retained budget B."""

    def __init__(self, rows, ledger, image_root, preprocessing):
        ids = [r["image_id"] for r in rows]
        if any(r["role"] != "proxy" for r in rows):
            raise ValueError("Only proxy rows can enter the proxy dataset")
        ledger.record(ids, "proxy_raw_byte_verification")
        self.ledger = ledger
        self.purpose = "unspecified_tensor_access"
        mapping = {r["identity"]: 0 for r in rows}
        super().__init__(rows, image_root, mapping, preprocessing, training=False)

    def __getitem__(self, index):
        self.ledger.record([self.rows[index]["image_id"]], self.purpose)
        return super().__getitem__(index)


def make_proxy_ledger(pool_rows, size):
    return AccessLedger({r["image_id"] for r in pool_rows}, size)


def allocation_audit(pools, probes, weights, selected, budget):
    """Fractional first-pass quotas and caps next to the final integer allocation."""
    extra = budget - len(pools)
    total = sum(weights.values())
    rows = []
    for identity in sorted(pools):
        capacity = len(pools[identity]) - 1
        got = len(selected[identity]) - 1
        rows.append(
            {
                "identity": identity,
                "n_train": len(pools[identity]),
                "probe": probes[identity],
                "priority": weights[identity],
                "first_pass_quota": extra * weights[identity] / total if total else 0.0,
                "cap": capacity,
                "extra_slots": got,
                "saturated": got == capacity,
                "selected_images": got + 1,
            }
        )
    return rows


def priority_weights(scores, pools, method, epsilon=1e-6, count_exponent=0.5):
    """The same weights select_retained computes, exposed for the allocation audit."""
    use_count = method in {"count_only", "damage_count", "shuffled_damage"}
    use_score = method in {"damage_only", "damage_count", "shuffled_damage"}
    return {
        identity: ((scores[identity] + epsilon) if use_score else 1.0)
        / (len(pools[identity]) ** count_exponent if use_count else 1.0)
        for identity in sorted(pools)
    }


def probe_scores(ce_before, ce_after, drift, head_cosine, probe_target_cosine):
    """All per-identity scores; signed values are logged, allocation uses the clamped ones."""
    rows = {}
    for identity in sorted(ce_before):
        signed = ce_after[identity] - ce_before[identity]
        rows[identity] = {
            "identity": identity,
            "ce_before": ce_before[identity],
            "ce_after": ce_after[identity],
            "ce_signed": signed,
            "ce": max(0.0, signed),
            "ce_clamped_zero": signed <= 0.0,
            "drift": max(0.0, drift[identity]),
            "head_cosine_signed": head_cosine[identity],
            "head_cosine": max(0.0, head_cosine[identity]),
            "probe_target_cosine_signed": probe_target_cosine[identity],
            "probe_target_cosine": max(0.0, probe_target_cosine[identity]),
        }
    return rows
