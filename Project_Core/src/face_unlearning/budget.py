"""Capped deterministic budget allocation and a union-based training-access ledger."""

import math
import random
from dataclasses import dataclass, field


def allocate_slots(weights, capacities, total):
    if set(weights) != set(capacities) or not isinstance(total, int) or total < 0:
        raise ValueError("Keys must match and total must be a nonnegative integer")
    if any(not isinstance(c, int) or c < 0 for c in capacities.values()):
        raise ValueError("Capacities must be nonnegative integers")
    if any(not math.isfinite(float(w)) or w < 0 for w in weights.values()):
        raise ValueError("Weights must be finite and nonnegative")
    if total > sum(capacities.values()):
        raise ValueError("Requested budget exceeds available unique images")
    result = dict.fromkeys(weights, 0)
    remaining = total
    active = {k for k in weights if capacities[k] > 0}
    while remaining:
        ordered = sorted(active, key=str)
        weight_sum = sum(weights[k] for k in ordered)
        shares = {
            k: remaining * (weights[k] / weight_sum if weight_sum else 1 / len(ordered))
            for k in ordered
        }
        saturated = [k for k in ordered if capacities[k] - result[k] <= shares[k]]
        if saturated:
            for key in saturated:
                slots = capacities[key] - result[key]
                result[key] += slots
                remaining -= slots
                active.remove(key)
            continue
        floors = {k: math.floor(shares[k]) for k in ordered}
        for key in ordered:
            result[key] += floors[key]
            remaining -= floors[key]
        fractional = sorted(ordered, key=lambda k: (-(shares[k] - floors[k]), str(k)))
        for key in fractional[:remaining]:
            result[key] += 1
        remaining = 0
    return result


def select_retained(
    pools, budget, damage, method="damage_count", seed=42, epsilon=1e-6, count_exponent=0.5
):
    """All methods here reserve one shared-seed probe per identity.

    `random` allocates additional slots uniformly over remaining images; `uniform`
    allocates equally over identities. A separate global-random baseline can omit
    probes but must report its distinct access protocol.
    """
    keys = sorted(pools, key=str)
    if not keys or any(not pools[k] for k in keys):
        raise ValueError("Each retained identity needs at least one image")
    all_ids = [image for key in keys for image in pools[key]]
    if len(set(all_ids)) != len(all_ids):
        raise ValueError("Training image IDs must be globally unique")
    if not isinstance(budget, int) or not len(keys) <= budget <= len(all_ids):
        raise ValueError("Budget must cover probes and fit available images")
    if not math.isfinite(epsilon) or epsilon <= 0 or not math.isfinite(count_exponent):
        raise ValueError("Invalid allocation parameters")
    allowed = {"random", "uniform", "count_only", "damage_only", "damage_count", "shuffled_damage"}
    if method not in allowed:
        raise ValueError(f"Unknown selection method {method}")
    if method in {"damage_only", "damage_count", "shuffled_damage"} and (
        set(damage) != set(keys) or any(not math.isfinite(damage[k]) or damage[k] < 0 for k in keys)
    ):
        raise ValueError("Need one finite nonnegative damage score per retained identity")
    rng = random.Random(seed)
    probes = {k: rng.choice(sorted(pools[k])) for k in keys}
    remaining = {k: sorted(set(pools[k]) - {probes[k]}) for k in keys}
    extra = budget - len(keys)
    effective_damage = dict(damage)
    if method == "shuffled_damage":
        values = [damage[k] for k in keys]
        random.Random(seed + 1000003).shuffle(values)
        effective_damage = dict(zip(keys, values))
    if method == "random":
        flat = [(k, image) for k in keys for image in remaining[k]]
        selected_extra = rng.sample(flat, extra)
        chosen = {k: [probes[k]] for k in keys}
        for key, image in selected_extra:
            chosen[key].append(image)
    else:
        weights = {}
        for key in keys:
            numerator = (
                effective_damage[key] + epsilon
                if method in {"damage_only", "damage_count", "shuffled_damage"}
                else 1.0
            )
            denominator = (
                len(pools[key]) ** count_exponent
                if method in {"count_only", "damage_count", "shuffled_damage"}
                else 1.0
            )
            weights[key] = numerator / denominator
        slots = allocate_slots(weights, {k: len(remaining[k]) for k in keys}, extra)
        chosen = {k: [probes[k]] + rng.sample(remaining[k], slots[k]) for k in keys}
    return {
        "method": method,
        "seed": seed,
        "budget": budget,
        "probes": probes,
        "selected": chosen,
        "allocations": {k: len(v) for k, v in chosen.items()},
    }


@dataclass
class AccessLedger:
    allowed_train_ids: set
    budget: int
    seen: set = field(default_factory=set)
    events: list = field(default_factory=list)

    def record(self, image_ids, purpose):
        ids = set(image_ids)
        if not ids <= self.allowed_train_ids:
            raise ValueError("Access includes disallowed, held-out or forgotten image IDs")
        union = self.seen | ids
        if len(union) > self.budget:
            raise ValueError(f"Unique training access {len(union)} exceeds budget {self.budget}")
        self.seen = union
        self.events.append({"purpose": purpose, "images": sorted(ids), "union_count": len(union)})
        return len(union)
