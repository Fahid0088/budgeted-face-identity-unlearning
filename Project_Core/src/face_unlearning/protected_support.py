"""Strict retained-image access, coverage baselines and Lu-inspired loss weighting."""

import hashlib
from collections import Counter

import torch
from torch.nn import functional as F

from .budget import AccessLedger, select_retained
from .data_protocol import derived_seed
from .unlearning_data import CachedDataset

BASELINES = ("random", "uniform", "count_only", "lu_weighted", "no_repair", "full_retain")


def select_baseline(rows, multiple, method, seed):
    if method not in BASELINES:
        raise ValueError("Unimplemented baseline; contribution selectors are not allowed here")
    pools = {}
    for row in rows:
        if row["role"] != "train_candidate":
            raise ValueError("Selection includes nontraining images")
        pools.setdefault(row["identity"], []).append(row["image_id"])
    if method == "no_repair":
        return {"selected": {}, "probes": {}, "allocations": {}, "budget": 0, "method": method}
    if method == "full_retain":
        selected = {k: sorted(v) for k, v in sorted(pools.items())}
        return {
            "selected": selected,
            "probes": {},
            "allocations": {k: len(v) for k, v in selected.items()},
            "budget": len(rows),
            "method": method,
            "outside_budget_league": True,
        }
    if multiple not in (2, 3, 4):
        raise ValueError("Budget multiple must be 2,3,4")
    selector = "uniform" if method == "lu_weighted" else method
    selection = select_retained(pools, multiple * len(pools), {}, method=selector, seed=seed)
    selection.update(method=method, allocation_selector=selector)
    return selection


class BudgetDataset(CachedDataset):
    """Charge every selected raw-file verification BEFORE the parent reads any bytes."""

    def __init__(self, rows, ledger, *args, **kwargs):
        ids = [r["image_id"] for r in rows]
        if len(ids) != len(set(ids)):
            raise ValueError("Selected manifest repeats an image")
        if any(r["role"] != "train_candidate" for r in rows):
            raise ValueError("Held-out rows cannot enter budget dataset")
        ledger.record(ids, "selected_raw_byte_verification")
        self.ledger = ledger
        self.purpose = "unspecified_tensor_access"
        self.exposure_counts = Counter()
        super().__init__(rows, *args, **kwargs)

    def __getitem__(self, index):
        image_id = self.rows[index]["image_id"]
        self.ledger.record([image_id], self.purpose)
        self.exposure_counts[(image_id, self.purpose)] += 1
        return super().__getitem__(index)


def state_hash(state):
    value = hashlib.sha256()
    for key, tensor in sorted(state.items()):
        value.update(key.encode())
        value.update(str(tensor.dtype).encode())
        value.update(str(tuple(tensor.shape)).encode())
        value.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return value.hexdigest()


def frozen_hash(model):
    return state_hash(
        {
            **{"head." + k: v for k, v in model.classifier.state_dict().items()},
            **{"buffer." + k: v for k, v in model.named_buffers()},
        }
    )


def squared_distances(current, original):
    if current.shape != original.shape or current.ndim != 2 or not len(current):
        raise ValueError("Need matching nonempty [N,D] embeddings")
    with torch.autocast(device_type=current.device.type, enabled=False):
        return (
            (F.normalize(current.float(), dim=1) - F.normalize(original.detach().float(), dim=1))
            .square()
            .sum(1)
        )


class LuClassPolicy:
    """Eqs5-8 inspired; normalized-distance loss and R*pi scaling are adaptations."""

    def __init__(self, identities, learning_rate=0.1, temperature=1.0):
        self.identities = sorted(identities)
        self.mapping = {identity: i for i, identity in enumerate(self.identities)}
        self.alpha = torch.zeros(len(self.identities), requires_grad=True)
        self.learning_rate, self.temperature = learning_rate, temperature

    def update_and_weights(self, errors, identities, seed, step):
        if len(errors) != len(identities) or not len(errors):
            raise ValueError("Loss/identity batch mismatch")
        generator = torch.Generator().manual_seed(derived_seed(seed, f"lu_gumbel:{step}"))
        u = torch.rand(len(self.alpha), generator=generator).clamp(1e-7, 1 - 1e-7)
        noise = -torch.log(-torch.log(u))
        indices = torch.tensor([self.mapping[i] for i in identities])
        pi = torch.softmax((self.alpha + noise) / self.temperature, dim=0)
        # Attacker ascent on detached defender errors; no extra image scoring pass.
        objective = (len(pi) * pi[indices] * errors.detach().cpu()).mean()
        gradient = torch.autograd.grad(objective, self.alpha)[0]
        with torch.no_grad():
            self.alpha.add_(self.learning_rate * gradient)
        if not torch.isfinite(self.alpha).all():
            raise FloatingPointError("Nonfinite class attribution")
        # Same Gumbel draw after ascent; policy is stop-gradient in defender update.
        pi = torch.softmax((self.alpha.detach() + noise) / self.temperature, dim=0)
        return (len(pi) * pi[indices]).to(errors.device)

    def expectation_weights(self):
        return (
            len(self.alpha) * torch.softmax(self.alpha.detach() / self.temperature, dim=0)
        ).tolist()


def make_ledger(rows, budget):
    if not isinstance(budget, int) or budget < 0:
        raise ValueError("Nonnegative integer B required")
    return AccessLedger({r["image_id"] for r in rows}, budget)
