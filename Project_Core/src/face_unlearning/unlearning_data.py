"""Deterministic distinct-image positive batches and lazy CPU pixel caches."""

import random
import time
from collections import Counter, defaultdict

import torch

from .data_protocol import derived_seed
from .training_data import ManifestDataset


class CachedDataset(ManifestDataset):
    """Cache deterministic preprocessing only; flip is applied to a new tensor per access."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.training:
            raise ValueError("Use deterministic cache with explicit step-keyed augmentation")
        self.cache = {}
        self.decode_seconds = 0.0
        self.exposures = 0

    def __getitem__(self, index):
        self.exposures += 1
        if index not in self.cache:
            start = time.perf_counter()
            self.cache[index] = super().__getitem__(index)
            self.decode_seconds += time.perf_counter() - start
        return self.cache[index]

    def profile(self):
        return {
            "decoded_unique_images": len(self.cache),
            "decoded_image_ids": sorted(self.rows[i]["image_id"] for i in self.cache),
            "tensor_accesses": self.exposures,
            "cpu_cache_bytes": sum(s[0].numel() * s[0].element_size() for s in self.cache.values()),
            "decode_preprocessing_seconds": self.decode_seconds,
            "manifest_verified_images": len(self.rows),
        }


def positive_indices(rows, batch_size, seed, step):
    """Allocate at least two distinct originals to each represented identity, no replacement."""
    pools = defaultdict(list)
    for index, row in enumerate(rows):
        pools[str(row["identity"])].append(index)
    if batch_size < 2 or any(len(p) < 2 for p in pools.values()):
        raise ValueError("Positive sampler requires >=2 images per identity and batch")
    rng = random.Random(derived_seed(seed, f"forget_batch:{step}"))
    identities = sorted(pools)
    rng.shuffle(identities)
    identities = identities[: batch_size // 2]
    for identity in identities:
        rng.shuffle(pools[identity])
    selected = [i for identity in identities for i in pools[identity][:2]]
    remaining = [i for identity in identities for i in pools[identity][2:]]
    rng.shuffle(remaining)
    selected.extend(remaining[: batch_size - len(selected)])
    rng.shuffle(selected)
    ids = [rows[i]["image_id"] for i in selected]
    if len(set(ids)) != len(ids):
        raise ValueError("Repeated originals cannot be counted as distinct positives")
    return selected


def random_indices(rows, batch_size, seed, step):
    rng = random.Random(derived_seed(seed, f"retain_batch:{step}"))
    return rng.sample(range(len(rows)), min(len(rows), batch_size))


def augmented_batch(dataset, indices, seed, step, device):
    tensors, labels, ids, views = [], [], [], []
    for index in indices:
        tensor, label, image_id = dataset[index]
        flip = derived_seed(seed, f"unlearning_flip:{step}:{image_id}") / 2**64 < 0.5
        tensors.append(tensor.flip(-1) if flip else tensor)
        labels.append(label)
        ids.append(image_id)
        views.append(f"{image_id}:step{step}:flip{int(flip)}")
    return (
        torch.stack(tensors).to(device),
        torch.tensor(labels, device=device, dtype=torch.long),
        ids,
        views,
    )


def composition(rows, indices):
    counts = Counter(rows[i]["identity"] for i in indices)
    return {
        "identity_counts": dict(counts),
        "distinct_images": len(indices),
        "augmented_views": len(indices),
        "valid_anchors": sum(n for n in counts.values() if n > 1),
        "directed_positive_pairs": sum(n * (n - 1) for n in counts.values()),
    }
