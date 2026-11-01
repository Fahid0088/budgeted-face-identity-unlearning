"""Manifest-backed datasets with stateless train flips and reproducible epoch order."""

import hashlib
import math
import random
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from .artifacts import file_sha256
from .data_protocol import derived_seed, read_csv


def preprocess_image(image, spec, flip=False):
    image = ImageOps.exif_transpose(image).convert("RGB")
    if spec["geometry"] != "center_square_then_resize" or spec["interpolation"] != "bilinear":
        raise ValueError("Unimplemented image geometry/interpolation; do not silently adapt")
    side = min(image.size)
    image = TF.center_crop(image, [side, side])
    image = TF.resize(
        image, [spec["image_size"]] * 2, InterpolationMode.BILINEAR, antialias=spec["antialias"]
    )
    if flip:
        image = TF.hflip(image)
    tensor = TF.pil_to_tensor(image).float() / 255.0
    return TF.normalize(tensor, spec["mean"], spec["std"])


class ManifestDataset(Dataset):
    def __init__(
        self,
        rows,
        image_root,
        identity_to_label,
        preprocessing,
        training=False,
        seed=42,
        verify=True,
    ):
        self.rows = list(rows)
        self.root = Path(image_root).resolve(strict=True)
        self.mapping, self.preprocessing = identity_to_label, preprocessing
        self.training, self.seed, self.epoch = training, seed, 0
        if not self.rows or len({r["image_id"] for r in self.rows}) != len(self.rows):
            raise ValueError("Dataset needs unique nonempty manifest rows")
        self.paths = []
        for row in self.rows:
            path = (self.root / row["relative_path"]).resolve(strict=True)
            if not path.is_relative_to(self.root) or row["identity"] not in self.mapping:
                raise ValueError("Unsafe path or unknown identity")
            if training and row["role"] != "train_candidate":
                raise ValueError("Held-out data cannot enter the training dataset")
            if verify and file_sha256(path) != row["sha256"]:
                raise ValueError(f"Changed image bytes: {row['image_id']}")
            self.paths.append(path)

    def __len__(self):
        return len(self.rows)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __getitem__(self, index):
        row = self.rows[index]
        fraction = derived_seed(self.seed, f"train_flip:{self.epoch}:{row['image_id']}") / 2**64
        flip = self.training and fraction < self.preprocessing["train_horizontal_flip"]
        with Image.open(self.paths[index]) as image:
            tensor = preprocess_image(image, self.preprocessing, flip)
        return tensor, self.mapping[row["identity"]], row["image_id"]


def identity_mapping(bundle):
    identities = sorted(r["identity"] for r in read_csv(Path(bundle) / "groups.csv"))
    return {identity: index for index, identity in enumerate(identities)}


def epoch_order(size, seed, epoch):
    indices = list(range(size))
    random.Random(derived_seed(seed, f"train_permutation:{epoch}")).shuffle(indices)
    return indices


def batch_indices(size, batch_size, seed, epoch, cursor):
    if size < 2 or batch_size < 2:
        raise ValueError("Training BN needs at least two examples per batch")
    order = epoch_order(size, seed, epoch)
    batches = [order[i : i + batch_size] for i in range(0, size, batch_size)]
    if len(batches[-1]) == 1:
        batches[-2].extend(batches.pop())
    if not 0 <= cursor < len(batches):
        raise ValueError("Sampler cursor outside epoch")
    return batches[cursor], len(batches)


def load_batch(dataset, indices, device):
    samples = [dataset[i] for i in indices]
    images = torch.stack([s[0] for s in samples]).to(device)
    labels = torch.tensor([s[1] for s in samples], dtype=torch.long, device=device)
    return images, labels, [s[2] for s in samples]


def batches_per_epoch(size, batch_size):
    count = math.ceil(size / batch_size)
    return count - 1 if size % batch_size == 1 else count


def image_ids_hash(rows):
    return hashlib.sha256("\n".join(r["image_id"] for r in rows).encode()).hexdigest()
