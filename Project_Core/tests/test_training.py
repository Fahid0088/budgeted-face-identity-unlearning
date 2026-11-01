"""Synthetic/non-face software fixtures; never research training scores."""

import copy
import json
import random

import numpy as np
import pytest
import torch
from PIL import Image

from face_unlearning.artifacts import file_sha256
from face_unlearning.paths import CORE
from face_unlearning.reproducibility import seed_everything
from face_unlearning.training_data import (
    ManifestDataset,
    batch_indices,
    batches_per_epoch,
    preprocess_image,
)
from face_unlearning.training_eval import selection_key, validation_gate
from face_unlearning.training_state import (
    capture_rng,
    cpu_tree,
    load_checkpoint,
    restore_rng,
    save_checkpoint,
)


def spec():
    return json.loads((CORE / "configs/original_pilot_ce.json").read_text())["preprocessing"]


def test_deterministic_eval_train_flip_and_channel_normalization(tmp_path):
    config = spec()
    pixels = np.zeros((24, 18, 3), dtype=np.uint8)
    pixels[:, :9] = [255, 120, 0]
    path = tmp_path / "fixture.png"
    Image.fromarray(pixels).save(path)
    row = {
        "image_id": "synthetic_fixture",
        "identity": "x",
        "role": "train_candidate",
        "relative_path": path.name,
        "sha256": file_sha256(path),
    }
    train = ManifestDataset([row], tmp_path, {"x": 0}, config, training=True, seed=3)
    evaluation = ManifestDataset([row], tmp_path, {"x": 0}, config, training=False)
    first = evaluation[0][0]
    random.seed(99)
    torch.manual_seed(12)
    assert torch.equal(first, evaluation[0][0])
    assert first.shape == (3, 112, 112)
    assert first[2, 0, 0] == pytest.approx((0 - config["mean"][2]) / config["std"][2])
    variants = []
    for epoch in range(20):
        train.set_epoch(epoch)
        sample = train[0][0]
        variants.append(torch.equal(first, sample))
        assert torch.equal(sample, train[0][0])
    assert any(variants) and not all(variants)
    row["role"] = "test"
    with pytest.raises(ValueError, match="Held-out"):
        ManifestDataset([row], tmp_path, {"x": 0}, config, training=True)
    row["role"] = "train_candidate"
    path.write_bytes(b"changed fixture")
    with pytest.raises(ValueError, match="Changed"):
        ManifestDataset([row], tmp_path, {"x": 0}, config)


def test_explicit_geometry_and_sampler_resume_without_dropping_singleton():
    invalid = spec()
    invalid["geometry"] = "not_a_protocol"
    with pytest.raises(ValueError):
        preprocess_image(Image.new("RGB", (20, 20)), invalid)
    for size in (16, 17, 33, 1120):
        batches = [
            batch_indices(size, 16, 7, 2, cursor)[0]
            for cursor in range(batches_per_epoch(size, 16))
        ]
        flattened = [i for batch in batches for i in batch]
        assert sorted(flattened) == list(range(size))
        assert all(len(batch) >= 2 for batch in batches)
        for cursor, batch in enumerate(batches):
            assert batch_indices(size, 16, 7, 2, cursor)[0] == batch
        assert batch_indices(size, 16, 7, 3, 0)[0] != batches[0]


def test_cpu_checkpoint_rng_optimizer_scheduler_and_dropout_resume(tmp_path):
    torch.set_num_threads(2)
    seed_everything(9)
    x, y = torch.randn(5, 4), torch.tensor([0, 1, 0, 1, 0])
    model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Dropout(0.3), torch.nn.Linear(8, 2))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1, 0.95)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    config = {"seed": 9, "fixture": "synthetic MLP"}

    def step(m, o, s):
        o.zero_grad()
        loss = torch.nn.functional.cross_entropy(m(x), y)
        loss.backward()
        o.step()
        s.step()

    step(model, optimizer, scheduler)
    path = tmp_path / "fixture.pt"
    save_checkpoint(
        path,
        model,
        optimizer,
        scheduler,
        scaler,
        {"epoch": 0, "cursor": 1, "global_step": 1},
        config,
        "fixture_split",
        {},
    )
    step(model, optimizer, scheduler)
    step(model, optimizer, scheduler)
    expected = cpu_tree(model.state_dict())
    expected_optimizer = cpu_tree(optimizer.state_dict())
    expected_draws = (random.random(), np.random.rand(), torch.rand(2))
    fresh = copy.deepcopy(model)
    fresh_optimizer = torch.optim.SGD(fresh.parameters(), lr=0.1, momentum=0.9)
    fresh_scheduler = torch.optim.lr_scheduler.StepLR(fresh_optimizer, 1, 0.95)
    progress, _ = load_checkpoint(
        path, fresh, fresh_optimizer, fresh_scheduler, scaler, config, "fixture_split", "cpu"
    )
    assert progress["cursor"] == 1
    step(fresh, fresh_optimizer, fresh_scheduler)
    step(fresh, fresh_optimizer, fresh_scheduler)
    assert all(torch.equal(v, fresh.state_dict()[k]) for k, v in expected.items())
    for key, state in expected_optimizer["state"].items():
        assert torch.equal(
            state["momentum_buffer"], fresh_optimizer.state_dict()["state"][key]["momentum_buffer"]
        )
    actual_draws = (random.random(), np.random.rand(), torch.rand(2))
    assert expected_draws[:2] == actual_draws[:2] and torch.equal(
        expected_draws[2], actual_draws[2]
    )
    with pytest.raises(ValueError, match="config/split"):
        load_checkpoint(
            path,
            fresh,
            fresh_optimizer,
            fresh_scheduler,
            scaler,
            {**config, "seed": 10},
            "fixture_split",
            "cpu",
        )
    with pytest.raises(FileExistsError):
        save_checkpoint(
            path, model, optimizer, scheduler, scaler, progress, config, "fixture_split", {}
        )
    state = capture_rng()
    restore_rng(state)


def fake_result(rank=0.6, ap=0.4, low=0.3):
    return {
        "macro_rank1": rank,
        "macro_map": ap,
        "per_group": [
            {"group": "all", "rank1": rank, "map": ap},
            {"group": "high", "rank1": rank, "map": ap},
            {"group": "medium", "rank1": rank, "map": ap},
            {"group": "low", "rank1": rank, "map": low},
        ],
    }


def test_gate_rejects_low_count_floor_and_late_collapse():
    gate = json.loads((CORE / "configs/original_validation_gate.json").read_text())
    good = fake_result()
    history = [{"validation": good}] * 3
    assert validation_gate(good, history, gate, 10)["passed"]
    bad = fake_result(low=0.02)
    assert not validation_gate(bad, history, gate, 10)["passed"]
    assert selection_key(bad) < selection_key(good)
    assert not validation_gate(
        good,
        [{"validation": good}, {"validation": good}, {"validation": fake_result(ap=0.1)}],
        gate,
        10,
    )["passed"]


def test_test_split_stays_sealed_until_specific_frozen_original_checkpoint():
    from face_unlearning.evaluate_original import check_test_release
    from face_unlearning.training_state import config_hash

    config = json.loads((CORE / "configs/original_pilot_ce.json").read_text())
    release = {
        "frozen_before_test": True,
        "allowed_checkpoint_sha256": ["fixture_only"],
        "training_template_sha256": config_hash(
            {k: v for k, v in config.items() if k not in {"seed", "stage", "protocol_lock"}}
        ),
    }
    with pytest.raises(ValueError, match="Only original"):
        check_test_release(config, "fixture_only", release)
    config["stage"] = "original"
    check_test_release(config, "fixture_only", release)
    with pytest.raises(ValueError, match="not in frozen"):
        check_test_release(config, "unregistered_fixture", release)
    config["training"]["epochs"] += 1
    with pytest.raises(ValueError, match="differs"):
        check_test_release(config, "fixture_only", release)


def test_face_standardization_matches_primary_fixed_pixel_formula():
    config = json.loads((CORE / "configs/original_pilot_face.json").read_text())
    image = Image.new("RGB", (178, 218), (255, 127, 0))
    tensor = preprocess_image(image, config["preprocessing"])
    expected = torch.tensor([(255 - 127.5) / 128, (127 - 127.5) / 128, (0 - 127.5) / 128])
    assert tensor.shape == (3, 160, 160)
    assert torch.allclose(tensor[:, 30, 30], expected, atol=1e-6)


def test_eval_batchnorm_policy_preserves_statistics_but_trains_affine_and_head():
    from face_unlearning.model import CosFaceHead
    from face_unlearning.training_backend import configure_optimizer, train_step

    class SyntheticModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = torch.nn.Sequential(
                torch.nn.Flatten(), torch.nn.Linear(3 * 8 * 8, 4), torch.nn.BatchNorm1d(4)
            )
            self.projection = torch.nn.Identity()
            self.classifier = CosFaceHead(4, 2, scale=16, margin=0.2)

        def forward(self, images):
            return torch.nn.functional.normalize(self.backbone(images), dim=1)

    torch.manual_seed(5)
    config = json.loads((CORE / "configs/original_pilot_face.json").read_text())
    config["device"] = "cpu"
    config["training"].update(epochs=2, batch_size=4, amp=False, warmup_epochs=0)
    model = SyntheticModel()
    optimizer, scheduler, scaler = configure_optimizer(model, config, 4)
    before_mean = model.backbone[2].running_mean.clone()
    before_weight = model.classifier.weight.detach().clone()
    samples = [(torch.randn(3, 8, 8), i % 2, f"synthetic_{i}") for i in range(4)]
    stats = train_step(model, optimizer, scheduler, scaler, samples, list(range(4)), config)
    assert torch.equal(before_mean, model.backbone[2].running_mean)
    assert model.backbone[2].weight.grad is not None
    assert not torch.equal(before_weight, model.classifier.weight)
    assert stats["skipped_updates"] == 0
