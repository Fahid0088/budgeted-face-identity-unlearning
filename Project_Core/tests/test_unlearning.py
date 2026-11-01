"""Hand-derived loss/gradient and deterministic batching tests; software evidence only."""

import math

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from face_unlearning.losses import dispersion_loss
from face_unlearning.model import CosFaceHead
from face_unlearning.unlearn_base import method_loss
from face_unlearning.unlearning_data import composition, positive_indices


@pytest.mark.parametrize("hard", [False, True])
def test_orthogonal_gradient_matches_hand_derivative(hard):
    # Both directed pairs average to cos(x,y)+m. At e1,e2, gradients are e2,e1.
    z = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], requires_grad=True)
    loss = dispersion_loss(z, torch.tensor([0, 0, 1]), hard=hard)
    assert loss.item() == pytest.approx(0.2)
    loss.backward()
    torch.testing.assert_close(z.grad, torch.tensor([[0.0, 1.0], [1.0, 0.0], [0.0, 0.0]]))


@pytest.mark.parametrize("hard", [False, True])
def test_nontrivial_gradient_matches_independent_numpy_calculus(hard):
    angles = np.array([0.0, 0.45, 1.3])
    raw = np.stack([np.cos(angles), np.sin(angles)], axis=1) * np.array([2.0, 3.0, 4.0])[:, None]
    z = torch.tensor(raw, dtype=torch.float32, requires_grad=True)
    unit = raw / np.linalg.norm(raw, axis=1)[:, None]
    expected, derivative = 0.0, np.zeros_like(raw)
    for i in range(3):
        positives = [j for j in range(3) if j != i]
        if hard:
            positives = [max(positives, key=lambda j: unit[i] @ unit[j])]
        for j in positives:
            cosine = unit[i] @ unit[j]
            if 0.2 + cosine > 0:
                factor = 1 / (3 * len(positives))
                expected += factor * (0.2 + cosine)
                derivative[i] += factor * (unit[j] - cosine * unit[i]) / np.linalg.norm(raw[i])
                derivative[j] += factor * (unit[i] - cosine * unit[j]) / np.linalg.norm(raw[j])
    value = dispersion_loss(z, torch.zeros(3, dtype=torch.long), hard=hard)
    assert value.item() == pytest.approx(expected, abs=2e-7)
    value.backward()
    np.testing.assert_allclose(z.grad.numpy(), derivative, atol=1e-7, rtol=2e-6)


def test_duplicate_views_do_not_become_positive_images():
    z = torch.tensor([[1.0, 0.0], [0.0, 1.0]], requires_grad=True)
    value = dispersion_loss(z, torch.tensor([0, 0]), image_ids=["same", "same"])
    value.backward()
    assert value.item() == 0
    assert torch.equal(z.grad, torch.zeros_like(z))
    with pytest.raises(ValueError, match="conflicting"):
        dispersion_loss(z, torch.tensor([0, 1]), image_ids=["same", "same"])


def test_positive_sampler_is_distinct_deterministic_and_has_no_singletons():
    rows = [
        {"identity": str(identity), "image_id": f"{identity}_{i}"}
        for identity, n in enumerate([16, 8, 4, 4, 8])
        for i in range(n)
    ]
    for batch in [2, 3, 4, 16, 32, 100]:
        selected = positive_indices(rows, batch, 43001, 4)
        assert selected == positive_indices(rows, batch, 43001, 4)
        assert len(selected) == len(set(selected)) <= batch
        info = composition(rows, selected)
        assert min(info["identity_counts"].values()) >= 2
        assert info["valid_anchors"] == info["distinct_images"]
    assert positive_indices(rows, 32, 43001, 4) != positive_indices(rows, 32, 43001, 5)
    low = rows[24:28]
    assert len(positive_indices(low, 32, 43001, 1)) == 4
    assert composition(low, range(4))["directed_positive_pairs"] == 12


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(2, 2, bias=False)
        self.classifier = CosFaceHead(2, 3, scale=4, margin=0.2)

    def forward(self, x):
        return F.normalize(self.encoder(x), dim=1)


def test_ga_and_rl_are_source_cosface_objectives_not_inference_ce():
    torch.manual_seed(7)
    model = Toy()
    x = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    labels = torch.tensor([0, 1])
    ce = F.cross_entropy(model.classifier(model(x), labels), labels)
    loss, _ = method_loss(model, "GA", x, labels, ["a", "b"], 0.2)
    torch.testing.assert_close(loss, -ce)
    g = torch.autograd.grad(loss, model.encoder.weight, retain_graph=True)[0]
    torch.testing.assert_close(g, -torch.autograd.grad(ce, model.encoder.weight)[0])
    random_labels = torch.tensor([2, 1])  # Uniform RL includes a true label; do not force it away.
    loss, _ = method_loss(model, "RL", x, labels, ["a", "b"], 0.2, random_labels, (x, labels), 1.0)
    expected = F.cross_entropy(model.classifier(model(x), random_labels), random_labels) + ce
    torch.testing.assert_close(loss, expected)
    assert math.isfinite(float(loss.detach()))
