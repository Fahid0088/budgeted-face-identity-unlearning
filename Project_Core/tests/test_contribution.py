"""SYNTHETIC FIXTURES ONLY. Phase5 margin, anchors, access, firewall and robust-view checks."""

import ast
import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from face_unlearning.budget import select_retained
from face_unlearning.contribution import (
    DEVELOPMENT_ORIGINAL_SHA256,
    ProxyDataset,
    allocation_audit,
    assert_development,
    augment_view,
    count_aware_margin,
    forget_objective,
    make_proxy_ledger,
    mean_preservation_loss,
    priority_weights,
    probe_scores,
    saturation_margin,
    select_anchor_subset,
    select_proxy,
)
from face_unlearning.losses import dispersion_loss
from face_unlearning.robust_eval import center_with, extended_metrics, extra_queries, scoped

CORE = Path(__file__).resolve().parents[1]


def simplex(n):
    """Regular simplex in n dimensions: every pair has cosine -1/(n-1)."""
    z = torch.eye(n) - torch.ones(n, n) / n
    return F.normalize(z, dim=1)


def rows(counts):
    table = []
    for group, (identities, images) in counts.items():
        for i in range(identities):
            for j in range(images):
                table.append(
                    {
                        "identity": f"{group}{i}",
                        "group": group,
                        "image_id": f"{group}{i}_{j}.jpg",
                        "role": "train_candidate",
                    }
                )
    return table


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_hard_dispersion_reaches_zero_when_margin_is_attainable(n):
    z = simplex(n).requires_grad_()
    labels = torch.zeros(n, dtype=torch.long)
    assert saturation_margin(n) > 0.2
    loss = dispersion_loss(z, labels, 0.2, True, [str(i) for i in range(n)])
    assert loss.item() == 0.0
    loss.backward()
    assert z.grad.abs().max().item() == 0.0


def test_six_images_sit_exactly_on_the_boundary():
    labels = torch.zeros(6, dtype=torch.long)
    loss = dispersion_loss(simplex(6), labels, 0.2, True, [str(i) for i in range(6)])
    assert saturation_margin(6) == pytest.approx(0.2)
    assert loss.item() == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("n,expected", [(7, 0.2 - 1 / 6), (8, 0.2 - 1 / 7), (16, 0.2 - 1 / 15)])
def test_hard_dispersion_keeps_a_floor_beyond_six_images(n, expected):
    labels = torch.zeros(n, dtype=torch.long)
    loss = dispersion_loss(simplex(n), labels, 0.2, True, [str(i) for i in range(n)])
    assert float(loss) == pytest.approx(expected, abs=1e-6)


def test_active_hinge_gradient_does_not_depend_on_the_margin():
    """Why every delta and m=1 gave identical Stage A endpoints: m only enters as a constant."""
    torch.manual_seed(0)
    base = F.normalize(torch.randn(1, 16), dim=1)
    z = F.normalize(base + 0.05 * torch.randn(8, 16), dim=1)
    labels = torch.zeros(8, dtype=torch.long)
    ids = [str(i) for i in range(8)]
    gradients = {}
    for margin in (0.2, 0.3, 1.0):
        leaf = z.clone().requires_grad_()
        dispersion_loss(leaf, labels, margin, True, ids).backward()
        gradients[margin] = leaf.grad
    assert gradients[0.2].abs().max() > 0
    assert torch.equal(gradients[0.2], gradients[0.3])
    assert torch.equal(gradients[0.2], gradients[1.0])


def load_analysis():
    path = Path(__file__).parents[1] / "scripts/analyze_phase5.py"
    spec = importlib.util.spec_from_file_location("analyze_phase5", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stage_f_row(request_id, arm, forgotten=0.1, retained=0.85, gamma=0.1):
    row = dict.fromkeys(
        (
            "centered_forgotten_map",
            "ext_forgotten_map",
            "ext_centered_forgotten_map",
            "centered_retained_map",
            "ext_retained_map",
            "ext_unseen_map",
            "retained_access",
            "proxy_access",
        ),
        0.0,
    )
    row.update(
        request_id=request_id,
        arm=arm,
        stage="F",
        gamma=gamma,
        forgotten_map=forgotten,
        forgotten_rank1=0.0,
        forgotten_compactness=0.0,
        retained_map=retained,
        run=f"{request_id}/{arm}",
    )
    return row


def test_stage_f_rule_applies_each_clause_and_needs_two_requests():
    stage_f = load_analysis().stage_f
    table = []
    for request_id in ("K1_high_01", "K1_medium_01", "K1_low_01"):
        table.append(stage_f_row(request_id, "no_repair", retained=0.84))
        table.append(stage_f_row(request_id, "uniform_B3R", retained=0.87))
    # Passes every clause on one request.
    table.append(stage_f_row("K1_high_01", "proxy_mse_P25", retained=0.865))
    # More than 0.01 below uniform.
    table.append(stage_f_row("K1_medium_01", "proxy_mse_P25", retained=0.859))
    # Forgets worse than no repair by more than the 0.05 tolerance.
    table.append(stage_f_row("K1_low_01", "proxy_mse_P25", forgotten=0.16, retained=0.87))
    # Both real B25 requests below pass, so it survives.
    table.append(stage_f_row("K1_high_01", "random_cover_B25", retained=0.861))
    table.append(stage_f_row("K1_medium_01", "random_cover_B25", retained=0.861))
    _, _, verdict = stage_f(table)
    assert verdict["requests_surviving"]["proxy_mse_P25"] == ["K1_high_01"]
    assert verdict["survives_rule"]["proxy_mse_P25"] is False
    assert verdict["survives_rule"]["random_cover_B25"] is True


def test_stage_f_gain_clause_rejects_arm_near_no_repair():
    stage_f = load_analysis().stage_f
    table = [
        stage_f_row("K1_high_01", "no_repair", retained=0.85),
        stage_f_row("K1_high_01", "uniform_B3R", retained=0.855),
        stage_f_row("K1_high_01", "proxy_mse_P25", retained=0.855),
        stage_f_row("K1_medium_01", "no_repair"),
        stage_f_row("K1_medium_01", "uniform_B3R"),
        stage_f_row("K1_low_01", "no_repair"),
        stage_f_row("K1_low_01", "uniform_B3R"),
    ]
    _, _, verdict = stage_f(table)
    assert verdict["requests_surviving"]["proxy_mse_P25"] == []


def test_phase6_sizing_matches_hand_computed_t_values():
    path = Path(__file__).parents[1] / "scripts"
    sys.path.insert(0, str(path))
    try:
        spec = importlib.util.spec_from_file_location("phase5_freeze_inputs", path / "phase5_freeze_inputs.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(path))
    # t(.95,7)=1.895, t(.8,7)=0.896: 2.791/sqrt(8)=0.987 <= 1. At n=7: 2.849/sqrt(7)=1.077 > 1.
    assert module.targets_needed(0.01, 0.01) == 8
    assert module.detectable(0.01, 8) == pytest.approx(0.00987, abs=1e-4)
    assert module.targets_needed(0.01, 0.0) is None


def contrast(request_id, count, matched=True, within=True, status="ok"):
    return {
        "request_id": request_id,
        "family": "random_cover",
        "anchor_count": count,
        "status": status,
        "matched_to_B297": matched,
        "within_margin": within,
    }


def test_h_b_decision_needs_match_and_margin_on_two_requests():
    decide = load_analysis().decide_b
    _, verdict = decide(
        [
            contrast("a", 10),
            contrast("b", 50),
            contrast("c", 10, matched=False),
            contrast("c", 25, within=False),
            contrast("c", 50, status="no feasible candidate", matched=False, within=False),
        ]
    )
    assert verdict["requests_passing"] == 2 and verdict["h_b_pass"] and not verdict["strong"]
    _, verdict = decide([contrast("a", 10), contrast("b", 25)])
    assert verdict["strong"]
    _, verdict = decide([contrast("a", 10), contrast("b", 99, matched=False)])
    assert not verdict["h_b_pass"]
    # Counts above 99 never rescue a request.
    _, verdict = decide([contrast("a", 198), contrast("b", 297)])
    assert verdict["requests_passing"] == 0


def proxy_cell(request_id, family, count, retained, forgotten=0.1, gamma=0.1):
    return {
        "request_id": request_id,
        "family": family,
        "anchor_count": count,
        "selected_gamma": gamma,
        "run": "run",
        "retained_map": retained,
        "ext_retained_map": retained,
        "forgotten_map": forgotten,
        "forgotten_rank1": 0.0,
        "forgotten_compactness": 0.1,
    }


def test_h_c_decision_compares_to_real_anchors_of_equal_count():
    decide = load_analysis().decide_c
    references = {k: {"retained_map": 0.80, "ext_retained_map": 0.70} for k in "abc"}
    selected = [
        proxy_cell("a", "random_cover", 25, 0.85),
        proxy_cell("a", "proxy_mse", 25, 0.845),  # passes
        proxy_cell("b", "random_cover", 25, 0.85),
        proxy_cell("b", "proxy_mse", 25, 0.83),  # too far below real anchors
        proxy_cell("c", "random_cover", 99, 0.85),
        proxy_cell("c", "proxy_mse", 25, 0.85),  # no real anchors at this count
    ]
    cells, verdict = decide(selected, references)
    assert [c["passes"] for c in cells] == [True, False, False]
    assert verdict["requests_passing"] == ["a"] and not verdict["passes_rule"]
    selected[3] = proxy_cell("b", "proxy_mse", 25, 0.85, forgotten=0.2)  # forgetting not matched
    _, verdict = decide(selected, references)
    assert verdict["requests_passing"] == ["a"]
    # A proxy within reach of real anchors still needs a real gain over no repair.
    references["a"]["retained_map"] = 0.84
    _, verdict = decide(selected, references)
    assert verdict["requests_passing"] == []


def test_saturation_margin_hand_values():
    assert saturation_margin(4) == pytest.approx(1 / 3)
    assert saturation_margin(6) == pytest.approx(0.2)
    with pytest.raises(ValueError):
        saturation_margin(1)


@pytest.mark.parametrize(
    "n,delta,expected",
    [
        (4, 0.05, 1 / 3 + 0.05),
        (8, 0.05, 0.2),
        (16, 0.05, 0.2),
        (8, 0.10, 1 / 7 + 0.10),
        (16, 0.10, 0.2),
        (16, 0.20, 1 / 15 + 0.20),
    ],
)
def test_count_aware_margin_hand_values(n, delta, expected):
    assert count_aware_margin(n, 0.2, delta) == pytest.approx(expected)


def test_count_aware_never_saturates_at_the_simplex():
    z = simplex(4).requires_grad_()
    labels = torch.zeros(4, dtype=torch.long)
    rule = {"kind": "count_aware", "m0": 0.2, "delta": 0.05}
    loss = forget_objective(z, labels, list("abcd"), rule)
    assert float(loss) == pytest.approx(0.05, abs=1e-6)
    loss.backward()
    assert float(z.grad.abs().max()) > 0


def test_base_rule_is_exactly_the_phase3_loss():
    z = torch.randn(6, 16, generator=torch.Generator().manual_seed(1))
    labels = torch.tensor([0, 0, 0, 1, 1, 1])
    ids = list("abcdef")
    assert float(forget_objective(z, labels, ids, {"kind": "base", "m0": 0.2})) == float(
        dispersion_loss(z, labels, 0.2, True, ids)
    )
    assert float(forget_objective(z, labels, ids, {"kind": "fixed", "m": 1.0})) == float(
        dispersion_loss(z, labels, 1.0, True, ids)
    )


def test_count_aware_equals_base_when_the_margin_is_unchanged():
    z = torch.randn(16, 32, generator=torch.Generator().manual_seed(2))
    labels = torch.zeros(16, dtype=torch.long)
    ids = [str(i) for i in range(16)]
    rule = {"kind": "count_aware", "m0": 0.2, "delta": 0.05}
    assert float(forget_objective(z, labels, ids, rule)) == pytest.approx(
        float(dispersion_loss(z, labels, 0.2, True, ids))
    )


def test_count_aware_uses_each_identity_count():
    z = F.normalize(torch.randn(6, 8, generator=torch.Generator().manual_seed(3)), dim=1)
    labels = torch.tensor([0, 0, 0, 0, 1, 1])
    ids = list("abcdef")
    rule = {"kind": "count_aware", "m0": 0.2, "delta": 0.05}
    s = z @ z.T
    s.fill_diagonal_(float("-inf"))
    expected = []
    for i in range(6):
        same = labels == labels[i]
        n = int(same.sum())
        expected.append(F.relu(count_aware_margin(n, 0.2, 0.05) + s[i][same].max()))
    assert float(forget_objective(z, labels, ids, rule)) == pytest.approx(
        float(torch.stack(expected).mean()), abs=1e-6
    )
    with pytest.raises(ValueError):
        forget_objective(z, labels, list("aacdef"), rule)


def test_mean_preservation_hand_value_and_shift_blindness():
    current = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    original = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    # Swapping images leaves the batch mean unchanged, so only the shared direction is constrained.
    assert float(mean_preservation_loss(current, original)) == pytest.approx(0.0)
    moved = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    assert float(mean_preservation_loss(moved, original)) == pytest.approx(0.5)


def test_anchor_subset_budget_coverage_and_nesting():
    table = rows({"high": (5, 16), "medium": (3, 8), "low": (2, 4)})
    small = select_anchor_subset(table, 3, 11)
    large = select_anchor_subset(table, 6, 11)
    assert sum(map(len, small["selected"].values())) == 3
    assert all(len(v) == 1 for v in large["selected"].values())
    for identity, images in small["selected"].items():
        assert large["selected"][identity] == images
    assert select_anchor_subset(table, 3, 11) == small
    with pytest.raises(ValueError):
        select_anchor_subset(table, 11, 11)
    with pytest.raises(ValueError):
        select_anchor_subset([{**table[0], "role": "validation"}], 1, 11)


def test_stratified_anchor_quota_follows_group_sizes():
    table = rows({"high": (50, 16), "medium": (30, 8), "low": (20, 4)})
    chosen = select_anchor_subset(table, 25, 5, "stratified_cover")["selected"]
    counts = {g: sum(i.startswith(g) for i in chosen) for g in ("high", "medium", "low")}
    assert counts == {"high": 13, "medium": 7, "low": 5} or counts == {
        "high": 12,
        "medium": 8,
        "low": 5,
    }
    assert sum(counts.values()) == 25


def test_proxy_selection_is_nested_and_ledger_is_strict(tmp_path):
    pool = [
        {"image_id": f"p{i}.jpg", "identity": f"o{i}", "role": "proxy", "relative_path": f"p{i}.jpg",
         "sha256": "x"}
        for i in range(20)
    ]  # fmt: skip
    small, large = select_proxy(pool, 5, 7), select_proxy(pool, 10, 7)
    assert [r["image_id"] for r in large[:5]] == [r["image_id"] for r in small]
    ledger = make_proxy_ledger(pool, 5)
    ledger.record([r["image_id"] for r in small], "probe")
    with pytest.raises(ValueError):
        ledger.record(["p999.jpg"], "probe")
    other = next(r for r in pool if r not in small)
    with pytest.raises(ValueError):
        ledger.record([other["image_id"]], "probe")
    with pytest.raises(ValueError):
        ProxyDataset([{**pool[0], "role": "train_candidate"}], make_proxy_ledger(pool, 5), tmp_path, {})


@pytest.mark.parametrize(
    "request_fields,sha,entry",
    [
        ({"k": 1, "repetition": 2}, DEVELOPMENT_ORIGINAL_SHA256, {"stage": "A"}),
        ({"k": 5, "repetition": 0}, DEVELOPMENT_ORIGINAL_SHA256, {"stage": "A"}),
        ({"k": 1, "repetition": 0}, "seed123", {"stage": "A"}),
        ({"k": 1, "repetition": 0}, "rot", {"stage": "B", "rotated_seed42_control": True}),
    ],
)
def test_firewall_rejects_reserved_cells(request_fields, sha, entry):
    with pytest.raises(ValueError):
        assert_development(request_fields, sha, entry)


def test_firewall_allows_development_and_stage_e():
    assert_development({"k": 1, "repetition": 1}, DEVELOPMENT_ORIGINAL_SHA256, {"stage": "A"})
    assert_development(
        {"k": 1, "repetition": 0}, "rot1", {"stage": "E", "rotated_seed42_control": True}
    )


def test_probe_scores_clamp_but_keep_signed_values():
    scored = probe_scores({"a": 1.0, "b": 2.0}, {"a": 1.5, "b": 1.0}, {"a": 0.1, "b": 0.2},
                          {"a": -0.3, "b": 0.3}, {"a": 0.2, "b": -0.2})  # fmt: skip
    assert scored["a"]["ce"] == pytest.approx(0.5) and scored["a"]["ce_clamped_zero"] is False
    assert scored["b"]["ce"] == 0.0 and scored["b"]["ce_signed"] == pytest.approx(-1.0)
    assert scored["b"]["ce_clamped_zero"] is True
    assert scored["a"]["head_cosine"] == 0.0 and scored["a"]["head_cosine_signed"] == -0.3


def test_priority_divides_by_sqrt_count_and_audit_matches_selection():
    pools = {"low": [f"l{i}" for i in range(4)], "high": [f"h{i}" for i in range(16)]}
    scores = {"low": 1.0, "high": 1.0}
    weights = priority_weights(scores, pools, "damage_count", epsilon=0.0)
    assert weights["low"] == pytest.approx(0.5) and weights["high"] == pytest.approx(0.25)
    assert weights["low"] / weights["high"] == pytest.approx(2.0)
    selection = select_retained(pools, 8, scores, method="damage_count", seed=1, epsilon=1e-6)
    audit = allocation_audit(
        pools, selection["probes"], priority_weights(scores, pools, "damage_count"),
        selection["selected"], 8,
    )  # fmt: skip
    by_id = {r["identity"]: r for r in audit}
    assert by_id["low"]["cap"] == 3 and by_id["high"]["cap"] == 15
    assert sum(r["extra_slots"] for r in audit) == 6
    assert sum(r["first_pass_quota"] for r in audit) == pytest.approx(6)
    assert by_id["low"]["first_pass_quota"] == pytest.approx(4)
    assert by_id["low"]["saturated"] is True


def test_probes_do_not_depend_on_scores_or_method():
    pools = {f"i{k}": [f"i{k}_{j}" for j in range(8)] for k in range(10)}
    scores = {k: float(i) for i, k in enumerate(pools)}
    base = select_retained(pools, 30, {}, method="uniform", seed=9)["probes"]
    for method in ("damage_count", "damage_only", "shuffled_damage"):
        assert select_retained(pools, 30, scores, method=method, seed=9)["probes"] == base


def test_augmentation_is_keyed_and_bounded():
    tensor = torch.zeros(3, 16, 16)
    spec = {"mean": [0.5] * 3, "std": [0.5] * 3}
    first = augment_view(tensor, spec, 1, 2, "a")
    assert torch.equal(first, augment_view(tensor, spec, 1, 2, "a"))
    assert first.shape == tensor.shape
    assert float(first.max()) <= 1.0 + 1e-6 and float(first.min()) >= -1.0 - 1e-6
    varied = torch.rand(3, 16, 16, generator=torch.Generator().manual_seed(0))
    assert not torch.equal(
        augment_view(varied, spec, 1, 2, "a"), augment_view(varied, spec, 1, 3, "a")
    )


def test_centering_hand_case_reverses_a_false_suppression():
    # Identity A's two images only look far apart next to a large shared component.
    shared = torch.tensor([5.0, 0.0, 0.0])
    z = torch.stack(
        [
            shared + torch.tensor([0.0, 1.0, 0.0]),
            shared + torch.tensor([0.0, 1.0, 0.1]),
            shared + torch.tensor([0.0, -1.0, 0.0]),
            shared + torch.tensor([0.0, -1.0, 0.1]),
        ]
    )
    centered = center_with(z)[0]
    assert float(centered.mean(0).norm()) < 0.2
    assert float((centered[0] * centered[1]).sum()) > 0.9
    assert float((centered[0] * centered[2]).sum()) < -0.9
    z_query = center_with(z, z[:1])[1]
    assert torch.allclose(z_query[0], centered[0], atol=1e-6)


def test_extra_queries_drop_candidates_trained_at_the_active_count():
    table = [
        {"identity": "t", "extra_source": "beyond_24", "candidate_index": "", "image_id": "a"},
        {"identity": "t", "extra_source": "unused_candidate", "candidate_index": "5", "image_id": "b"},
        {"identity": "t", "extra_source": "unused_candidate", "candidate_index": "12", "image_id": "c"},
        {"identity": "o", "extra_source": "beyond_24", "candidate_index": "", "image_id": "d"},
    ]  # fmt: skip
    assert {r["image_id"] for r in extra_queries(table, "t", 4)} == {"a", "b", "c"}
    assert {r["image_id"] for r in extra_queries(table, "t", 8)} == {"a", "c"}
    assert {r["image_id"] for r in extra_queries(table, "t", 16)} == {"a"}


def test_extended_metrics_hand_case(tmp_path):
    base = [{"image_id": f"b{i}", "identity": ident} for i, ident in enumerate("ttrr")]
    z = F.normalize(torch.tensor([[1.0, 0.0], [1.0, 0.05], [0.0, 1.0], [0.05, 1.0]]), dim=1)
    distractors = [{"image_id": "d0", "identity": "x"}, {"image_id": "d1", "identity": "y"}]
    z_d = F.normalize(torch.tensor([[-1.0, 0.0], [0.0, -1.0]]), dim=1)
    unseen = [{"image_id": f"u{i}", "identity": ident} for i, ident in enumerate("aabb")]
    extra = [{"image_id": "e0", "identity": "t"}]
    z_e = F.normalize(torch.tensor([[1.0, 0.01]]), dim=1)
    result = extended_metrics(
        z, base, z_d, distractors, z, unseen, z_e, extra, {"t"}, {"r": "high", "t": "low"},
        tmp_path / "ext",
    )  # fmt: skip
    assert result["gallery_size"] == 7
    assert result["forgotten_queries"] == 3 and result["retained_queries"] == 2
    assert result["raw"]["forgotten"]["map"] == pytest.approx(1.0)
    assert result["raw"]["retained"]["map"] == pytest.approx(1.0)
    assert result["raw"]["unseen_utility"]["map"] == pytest.approx(1.0)
    assert (tmp_path / "ext/extended_metrics.json").exists()
    assert json.loads((tmp_path / "ext/extended_metrics.json").read_text())["gallery_size"] == 7


def test_scoped_group_summary():
    table = [
        {"identity": "t", "rank1": 0.0, "map": 0.1},
        {"identity": "a", "rank1": 1.0, "map": 0.9},
        {"identity": "b", "rank1": 0.0, "map": 0.5},
    ]
    result = scoped(table, {"t"}, {"t": "low", "a": "high", "b": "low"})
    assert result["forgotten"]["map"] == pytest.approx(0.1)
    assert result["retained"]["map"] == pytest.approx(0.7)
    assert result["retained_low"]["identities"] == 1


def test_contribution_code_never_names_test_manifests():
    for name in ("train_contribution.py", "robust_eval.py", "contribution.py"):
        source = (CORE / "src/face_unlearning" / name).read_text(encoding="utf-8")
        ast.parse(source)
        for forbidden in ("test.csv", "test_gallery", "test_queries", "SEALED", "test_distractors"):
            assert forbidden not in source, (name, forbidden)
