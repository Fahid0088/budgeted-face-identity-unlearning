"""Write the explicit Phase5 stage plans. Arms and caps come from phase05_run_plan.json."""

import json

from face_unlearning.paths import ROOT

CONFIG = "Project_Core/configs/contribution_main.json"
BASE = {"kind": "base", "m0": 0.2}
A_STEPS = [20, 25, 30, 35, 40, 50, 100, 250, 500]
GAMMAS = (0.01, 0.1, 1.0)
LADDER = (10, 25, 50, 99)


def aware(delta):
    return {"kind": "count_aware", "m0": 0.2, "delta": delta}


def plan(name, cap, wall, entries):
    return {
        "name": name,
        "config": CONFIG,
        "run_cap": cap,
        "wall_budget_seconds": wall,
        "disk_reserve_gib": 5,
        "entries": entries,
    }


def stage_a():
    entries = []

    def add(request, arm, margin, aug=False):
        entries.append(
            {
                "stage": "A",
                "arm": arm,
                "request_id": request,
                "protocol": "no_pilot",
                "margin": margin,
                "forget_aug": aug,
                "anchors": {"source": "none"},
                "gamma": 0.0,
                "evaluate_steps": A_STEPS,
            }
        )

    for request in ("K1_low_00", "K1_low_01", "K1_medium_00", "K1_high_00"):
        add(request, "base", BASE)
    for request in ("K1_low_00", "K1_low_01"):
        add(request, "delta_0.05", aware(0.05))
        add(request, "delta_0.10", aware(0.10))
        add(request, "delta_0.20", aware(0.20))
        add(request, "fixed_m1", {"kind": "fixed", "m": 1.0})
        add(request, "aug_base", BASE, True)
    add("K1_medium_00", "delta_0.10", aware(0.10))
    add("K1_medium_00", "delta_0.20", aware(0.20))
    add("K1_medium_00", "fixed_m1", {"kind": "fixed", "m": 1.0})
    add("K1_high_00", "delta_0.20", aware(0.20))
    return plan("stage_a", 20, 3600, entries)


def anchored(stage, request, arm, anchors, gamma):
    return {
        "stage": stage,
        "arm": arm,
        "request_id": request,
        "protocol": "shared_pilot",
        "margin": BASE,
        "anchors": anchors,
        "gamma": gamma,
    }


def ladder_entries(request, selector="random_cover", budgets=LADDER):
    return [
        anchored(
            "B", request, f"{selector}_B{budget}",
            {"source": "retained", "selector": selector, "budget": budget, "loss": "mse"}, gamma,
        )
        for budget in budgets
        for gamma in GAMMAS
    ]


def uniform_entry(request, multiple, gamma):
    return anchored(
        "B", request, f"uniform_B{multiple}R",
        {"source": "retained", "selector": "uniform", "budget_multiple": multiple, "loss": "mse"},
        gamma,
    )  # fmt: skip


def stage_b_medium():
    entries = ladder_entries("K1_medium_00")
    entries += [uniform_entry("K1_medium_00", m, 0.01) for m in (2, 3)]
    entries += ladder_entries("K1_medium_00", "stratified_cover", (25, 50))
    return plan("stage_b_medium", 20, 7200, entries)


def stage_b_others():
    entries = ladder_entries("K1_high_00") + [uniform_entry("K1_high_00", 3, 0.01)]
    entries += ladder_entries("K1_low_00")
    return plan("stage_b_others", 25, 7200, entries)


def proxy_entries(request, loss, sizes):
    return [
        anchored(
            "C", request, f"proxy_{loss}_P{size}",
            {"source": "proxy", "budget": size, "loss": loss}, gamma,
        )
        for size in sizes
        for gamma in GAMMAS
    ]


def retained_mean_entries(request, sizes):
    return [
        anchored(
            "C", request, f"retained_mean_B{size}",
            {"source": "retained", "selector": "random_cover", "budget": size, "loss": "mean"},
            gamma,
        )
        for size in sizes
        for gamma in GAMMAS
    ]


def stage_c():
    entries = proxy_entries("K1_medium_00", "mse", (10, 25, 99))
    entries += proxy_entries("K1_medium_00", "mean", (25, 99))
    entries += retained_mean_entries("K1_medium_00", (25, 99))
    for request in ("K1_high_00", "K1_low_00"):
        entries += proxy_entries(request, "mse", (25, 99))
        entries += proxy_entries(request, "mean", (25,))
    return plan("stage_c", 40, 14400, entries)


D_GAMMA = {"K1_high_00": 1.0, "K1_medium_00": 0.1, "K1_low_00": 0.01, "K1_medium_01": 0.1}


def scored_entry(request, selector, multiple):
    return anchored(
        "D", request, f"{selector}_B{multiple}R",
        {"source": "retained", "selector": selector, "budget_multiple": multiple, "loss": "mse"},
        D_GAMMA[request],
    )  # fmt: skip


def stage_d():
    entries = []
    cells = {"K1_medium_00": (2, 3), "K1_low_00": (3,), "K1_high_00": (3,), "K1_medium_01": (3,)}
    for request, multiples in cells.items():
        for multiple in multiples:
            for selector in ("damage_count", "damage_only", "shuffled_damage"):
                entries.append(scored_entry(request, selector, multiple))
    for request in cells:
        for selector in ("score_probe_drift", "score_head_cosine", "score_probe_target_cosine"):
            entries.append(scored_entry(request, selector, 3))
    entries.append(anchored("D", "K1_medium_01", "no_repair", {"source": "none"}, 0.0))
    for selector in ("uniform", "random", "count_only", "lu_weighted"):
        entries.append(scored_entry("K1_medium_01", selector, 3))
    return plan("stage_d", 40, 14400, entries)


# Stage F carries each arm's gamma from the _00 request of the same stratum to its _01 request.
F_REQUESTS = {"high": "K1_high_01", "medium": "K1_medium_01", "low": "K1_low_01"}
F_GAMMA = {
    "proxy_mse_P25": {"high": 1.0, "medium": 1.0, "low": 0.01},
    "random_cover_B25": {"high": 1.0, "medium": 0.1, "low": 0.01},
    "uniform_B3R": {"high": 1.0, "medium": 0.1, "low": 0.01},
    "lu_weighted_B3R": {"high": 1.0, "medium": 0.1, "low": 0.01},
}
F_AUG_GAMMAS = (0.01, 0.1, 1.0)


def stage_f():
    entries = []

    def add(stratum, arm, anchors, protocol="shared_pilot", **extra):
        gamma = F_GAMMA[arm][stratum] if arm in F_GAMMA else extra.pop("gamma")
        entries.append(
            {**anchored("F", F_REQUESTS[stratum], arm, anchors, gamma), "protocol": protocol, **extra}
        )

    uniform = {"source": "retained", "selector": "uniform", "budget_multiple": 3, "loss": "mse"}
    for stratum in F_REQUESTS:
        add(stratum, "proxy_mse_P25", {"source": "proxy", "budget": 25, "loss": "mse"})
        add(
            stratum, "random_cover_B25",
            {"source": "retained", "selector": "random_cover", "budget": 25, "loss": "mse"},
        )
        # K1_medium_01 already has no repair, uniform and Lu-inspired from Stage D at the same gamma.
        if stratum != "medium":
            add(stratum, "no_repair", {"source": "none"}, gamma=0.0)
            add(stratum, "uniform_B3R", uniform)
            add(
                stratum, "lu_weighted_B3R",
                {**uniform, "selector": "lu_weighted"},
            )
        add(
            stratum, "uniform_B3R_no_pilot", uniform, protocol="no_pilot",
            gamma=F_GAMMA["uniform_B3R"][stratum],
        )
    # Exploratory, post hoc: augmentation came from Stage A results, so these arms cannot pass a gate.
    for request in ("K1_low_00", "K1_low_01"):
        for gamma in F_AUG_GAMMAS:
            entries.append(
                {
                    **anchored(
                        "F", request, "exploratory_aug_proxy_P25",
                        {"source": "proxy", "budget": 25, "loss": "mse"}, gamma,
                    ),
                    "protocol": "no_pilot",
                    "forget_aug": True,
                }
            )
    return plan("stage_f", 25, 10800, entries)


def main():
    plans = {
        "phase5_stage_a.json": stage_a(),
        "phase5_stage_b_medium.json": stage_b_medium(),
        "phase5_stage_b_others.json": stage_b_others(),
        "phase5_stage_c.json": stage_c(),
        "phase5_stage_d.json": stage_d(),
        "phase5_stage_f.json": stage_f(),
    }
    for name, value in plans.items():
        path = ROOT / "Project_Core/configs" / name
        path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
        print(name, len(value["entries"]))


if __name__ == "__main__":
    main()
