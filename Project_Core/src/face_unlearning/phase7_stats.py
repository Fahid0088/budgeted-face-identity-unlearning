"""Phase 7 statistics over paired per-cell differences (unit: target identity on one original model).

`boot_bound` reproduces the frozen Phase 6 statistic exactly (percentile bootstrap over cells, seed 60606,
10,000 resamples) when called with its defaults. The other functions are the Phase 7 sensitivity analyses
declared in Project_Guides/phase07_analysis_plan.json.
"""

import itertools

import numpy as np

FROZEN_SEED, RESAMPLES, ALPHA = 60606, 10000, 0.05


def boot_means(d, seed=FROZEN_SEED, resamples=RESAMPLES):
    d = np.asarray(d, dtype=float)
    rng = np.random.default_rng(seed)
    return d[rng.integers(0, len(d), size=(resamples, len(d)))].mean(axis=1)


def boot_bound(d, side, seed=FROZEN_SEED, resamples=RESAMPLES, alpha=ALPHA):
    """One-sided percentile bootstrap bound of the mean ('lower' or 'upper'); None for no data."""
    if len(d) == 0:
        return None
    means = boot_means(d, seed, resamples)
    return float(np.quantile(means, alpha if side == "lower" else 1 - alpha))


def boot_p(d, margin, side, seed=FROZEN_SEED, resamples=RESAMPLES):
    """Bootstrap one-sided p: share of resampled means on the null side of the margin."""
    if len(d) == 0:
        return None
    means = boot_means(d, seed, resamples)
    return float(np.mean(means <= margin) if side == "lower" else np.mean(means >= margin))


def hier_means(d, groups, seed, resamples=RESAMPLES):
    """Two-stage bootstrap: draw groups (original models) with replacement, then cells within each drawn group."""
    d = np.asarray(d, dtype=float)
    groups = np.asarray(groups)
    labels = sorted(set(groups.tolist()))
    members = [np.flatnonzero(groups == g) for g in labels]
    rng = np.random.default_rng(seed)
    out = np.empty(resamples)
    for r in range(resamples):
        picks = rng.integers(0, len(labels), size=len(labels))
        vals = [d[members[g][rng.integers(0, len(members[g]), size=len(members[g]))]] for g in picks]
        out[r] = np.concatenate(vals).mean()
    return out


def hier_bound(d, groups, side, seed=70707, resamples=RESAMPLES, alpha=ALPHA):
    if len(d) == 0:
        return None
    means = hier_means(d, groups, seed, resamples)
    return float(np.quantile(means, alpha if side == "lower" else 1 - alpha))


def sign_flip_p(d, margin, side, seed=70708, max_exact=20, draws=200000):
    """One-sided sign-flip p for H0 mean(d) <= margin ('lower') or >= margin ('upper'), on d - margin.

    Exact over all 2^n sign patterns when n <= max_exact; otherwise Monte Carlo with `draws` patterns. The
    observed pattern counts as one of the patterns, so p is never zero.
    """
    x = np.asarray(d, dtype=float) - margin
    n = len(x)
    if n == 0:
        return None
    obs = x.mean()
    if n <= max_exact:
        signs = np.array(list(itertools.product((1.0, -1.0), repeat=n)))
    else:
        rng = np.random.default_rng(seed)
        signs = rng.choice((1.0, -1.0), size=(draws, n))
        signs[0] = 1.0
    null = (signs * x).mean(axis=1)
    tol = 1e-12
    return float(np.mean(null >= obs - tol) if side == "lower" else np.mean(null <= obs + tol))


def holm(pvalues, alpha=ALPHA):
    """Holm step-down over a dict name -> p (None = not testable, counts as a failure that stops the chain).

    Returns name -> {"p", "level", "reject"}; level is the alpha the hypothesis was compared with.
    """
    order = sorted(pvalues, key=lambda k: (pvalues[k] is None, pvalues[k] if pvalues[k] is not None else 1.0))
    k = len(order)
    out, stopped = {}, False
    for i, name in enumerate(order):
        level = alpha / (k - i)
        p = pvalues[name]
        reject = (not stopped) and p is not None and p <= level
        stopped = stopped or not reject
        out[name] = {"p": p, "level": level, "reject": bool(reject)}
    return out


def fixed_sequence(verdicts):
    """Gatekeeping over an ordered list of (name, passed): later endpoints are confirmatory only after passes."""
    out, open_gate = [], True
    for name, passed in verdicts:
        out.append({"endpoint": name, "frozen_rule_pass": bool(passed), "tested_confirmatory": open_gate,
                    "confirmed": bool(open_gate and passed)})
        open_gate = open_gate and passed
    return out


def matched(a, b, tol=None):
    """Frozen pairwise_match on 4-query forgotten metrics (dicts with forgotten_map/rank1/compactness)."""
    tol = tol or {"forgotten_map": 0.05, "forgotten_rank1": 0.25, "forgotten_compactness": 0.10}
    return all(abs(a[k] - b[k]) <= v for k, v in tol.items())


def shared_shift(orig, new, identities):
    """Per-identity centroid cosine to the Original, and the share of centroid displacement that is common.

    orig, new: (N, D) embeddings of the same images; identities: (N,) labels. Embeddings are L2-normalised first.
    shared_share = ||mean_i delta_i||^2 / mean_i ||delta_i||^2, delta_i = centroid_new_i - centroid_orig_i.
    1 means every identity moved by the same vector; near 0 means the moves are identity-specific.
    """
    o = orig / np.linalg.norm(orig, axis=1, keepdims=True)
    n = new / np.linalg.norm(new, axis=1, keepdims=True)
    ids = np.asarray(identities)
    labels = sorted(set(ids.tolist()))
    co = np.stack([o[ids == i].mean(0) for i in labels])
    cn = np.stack([n[ids == i].mean(0) for i in labels])
    cos = (co * cn).sum(1) / (np.linalg.norm(co, axis=1) * np.linalg.norm(cn, axis=1))
    delta = cn - co
    denom = float(np.mean(np.sum(delta ** 2, axis=1)))
    share = float(np.sum(delta.mean(0) ** 2) / denom) if denom > 0 else float("nan")
    return {"centroid_cosine_mean": float(cos.mean()), "shared_share": share,
            "mean_displacement_norm": float(np.linalg.norm(delta, axis=1).mean()),
            "gallery_mean_norm_original": float(np.linalg.norm(o.mean(0))),
            "gallery_mean_norm_new": float(np.linalg.norm(n.mean(0)))}
