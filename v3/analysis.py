"""V3 endpoints: macro-F1, ECE, patient bootstrap and pre-declared outcome wording.

Works on arrays only. Reads no files and runs no model.
"""
from __future__ import annotations

import numpy as np

N_OUT = 5  # N, S, V, F, Q
Q = 4
BINS = 15
B = 10000
BOOT_SEED = 20261231
QUANTILES = (1.25, 98.75)  # 97.5% two-sided interval (m = 2)
T_CRIT_DF9 = 2.262157


def softmax64(logits, T=1.0):
    z = np.asarray(logits, dtype=np.float64) / T
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def confusion_by_patient(y, pred, patient, n_patients):
    """(n_patients, 5, 5) counts. patient holds integers 0..n_patients-1."""
    out = np.zeros((n_patients, N_OUT, N_OUT), dtype=np.float64)
    np.add.at(out, (patient, y, pred), 1)
    return out


def macro_f1_from_confusion(conf):
    """conf (..., 5, 5). True-Q rows are dropped; predicted Q stays a false negative."""
    c = np.array(conf, dtype=np.float64)
    c[..., Q, :] = 0
    tp = np.diagonal(c, axis1=-2, axis2=-1)[..., :4]
    fn = c.sum(axis=-1)[..., :4] - tp
    fp = c.sum(axis=-2)[..., :4] - tp
    den = 2 * tp + fp + fn
    return np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0).mean(axis=-1)


def ece_stats_by_patient(probs, y, patient, n_patients):
    """(n_patients, 3, BINS): beat count, sum correct, sum confidence. True Q excluded."""
    keep = y != Q
    p, y, pat = probs[keep], y[keep], patient[keep]
    conf = p.max(axis=1)
    correct = (p.argmax(axis=1) == y).astype(np.float64)
    b = np.minimum((conf * BINS).astype(int), BINS - 1)
    out = np.zeros((n_patients, 3, BINS))
    for k, v in enumerate((np.ones_like(conf), correct, conf)):
        np.add.at(out[:, k, :], (pat, b), v)
    return out


def ece_from_stats(s):
    """s (..., 3, BINS)."""
    return np.abs(s[..., 1, :] - s[..., 2, :]).sum(axis=-1) / s[..., 0, :].sum(axis=-1)


def patient_weights(n_patients, n_boot=B, seed=BOOT_SEED):
    """(n_boot, n_patients): how often each patient is drawn. Shared by all arms and seeds."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_patients, np.full(n_patients, 1.0 / n_patients), size=n_boot).astype(np.float64)


def _metric(stats, weights, fn):
    """stats (seeds, patients, *shape). Returns (seeds, rows of weights)."""
    shape = stats.shape[2:]
    flat = stats.reshape(stats.shape[0], stats.shape[1], -1)
    return np.stack([fn((weights @ s).reshape((len(weights),) + shape)) for s in flat])


def paired_difference(stats_a, stats_b, fn, weights):
    """Seed-mean of fn(a) - fn(b), with bootstrap interval and across-seed t-interval."""
    ones = np.ones((1, stats_a.shape[1]))
    per_seed = (_metric(stats_a, ones, fn) - _metric(stats_b, ones, fn))[:, 0]
    boot = (_metric(stats_a, weights, fn) - _metric(stats_b, weights, fn)).mean(axis=0)
    low, high = np.percentile(boot, QUANTILES)
    d = float(per_seed.mean())
    out = {"d": d, "low": float(low), "high": float(high), "per_seed": per_seed.tolist()}
    if len(per_seed) == 10:
        half = T_CRIT_DF9 * per_seed.std(ddof=1) / np.sqrt(10)
        out["seed_t_low"], out["seed_t_high"] = float(d - half), float(d + half)
    return out


def outcome_h1(d, low, high):
    """d = macro-F1 FULL minus NoPostRR (table P1)."""
    if low >= 0.02:
        return "cost established at or above threshold"
    if low > 0:
        return ("cost detected; estimate above threshold, size uncertain" if d >= 0.02
                else "cost detected; estimate below threshold")
    if high >= 0:
        note = "; a cost of 0.02 or more is not supported" if high < 0.02 else ""
        return "no difference detected" + note
    if high <= -0.02:
        return "NoPostRR better by at least the threshold"
    if d <= -0.02:
        return "NoPostRR better; estimate beyond threshold, size uncertain"
    return "NoPostRR better; estimate below threshold"


def outcome_h2(d, low, high):
    """d = ECE calibrated minus uncalibrated, FULL (table P2)."""
    if high < 0:
        return "success" if d <= -0.01 else "improvement detected, below threshold"
    if low <= 0:
        return "no change detected"
    return "small worsening" if d < 0.01 else "worsening"
