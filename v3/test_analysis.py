"""Synthetic tests only. Run: python v3/test_analysis.py"""
import numpy as np

import analysis as A

RNG = np.random.default_rng(1)


def brute_f1(y, p):
    keep = y != 4
    y, p = y[keep], p[keep]
    out = []
    for c in range(4):
        tp, fp, fn = ((y == c) & (p == c)).sum(), ((y != c) & (p == c)).sum(), ((y == c) & (p != c)).sum()
        out.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return float(np.mean(out))


def data(n=4000, patients=8):
    return RNG.integers(0, 5, n), RNG.integers(0, 5, n), RNG.integers(0, patients, n), patients


def test_macro_f1():
    y, p, pat, n = data()
    conf = A.confusion_by_patient(y, p, pat, n)
    assert abs(A.macro_f1_from_confusion(conf.sum(0)) - brute_f1(y, p)) < 1e-12


def test_bootstrap_matches_resampled_beats():
    y, p, pat, n = data(600, 5)
    conf = A.confusion_by_patient(y, p, pat, n)
    w = A.patient_weights(n, 20)
    for row in w:
        idx = np.concatenate([np.repeat(np.flatnonzero(pat == i), int(row[i])) for i in range(n)])
        got = A.macro_f1_from_confusion((row @ conf.reshape(n, -1)).reshape(5, 5))
        assert abs(got - brute_f1(y[idx], p[idx])) < 1e-12


def test_ece():
    probs = np.array([[0.9, 0.1, 0, 0, 0], [0.9, 0.1, 0, 0, 0], [0.6, 0.4, 0, 0, 0], [1, 0, 0, 0, 0]])
    y = np.array([0, 1, 0, 4])  # the last beat is true Q and is ignored
    s = A.ece_stats_by_patient(probs, y, np.zeros(4, dtype=int), 1)
    assert abs(A.ece_from_stats(s.sum(0)) - (2 * abs(0.5 - 0.9) + abs(1 - 0.6)) / 3) < 1e-12


def test_paired():
    y, p, pat, n = data()
    good = np.where(RNG.random(len(y)) < 0.5, y, p)
    a = np.stack([A.confusion_by_patient(y, good, pat, n)] * 10)
    b = np.stack([A.confusion_by_patient(y, p, pat, n)] * 10)
    w = A.patient_weights(n, 500)
    r = A.paired_difference(a, b, A.macro_f1_from_confusion, w)
    assert r["low"] > 0 and r["low"] <= r["d"] <= r["high"]
    z = A.paired_difference(a, a, A.macro_f1_from_confusion, w)
    assert z["d"] == z["low"] == z["high"] == 0


def test_outcomes():
    cases = [((0.05, 0.02, 0.08), "established"), ((0.03, 0.001, 0.06), "above threshold"),
             ((0.01, 0.001, 0.015), "below threshold"), ((0.0, -0.01, 0.01), "not supported"),
             ((0.01, -0.01, 0.04), "no difference"), ((-0.01, -0.015, -0.001), "below threshold"),
             ((-0.03, -0.05, -0.01), "beyond threshold"), ((-0.05, -0.07, -0.02), "at least")]
    for args, text in cases:
        assert text in A.outcome_h1(*args), (args, A.outcome_h1(*args))
    assert A.outcome_h2(-0.02, -0.03, -0.001) == "success"
    assert "below" in A.outcome_h2(-0.005, -0.008, -0.001)
    assert A.outcome_h2(0.0, -0.01, 0.01) == "no change detected"
    assert A.outcome_h2(0.005, 0.001, 0.009) == "small worsening"
    assert A.outcome_h2(0.02, 0.01, 0.03) == "worsening"


if __name__ == "__main__":
    tests = [f for n, f in list(globals().items()) if n.startswith("test_")]
    for f in tests:
        f()
        print("PASS", f.__name__)
    print(len(tests), "tests passed")
