"""Post-freeze, read-only breakdown of the seed-2024 calibration.

Seed 2024 is the only seed whose frozen calibration contains a tuned bias.
This script reads frozen artifacts and the saved DS2 logits of the selected
configuration. It writes only its own output file. It changes no frozen file,
fits nothing and selects nothing. Its results are descriptive.

Steps
1. Verify the chain of custody (calibration hash, DS2 logits hash).
2. Recompute the DS2 metrics for seed 2024 and check them against ds2_results.json.
3. Describe the changed beats: count, transition matrix, true classes, correctness.
4. Describe the S class under both arms (Q removed, PREREG Section 4).
5. Describe where gained and lost S predictions came from.
6. Decompose the macro-F1 change into per-class changes.
7. Apply each bias component alone with the same T (one-at-a-time check).

Run from the repository root:
  python v2/breakdown_seed2024.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from common import (
    ARTIFACT_DIR,
    CLASS_NAMES,
    Q_CLASS,
    full_metrics,
    predict_labels,
    primary_scores,
    save_json,
    sha256_file,
)

SEED = 2024
S_CLASS = 1
EXPECTED_CHANGED = 3011  # count from the earlier read-only diagnostic
CAL_DIR = ARTIFACT_DIR / "calibrate_and_eval"
OUT_DIR = ARTIFACT_DIR / "breakdown_seed2024"
CHECK_KEYS = ["macro_f1_4", "S_recall", "V_recall", "acc_4class_masked",
              "macro_f1_5", "acc_5class", "q_predicted_for_nonq"]
CHECK_ARRAYS = ["precision_4", "recall_4", "f1_4"]
TOL = 1e-12


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def reconcile(recomputed: dict, stored: dict, label: str) -> list[str]:
    problems = []
    for k in CHECK_KEYS:
        if not np.allclose(recomputed[k], stored[k], rtol=0, atol=TOL):
            problems.append(f"{label} {k}: recomputed {recomputed[k]} vs stored {stored[k]}")
    for k in CHECK_ARRAYS:
        if not np.allclose(recomputed[k], stored[k], rtol=0, atol=TOL):
            problems.append(f"{label} {k} differs from the stored value")
    if recomputed["confusion_5x5"] != stored["confusion_5x5"]:
        problems.append(f"{label} confusion_5x5 differs from the stored value")
    return problems


def s_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    """S class under the primary definition: true Q removed; predicted Q counts as a miss."""
    keep = y != Q_CLASS
    pk, yk = pred[keep], y[keep]
    pred_s = int((pk == S_CLASS).sum())
    true_s = int((yk == S_CLASS).sum())
    tp = int(((pk == S_CLASS) & (yk == S_CLASS)).sum())
    return {
        "predicted_S": pred_s,
        "true_S": true_s,
        "TP": tp,
        "FP": pred_s - tp,
        "FN": true_s - tp,
        "precision": tp / pred_s if pred_s else 0.0,
        "recall": tp / true_s if true_s else 0.0,
        "f1": 2 * tp / (pred_s + true_s) if (pred_s + true_s) else 0.0,
    }


def correctness(y: np.ndarray, p0: np.ndarray, p1: np.ndarray, changed: np.ndarray) -> dict:
    yc, a, b = y[changed], p0[changed], p1[changed]
    return {
        "wrong_to_right": int(((a != yc) & (b == yc)).sum()),
        "right_to_wrong": int(((a == yc) & (b != yc)).sum()),
        "wrong_to_wrong": int(((a != yc) & (b != yc)).sum()),
        "right_to_right": int(((a == yc) & (b == yc)).sum()),
    }


def s_flows(y: np.ndarray, p0: np.ndarray, p1: np.ndarray) -> dict:
    keep = y != Q_CLASS
    gained = keep & (p1 == S_CLASS) & (p0 != S_CLASS)
    lost = keep & (p0 == S_CLASS) & (p1 != S_CLASS)
    return {
        "gained_total": int(gained.sum()),
        "lost_total": int(lost.sum()),
        "gained_S_true_class_counts": np.bincount(y[gained], minlength=5).tolist(),
        "lost_S_true_class_counts": np.bincount(y[lost], minlength=5).tolist(),
    }


def macro_decomposition(m0: dict, m1: dict) -> dict:
    names = CLASS_NAMES[:4]  # N, S, V, F (primary classes)
    f1d = np.asarray(m1["f1_4"]) - np.asarray(m0["f1_4"])
    pd = np.asarray(m1["precision_4"]) - np.asarray(m0["precision_4"])
    rd = np.asarray(m1["recall_4"]) - np.asarray(m0["recall_4"])
    return {
        "per_class_f1_delta": dict(zip(names, f1d.tolist())),
        "per_class_precision_delta": dict(zip(names, pd.tolist())),
        "per_class_recall_delta": dict(zip(names, rd.tolist())),
        "macro_delta": float(f1d.mean()),
    }


def one_at_a_time(logits: np.ndarray, y: np.ndarray, T: float, full_bias: np.ndarray,
                  p0: np.ndarray, m0: dict) -> list[dict]:
    """Each bias component alone, same T, others zero. Interactions are not captured."""
    rows = []
    for k, comp in enumerate(CLASS_NAMES):
        b = np.zeros(5, dtype=np.float32)
        b[k] = full_bias[k]
        p = predict_labels(logits, T, b)
        m = primary_scores(y, p)
        s = s_metrics(y, p)
        rows.append({
            "component": comp,
            "bias_value": float(full_bias[k]),
            "changed_vs_uncalibrated": int((p != p0).sum()),
            "macro_f1_4": m["macro_f1_4"],
            "delta_macro_f1_4": m["macro_f1_4"] - m0["macro_f1_4"],
            "predicted_S": s["predicted_S"],
            "S_precision": s["precision"],
            "S_recall": s["recall"],
        })
    return rows


def print_report(res: dict) -> None:
    print(f"Changed labels: {res['changed_total']} "
          f"(of which true Q: {res['changed_with_true_Q']})")

    print("\nTransition matrix, changed beats (rows: uncalibrated, columns: calibrated):")
    print("        " + "".join(f"{c:>7s}" for c in CLASS_NAMES))
    for i, c in enumerate(CLASS_NAMES):
        print(f"  {c:>4s}  " + "".join(f"{v:>7d}" for v in res["transition_matrix"][i]))

    print("\nTrue class of changed beats:",
          dict(zip(CLASS_NAMES, res["true_class_of_changed"])))
    print("Correctness of changed beats:", res["correctness_of_changed"])

    print("\nS class (Q removed):")
    for arm in ["uncalibrated", "calibrated"]:
        s = res["S"][arm]
        print(f"  {arm:13s} predicted S {s['predicted_S']:5d} | TP {s['TP']:4d} | "
              f"FP {s['FP']:5d} | FN {s['FN']:4d} | precision {s['precision']:.4f} | "
              f"recall {s['recall']:.4f} | F1 {s['f1']:.4f}")

    fl = res["S_flows"]
    print(f"\nS predictions gained: {fl['gained_total']}, true classes "
          f"{dict(zip(CLASS_NAMES, fl['gained_S_true_class_counts']))}")
    print(f"S predictions lost:   {fl['lost_total']}, true classes "
          f"{dict(zip(CLASS_NAMES, fl['lost_S_true_class_counts']))}")

    d = res["macro_decomposition"]
    print("\nPer-class F1 change (calibrated minus uncalibrated):")
    for c, v in d["per_class_f1_delta"].items():
        print(f"  {c}: {v:+.6f}")
    print(f"  macro-F1 change: {d['macro_delta']:+.6f}")

    print("\nOne-at-a-time, bias component alone (same T):")
    for r in res["one_at_a_time"]:
        print(f"  {r['component']}: bias {r['bias_value']:+.2f} | changed {r['changed_vs_uncalibrated']:5d} "
              f"| macro-F1 delta {r['delta_macro_f1_4']:+.6f} | predicted S {r['predicted_S']:5d} "
              f"| S precision {r['S_precision']:.4f} | S recall {r['S_recall']:.4f}")


def main() -> None:
    cal_path = CAL_DIR / "calibration.json"
    sha_path = CAL_DIR / "calibration.sha256"
    ds2_path = CAL_DIR / "ds2_results.json"

    if sha256_file(cal_path) != sha_path.read_text(encoding="utf-8").strip():
        raise SystemExit("calibration.json does not match calibration.sha256.")
    cal = load_json(cal_path)
    ds2 = load_json(ds2_path)
    if ds2["calibration_sha256"] != sha256_file(cal_path):
        raise SystemExit("ds2_results.json was computed from a different calibration.")

    chosen = cal["selected_configuration"]
    name = f"{chosen}_seed{SEED}"
    seed_cal = next(p for p in cal["per_seed"] if p["seed"] == SEED)
    run = ds2["per_run"][name]

    npz_path = CAL_DIR / "ds2_logits" / f"{name}.npz"
    if sha256_file(npz_path) != run["ds2_logits_sha256"]:
        raise SystemExit("DS2 logits file does not match the hash in ds2_results.json.")
    z = np.load(npz_path)
    logits, y = z["logits"], z["y"]
    T = float(seed_cal["T"])
    full_bias = np.asarray(seed_cal["bias"], dtype=np.float32)

    # Predictions use the same formula as calibrate_and_eval.py.
    p0 = predict_labels(logits)
    p1 = predict_labels(logits, T, full_bias)

    # 1. Reconciliation with the stored DS2 values.
    rec_u = full_metrics(logits, y)
    rec_c = full_metrics(logits, y, T=T, bias=seed_cal["bias"])
    problems = reconcile(rec_u, run["uncalibrated"], "uncalibrated")
    problems += reconcile(rec_c, run["calibrated"], "calibrated")

    s_u, s_c = s_metrics(y, p0), s_metrics(y, p1)
    for arm, s, rec in [("uncalibrated", s_u, rec_u), ("calibrated", s_c, rec_c)]:
        if not (np.isclose(s["precision"], rec["precision_4"][S_CLASS], rtol=0, atol=TOL)
                and np.isclose(s["recall"], rec["recall_4"][S_CLASS], rtol=0, atol=TOL)):
            problems.append(f"{arm}: S precision or recall differs from primary_scores")

    decomp = macro_decomposition(rec_u, rec_c)
    stored_h2 = run["calibrated"]["macro_f1_4"] - run["uncalibrated"]["macro_f1_4"]
    if not np.isclose(decomp["macro_delta"], stored_h2, rtol=0, atol=TOL):
        problems.append("macro-F1 change does not match the stored H2 difference")
    if problems:
        raise SystemExit("Recomputation does not reproduce ds2_results.json:\n  "
                         + "\n  ".join(problems))

    # 2. Changed beats.
    changed = p0 != p1
    n_changed = int(changed.sum())
    if n_changed != EXPECTED_CHANGED:
        raise SystemExit(f"Changed labels: {n_changed}, expected {EXPECTED_CHANGED}.")

    mat = np.zeros((5, 5), dtype=int)
    np.add.at(mat, (p0[changed], p1[changed]), 1)
    corr = correctness(y, p0, p1, changed)
    assert sum(corr.values()) == n_changed

    script_sha = sha256_file(Path(__file__).resolve())

    result = {
        "stage": "breakdown_seed2024",
        "nature": "post-freeze, read-only, descriptive; not a hypothesis test",
        "script_sha256": script_sha,
        "inputs": {
            "calibration_sha256": sha256_file(cal_path),
            "ds2_logits_file": str(npz_path.relative_to(ARTIFACT_DIR)),
            "ds2_logits_sha256": run["ds2_logits_sha256"],
        },
        "configuration": chosen,
        "seed": SEED,
        "T": T,
        "bias": seed_cal["bias"],
        "reconciliation": "passed",
        "changed_total": n_changed,
        "changed_with_true_Q": int((changed & (y == Q_CLASS)).sum()),
        "transition_matrix": mat.tolist(),
        "true_class_of_changed": np.bincount(y[changed], minlength=5).tolist(),
        "correctness_of_changed": corr,
        "S": {"uncalibrated": s_u, "calibrated": s_c},
        "S_flows": s_flows(y, p0, p1),
        "macro_decomposition": decomp,
        "one_at_a_time": one_at_a_time(logits, y, T, full_bias, p0, rec_u),
    }

    save_json(result, OUT_DIR / "seed2024_breakdown.json")
    print_report(result)
    print(f"\nWritten: {OUT_DIR / 'seed2024_breakdown.json'}")


if __name__ == "__main__":
    main()