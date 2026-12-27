"""Stages 2 and 3 of the V2 pipeline: selection, calibration and DS2 evaluation.

Follows v2/PREREG_V2.md Sections 1, 4, 5, 7.1, 7.2 and 7.3, and the CHANGELOG.

Strict order of work
1. Verify stage 1 (manifest, checkpoint hashes, validation logits, validation summary).
2. Selection (Section 7.1). DS1 validation only.
3. Temperature T per seed (Section 7.2). DS1 validation only.
4. Bias per seed (Section 7.3). DS1 validation only.
5. Freeze. calibration.json and calibration.sha256 are written.
6. DS2 evaluation. DS2 logits are computed only after step 5.

If calibration.json already exists, it is verified and reused. Nothing is refitted.

Run from the repository root:
  python v2/calibrate_and_eval.py
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

from common import (
    ARTIFACT_DIR,
    CLASS_NAMES,
    DATA_SHA256,
    EXPERIMENTS,
    MAX_EPOCHS,
    SEEDS,
    build_model,
    environment_info,
    full_metrics,
    load_dataset,
    make_eval_loader,
    predict_labels,
    predict_logits,
    primary_scores,
    save_json,
    sha256_file,
)

# ---------------------------------------------------------------------------
# Locked constants (PREREG Sections 7.1 to 7.3)
# ---------------------------------------------------------------------------
MARGIN = 0.01                                            # Section 7.1
TEMP_BOUNDS = (0.05, 10.0)                               # Section 7.2
BIAS_VALUES = [round(k * 0.2, 1) for k in range(-5, 6)]  # Section 7.3: 11 values, step 0.2
F_BIAS = 0.0                                             # Section 7.3, fixed
Q_BIAS = -2.0                                            # Section 7.3, fixed
S_RECALL_MIN = 0.65                                      # Section 7.3, hard constraint
V_RECALL_MIN = 0.85                                      # Section 7.3, hard constraint
FALLBACK_BIAS = [0.0, 0.0, 0.0, F_BIAS, Q_BIAS]          # Section 7.3, if no point is feasible

BY_NAME = {c["name"]: c for c in EXPERIMENTS}
STAGE1_DIR = ARTIFACT_DIR / "train_ablation"
OUT_DIR = ARTIFACT_DIR / "calibrate_and_eval"
CODE_FILES = [Path(__file__).resolve(), Path(__file__).resolve().parent / "common.py"]


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def code_fingerprint() -> str:
    h = hashlib.sha256()
    for path in CODE_FILES:
        h.update(path.read_bytes())
    return h.hexdigest().upper()


def run_name(config_name: str, seed: int) -> str:
    return f"{config_name}_seed{seed}"


def n_components(cfg: dict) -> int:
    """RR features, SE block, focal loss. A=0, B=1, C=1, D=2, E=3."""
    return int(cfg["use_rr"]) + int(cfg["use_se"]) + int(cfg["gamma"] > 0.0)


def mean_std(values) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std_ddof1": float(arr.std(ddof=1)) if len(arr) > 1 else None,
        "per_seed": [float(v) for v in arr],
    }


def decide(diffs) -> dict:
    """Supported if the mean paired difference is > 0 and positive in at least 4 of 5 seeds."""
    arr = np.asarray(diffs, dtype=np.float64)
    positives = int((arr > 0).sum())
    return {
        "diffs_per_seed": [float(d) for d in arr],
        "mean_diff": float(arr.mean()),
        "positive_seeds": positives,
        "supported": bool(arr.mean() > 0 and positives >= 4),
    }


# ---------------------------------------------------------------------------
# Stage 1 verification
# ---------------------------------------------------------------------------
def verify_stage1(val: dict) -> dict:
    manifest_path = STAGE1_DIR / "run_manifest.json"
    manifest = load_json(manifest_path)
    problems = []

    if manifest["status"] != "complete":
        problems.append(f"manifest status is {manifest['status']!r}, expected 'complete'")
    if manifest["mode"] != "official":
        problems.append(f"manifest mode is {manifest['mode']!r}, expected 'official'")
    if manifest["max_epochs"] != MAX_EPOCHS:
        problems.append("max_epochs differs from the lock")
    if manifest["seeds"] != list(SEEDS):
        problems.append("seeds differ from the lock")
    if manifest["configs"] != [c["name"] for c in EXPERIMENTS]:
        problems.append("configurations differ from the lock")
    if manifest["data"]["sha256"] != DATA_SHA256:
        problems.append("data hash in the manifest differs from the lock")

    runs = {}
    for cfg in EXPERIMENTS:
        for seed in SEEDS:
            name = run_name(cfg["name"], seed)
            rec_path = STAGE1_DIR / "runs" / f"{name}.json"
            if not rec_path.exists():
                problems.append(f"missing run record: {name}")
                continue
            rec = load_json(rec_path)
            if sha256_file(STAGE1_DIR / rec["checkpoint"]) != rec["checkpoint_sha256"]:
                problems.append(f"checkpoint hash mismatch: {name}")
            logits_file = STAGE1_DIR / rec["val_logits"]
            if sha256_file(logits_file) != rec["val_logits_sha256"]:
                problems.append(f"validation logits hash mismatch: {name}")
            z = np.load(logits_file)
            if not np.array_equal(z["y"], val["y"]):
                problems.append(f"validation labels do not match the lock: {name}")
            runs[name] = {"record": rec, "val_logits": z["logits"]}

    if problems:
        raise SystemExit("Stage 1 cannot be used:\n  " + "\n  ".join(problems))

    for cfg in EXPERIMENTS:
        vals = [runs[run_name(cfg["name"], s)]["record"]["best_val_macro_f1_4"] for s in SEEDS]
        recorded = manifest["validation_summary"][cfg["name"]]["mean"]
        if abs(float(np.mean(vals)) - recorded) > 1e-12:
            problems.append(f"validation summary mismatch: {cfg['name']}")
    if problems:
        raise SystemExit("Stage 1 cannot be used:\n  " + "\n  ".join(problems))

    return {"manifest": manifest, "manifest_sha256": sha256_file(manifest_path), "runs": runs}


# ---------------------------------------------------------------------------
# Section 7.1: selection (DS1 validation only)
# ---------------------------------------------------------------------------
def select_configuration(runs: dict) -> dict:
    means = {
        c["name"]: float(np.mean([runs[run_name(c["name"], s)]["record"]["best_val_macro_f1_4"]
                                  for s in SEEDS]))
        for c in EXPERIMENTS
    }
    ranked = sorted(means, key=means.get, reverse=True)
    top, second = ranked[0], ranked[1]
    gap = means[top] - means[second]

    if gap < MARGIN:
        chosen = min((top, second), key=lambda n: (n_components(BY_NAME[n]), -means[n]))
        rule = "margin rule: top two within 0.01; fewer components preferred; tie -> higher mean"
    else:
        chosen = top
        rule = "highest mean"

    return {"means": means, "ranking": ranked, "top_two_gap": gap, "rule": rule, "chosen": chosen}


# ---------------------------------------------------------------------------
# Section 7.2: temperature (DS1 validation only)
# ---------------------------------------------------------------------------
def nll(logits: np.ndarray, y: np.ndarray, T: float) -> float:
    """Unweighted mean cross-entropy of softmax(logits / T)."""
    z = logits.astype(np.float64) / T
    log_probs = z - logsumexp(z, axis=1, keepdims=True)
    return float(-log_probs[np.arange(len(y)), y].mean())


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> tuple[float, bool]:
    res = minimize_scalar(
        lambda T: nll(logits, y, T),
        bounds=TEMP_BOUNDS,
        method="bounded",
        options={"xatol": 1e-6},
    )
    T = float(res.x)
    at_bound = bool(T <= TEMP_BOUNDS[0] + 1e-4 or T >= TEMP_BOUNDS[1] - 1e-4)
    return T, at_bound


# ---------------------------------------------------------------------------
# Section 7.3: bias grid (DS1 validation only)
# ---------------------------------------------------------------------------
def bias_grid(logits: np.ndarray, y: np.ndarray, T: float) -> list[dict]:
    """Loop order: b_n (outer), b_s, b_v (inner). Every grid point is recorded for audit."""
    rows, index = [], 0
    for bn in BIAS_VALUES:
        for bs in BIAS_VALUES:
            for bv in BIAS_VALUES:
                bias = [bn, bs, bv, F_BIAS, Q_BIAS]
                m = primary_scores(y, predict_labels(logits, T, bias))
                rows.append({
                    "index": index,
                    "bias": bias,
                    "macro_f1_4": m["macro_f1_4"],
                    "S_recall": m["S_recall"],
                    "V_recall": m["V_recall"],
                    "feasible": bool(m["S_recall"] >= S_RECALL_MIN and m["V_recall"] >= V_RECALL_MIN),
                    "abs_sum": abs(bn) + abs(bs) + abs(bv),
                })
                index += 1
    return rows


def choose_bias(rows: list[dict]) -> tuple[list[float], bool, dict | None]:
    feasible = [r for r in rows if r["feasible"]]
    if not feasible:
        return list(FALLBACK_BIAS), True, None
    best = min(
        feasible,
        key=lambda r: (-round(r["macro_f1_4"], 10), round(r["abs_sum"], 10), r["index"]),
    )
    return list(best["bias"]), False, best


def calibrate_seed(logits: np.ndarray, y: np.ndarray) -> tuple[dict, list[dict]]:
    T, at_bound = fit_temperature(logits, y)
    rows = bias_grid(logits, y, T)
    bias, not_met, best = choose_bias(rows)
    result = {
        "T": T,
        "T_at_bound": at_bound,
        "val_nll_T1": nll(logits, y, 1.0),
        "val_nll_T": nll(logits, y, T),
        "bias": bias,
        "constraint_not_met": not_met,
        "feasible_points": int(sum(r["feasible"] for r in rows)),
        "chosen_grid_index": None if best is None else best["index"],
        "val_uncalibrated": primary_scores(y, predict_labels(logits)),
        "val_calibrated": primary_scores(y, predict_labels(logits, T, bias)),
    }
    return result, rows


def run_selection_and_calibration(stage1: dict, val: dict) -> dict:
    selection = select_configuration(stage1["runs"])
    chosen = selection["chosen"]

    print("Selection (DS1 validation, mean over seeds):")
    for name in selection["ranking"]:
        print(f"  {name:16s} {selection['means'][name]:.5f}")
    print(f"  top-two gap {selection['top_two_gap']:.5f} -> {selection['rule']}")
    print(f"  chosen: {chosen}")

    grid_dir = OUT_DIR / "bias_grid"
    grid_dir.mkdir(parents=True, exist_ok=True)

    per_seed = []
    for seed in SEEDS:
        logits = stage1["runs"][run_name(chosen, seed)]["val_logits"]
        result, rows = calibrate_seed(logits, val["y"])
        result["seed"] = seed
        save_json(rows, grid_dir / f"seed{seed}.json")
        per_seed.append(result)
        print(f"  seed {seed}: T={result['T']:.4f} (at bound: {result['T_at_bound']}) | "
              f"bias={result['bias']} | feasible={result['feasible_points']}/1331 | "
              f"constraint_not_met={result['constraint_not_met']}")

    return {
        "stage": "calibrate_and_eval",
        "frozen_utc": utc_now(),
        "selected_configuration": chosen,
        "selection": selection,
        "per_seed": per_seed,
        "fixed_constants": {
            "margin": MARGIN,
            "temperature_bounds": list(TEMP_BOUNDS),
            "bias_values": BIAS_VALUES,
            "F_bias": F_BIAS,
            "Q_bias": Q_BIAS,
            "S_recall_min": S_RECALL_MIN,
            "V_recall_min": V_RECALL_MIN,
            "fallback_bias": list(FALLBACK_BIAS),
        },
        "stage1_manifest_sha256": stage1["manifest_sha256"],
        "code_fingerprint_sha256": code_fingerprint(),
        "environment": environment_info(),
    }


def verify_freeze(stage1: dict) -> dict:
    cal_path = OUT_DIR / "calibration.json"
    sha_path = OUT_DIR / "calibration.sha256"
    if not sha_path.exists():
        raise SystemExit("calibration.json exists without calibration.sha256. "
                         "Delete calibration.json and rerun.")

    cal = load_json(cal_path)
    problems = []
    if sha256_file(cal_path) != sha_path.read_text(encoding="utf-8").strip():
        problems.append("calibration.json changed after it was frozen")
    if cal["stage1_manifest_sha256"] != stage1["manifest_sha256"]:
        problems.append("stage 1 manifest differs from the one used for freezing")
    if cal["code_fingerprint_sha256"] != code_fingerprint():
        problems.append("code changed since freezing; start a new output folder")
    if problems:
        raise SystemExit("Frozen calibration cannot be reused:\n  " + "\n  ".join(problems))
    return cal


# ---------------------------------------------------------------------------
# Section 1 and Section 5: DS2 evaluation (only after the freeze)
# ---------------------------------------------------------------------------
def ds2_logits(stage1: dict, name: str, test: dict) -> np.ndarray:
    rec = stage1["runs"][name]["record"]
    ckpt = torch.load(STAGE1_DIR / rec["checkpoint"], map_location="cpu", weights_only=True)
    if ckpt["config"] != rec["config"] or ckpt["seed"] != rec["seed"]:
        raise SystemExit(f"Checkpoint metadata does not match the run record: {name}")

    model = build_model(use_rr=rec["config"]["use_rr"], use_se=rec["config"]["use_se"])
    model.load_state_dict(ckpt["state_dict"])
    logits, y = predict_logits(model, make_eval_loader(test["X"], test["RR"], test["y"]))
    if not np.array_equal(y, test["y"]):
        raise SystemExit(f"DS2 labels do not match the lock: {name}")
    return logits


def summarise(per_run: dict, config_name: str, field: str) -> dict:
    rows = [per_run[run_name(config_name, s)][field] for s in SEEDS]
    out = {k: mean_std([r[k] for r in rows])
           for k in ["macro_f1_4", "S_recall", "V_recall", "acc_4class_masked",
                     "macro_f1_5", "acc_5class"]}
    out["pr_auc"] = {c: mean_std([r["pr_auc"][c] for r in rows]) for c in CLASS_NAMES}
    out["q_predicted_for_nonq"] = mean_std([r["q_predicted_for_nonq"] for r in rows])
    return out


def evaluate_ds2(stage1: dict, calibration: dict, test: dict, cal_sha: str) -> dict:
    chosen = calibration["selected_configuration"]
    cal_by_seed = {p["seed"]: p for p in calibration["per_seed"]}
    logits_dir = OUT_DIR / "ds2_logits"
    logits_dir.mkdir(parents=True, exist_ok=True)

    per_run = {}
    for cfg in EXPERIMENTS:
        for seed in SEEDS:
            name = run_name(cfg["name"], seed)
            logits = ds2_logits(stage1, name, test)

            npz_path = logits_dir / f"{name}.npz"
            np.savez(npz_path, logits=logits, y=test["y"])
            entry = {
                "config": cfg["name"],
                "seed": seed,
                "ds2_logits_sha256": sha256_file(npz_path),
                "uncalibrated": full_metrics(logits, test["y"]),   # argmax of the logits
            }
            if cfg["name"] == chosen:
                cal = cal_by_seed[seed]
                entry["calibrated"] = full_metrics(logits, test["y"], T=cal["T"], bias=cal["bias"])
            per_run[name] = entry
            print(f"  {name}: DS2 4F1 (uncalibrated) {entry['uncalibrated']['macro_f1_4']:.4f}"
                  f" | S recall {entry['uncalibrated']['S_recall']:.4f}")

    def paired(base: str, other: str, key: str) -> list[float]:
        """Difference = other - base, matched by seed, uncalibrated predictions."""
        return [
            per_run[run_name(other, s)]["uncalibrated"][key]
            - per_run[run_name(base, s)]["uncalibrated"][key]
            for s in SEEDS
        ]

    # H1: S recall, uncalibrated, paired by seed.
    h1_ba = decide(paired("A_ECG_CE", "B_ECG_RR_CE", "S_recall"))
    h1_dc = decide(paired("C_ECG_Focal", "D_ECG_RR_Focal", "S_recall"))

    # H2: 4-class macro-F1 of the selected configuration, calibrated minus uncalibrated.
    h2 = decide([
        per_run[run_name(chosen, s)]["calibrated"]["macro_f1_4"]
        - per_run[run_name(chosen, s)]["uncalibrated"]["macro_f1_4"]
        for s in SEEDS
    ])

    # Exploratory (descriptive only): E minus D.
    f_recall = [
        per_run[run_name("E_SE_RR_Focal", s)]["uncalibrated"]["recall_4"][3]
        - per_run[run_name("D_ECG_RR_Focal", s)]["uncalibrated"]["recall_4"][3]
        for s in SEEDS
    ]
    exploratory = {
        "macro_f1_4": mean_std(paired("D_ECG_RR_Focal", "E_SE_RR_Focal", "macro_f1_4")),
        "S_recall": mean_std(paired("D_ECG_RR_Focal", "E_SE_RR_Focal", "S_recall")),
        "V_recall": mean_std(paired("D_ECG_RR_Focal", "E_SE_RR_Focal", "V_recall")),
        "F_recall": mean_std(f_recall),
    }

    summary = {c["name"]: {"uncalibrated": summarise(per_run, c["name"], "uncalibrated")}
               for c in EXPERIMENTS}
    summary[chosen]["calibrated"] = summarise(per_run, chosen, "calibrated")

    return {
        "stage": "calibrate_and_eval",
        "finished_utc": utc_now(),
        "prior_exposure": ("DS2 was evaluated in v2_02 before the PREREG lock. These are "
                           "re-evaluations (PREREG Section 0), not confirmatory evidence."),
        "calibration_sha256": cal_sha,
        "selected_configuration": chosen,
        "chance_baselines_test": stage1["manifest"]["splits"]["test"]["chance_pr_auc"],
        "H1": {
            "B_minus_A_S_recall": h1_ba,
            "D_minus_C_S_recall": h1_dc,
            "supported": bool(h1_ba["supported"] and h1_dc["supported"]),
        },
        "H2": h2,
        "exploratory_E_minus_D": exploratory,
        "summary": summary,
        "per_run": per_run,
    }


def print_results(results: dict) -> None:
    h1, h2 = results["H1"], results["H2"]
    for label, key in [("B - A", "B_minus_A_S_recall"), ("D - C", "D_minus_C_S_recall")]:
        d = h1[key]
        print(f"H1 ({label}, S recall): mean {d['mean_diff']:+.4f}, "
              f"positive seeds {d['positive_seeds']}/5, supported={d['supported']}")
    print(f"H1 overall supported: {h1['supported']}")
    print(f"H2 (calibrated - uncalibrated 4F1, {results['selected_configuration']}): "
          f"mean {h2['mean_diff']:+.4f}, positive seeds {h2['positive_seeds']}/5, "
          f"supported={h2['supported']}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading dataset (hash and count checks)...")
    splits = load_dataset()["splits"]

    stage1 = verify_stage1(splits["val"])
    print(f"Stage 1 verified: {len(stage1['runs'])} runs.")

    cal_path = OUT_DIR / "calibration.json"
    if cal_path.exists():
        calibration = verify_freeze(stage1)
        print("Frozen calibration found and verified. Not refitting.")
    else:
        calibration = run_selection_and_calibration(stage1, splits["val"])
        save_json(calibration, cal_path)
        (OUT_DIR / "calibration.sha256").write_text(sha256_file(cal_path) + "\n", encoding="utf-8")
        print("Calibration frozen (calibration.json + calibration.sha256).")

    print("\nDS2 evaluation (after the freeze):")
    results = evaluate_ds2(stage1, calibration, splits["test"], sha256_file(cal_path))
    save_json(results, OUT_DIR / "ds2_results.json")
    print()
    print_results(results)
    print(f"\nResults: {OUT_DIR / 'ds2_results.json'}")


if __name__ == "__main__":
    main()