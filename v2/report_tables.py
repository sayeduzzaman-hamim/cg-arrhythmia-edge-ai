"""Read-only report helper for V2. Builds Markdown tables from frozen artifacts.

It reads calibration.json, ds2_results.json, benchmark_summary.json and the
stage-1 manifest. It checks that all four come from one chain of custody, and
writes v2_artifacts/report/report_tables.md. It changes no input and computes
no new model output.

Run from the repository root:
  python v2/report_tables.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from common import ARTIFACT_DIR, CLASS_NAMES, EXPERIMENTS, SEEDS, sha256_file

CAL_DIR = ARTIFACT_DIR / "calibrate_and_eval"
BENCH_DIR = ARTIFACT_DIR / "benchmark_cpu_proxy"
STAGE1_DIR = ARTIFACT_DIR / "train_ablation"
REPORT_DIR = ARTIFACT_DIR / "report"
BY_NAME = {c["name"]: c for c in EXPERIMENTS}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def run_name(config: str, seed: int) -> str:
    return f"{config}_seed{seed}"


def table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def ms(values, digits: int = 4) -> str:
    arr = np.asarray(values, dtype=np.float64)
    sd = arr.std(ddof=1) if len(arr) > 1 else float("nan")
    return f"{arr.mean():.{digits}f} ± {sd:.{digits}f}"


def ms_dict(d: dict | None, digits: int = 4) -> str:
    """Format a mean_std dict written by calibrate_and_eval.py."""
    if d is None:
        return "n/a"
    sd = "n/a" if d["std_ddof1"] is None else f"{d['std_ddof1']:.{digits}f}"
    return f"{d['mean']:.{digits}f} ± {sd}"


def n_components(cfg: dict) -> int:
    return int(cfg["use_rr"]) + int(cfg["use_se"]) + int(cfg["gamma"] > 0.0)


# ---------------------------------------------------------------------------
# Chain of custody
# ---------------------------------------------------------------------------
def check_integrity(cal_path: Path, cal: dict, ds2: dict, bench: dict, manifest_path: Path) -> None:
    cal_sha = (CAL_DIR / "calibration.sha256").read_text(encoding="utf-8").strip()
    manifest_sha = sha256_file(manifest_path)
    problems = []
    if sha256_file(cal_path) != cal_sha:
        problems.append("calibration.json does not match calibration.sha256")
    if cal["stage1_manifest_sha256"] != manifest_sha:
        problems.append("stage-1 manifest changed after calibration")
    if ds2["calibration_sha256"] != cal_sha:
        problems.append("ds2_results.json was computed from a different calibration")
    if bench["model_source"]["calibration_sha256"] != cal_sha:
        problems.append("benchmark used a different calibration")
    if bench["model_source"]["stage1_manifest_sha256"] != manifest_sha:
        problems.append("benchmark used a different stage-1 manifest")
    if bench["mode"] != "official":
        problems.append("benchmark summary is not from an official run")
    if problems:
        raise SystemExit("Chain of custody broken:\n  " + "\n  ".join(problems))


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------
def section_stage1(m: dict) -> str:
    env = m["environment"]
    rows = [
        ["Status / mode", f"{m['status']} / {m['mode']}"],
        ["Started (UTC)", m["started_utc"]],
        ["Finished (UTC)", m["finished_utc"]],
        ["Python / torch", f"{env['python']} / {env['torch']}"],
        ["CUDA / GPU", f"{env['cuda_available']} / {env['gpu']}"],
        ["NumPy / SciPy / sklearn", f"{env['numpy']} / {env['scipy']} / {env['sklearn']}"],
        ["Git commit at start", env["git_commit"]],
        ["Dataset SHA-256", m["data"]["sha256"]],
        ["Max epochs / patience", f"{m['max_epochs']} / {m['hyperparameters']['patience']}"],
    ]
    return "## 1. Stage 1 training run\n\n" + table(["Item", "Value"], rows)


def section_selection(cal: dict) -> str:
    sel = cal["selection"]
    rows = []
    for rank, name in enumerate(sel["ranking"], 1):
        rows.append([
            rank, name, f"{sel['means'][name]:.5f}", n_components(BY_NAME[name]),
            "selected" if name == sel["chosen"] else "",
        ])
    text = table(["Rank", "Configuration", "Mean DS1 val 4F1", "Components", ""], rows)
    text += (f"\n\nTop-two gap: {sel['top_two_gap']:.5f}. "
             f"Rule applied: {sel['rule']}.")
    return "## 2. Selection (PREREG 7.1, DS1 validation only)\n\n" + text


def section_calibration(cal: dict) -> str:
    rows = []
    for p in cal["per_seed"]:
        vu, vc = p["val_uncalibrated"], p["val_calibrated"]
        rows.append([
            p["seed"],
            f"{p['T']:.4f}",
            str(p["T_at_bound"]),
            str(p["bias"]),
            f"{p['feasible_points']} / 1331",
            str(p["constraint_not_met"]),
            f"{vu['S_recall']:.3f} -> {vc['S_recall']:.3f}",
            f"{vu['V_recall']:.3f} -> {vc['V_recall']:.3f}",
            f"{vu['macro_f1_4']:.4f} -> {vc['macro_f1_4']:.4f}",
        ])
    header = ["Seed", "T", "T at bound", "Bias [N,S,V,F,Q]", "Feasible",
              "Fallback used", "Val S recall (uncal -> cal)",
              "Val V recall (uncal -> cal)", "Val 4F1 (uncal -> cal)"]
    return "## 3. Calibration per seed (PREREG 7.2-7.3, DS1 validation only)\n\n" + table(header, rows)


def row_metrics(label: str, s: dict) -> list:
    return [
        label,
        ms_dict(s["macro_f1_4"]),
        ms_dict(s["S_recall"]),
        ms_dict(s["V_recall"]),
        ms_dict(s["acc_4class_masked"]),
        ms_dict(s["macro_f1_5"]),
        ms_dict(s["acc_5class"]),
        ms_dict(s["q_predicted_for_nonq"], 1),
    ]


def section_ds2_summary(ds2: dict, chosen: str) -> str:
    rows = []
    for cfg in EXPERIMENTS:
        label = cfg["name"] + (" (selected)" if cfg["name"] == chosen else "")
        rows.append(row_metrics(label, ds2["summary"][cfg["name"]]["uncalibrated"]))
    rows.append(row_metrics(f"{chosen} (calibrated)", ds2["summary"][chosen]["calibrated"]))
    header = ["Configuration", "4-class macro-F1", "S recall", "V recall",
              "Acc (4-class, Q removed)", "5-class macro-F1", "Acc (5-class)",
              "Q predicted for non-Q"]
    return ("## 4. DS2 summary (re-evaluation, PREREG Section 0)\n\n"
            + table(header, rows))


def section_hypotheses(ds2: dict) -> str:
    h1, h2 = ds2["H1"], ds2["H2"]
    ba = h1["B_minus_A_S_recall"]
    dc = h1["D_minus_C_S_recall"]
    rows = []
    for i, s in enumerate(SEEDS):
        rows.append([s, f"{ba['diffs_per_seed'][i]:+.4f}", f"{dc['diffs_per_seed'][i]:+.4f}",
                     f"{h2['diffs_per_seed'][i]:+.4f}"])
    rows.append(["Mean", f"{ba['mean_diff']:+.4f}", f"{dc['mean_diff']:+.4f}",
                 f"{h2['mean_diff']:+.4f}"])
    rows.append(["Positive seeds", f"{ba['positive_seeds']}/5", f"{dc['positive_seeds']}/5",
                 f"{h2['positive_seeds']}/5"])
    rows.append(["Supported", str(ba["supported"]), str(dc["supported"]), str(h2["supported"])])
    header = ["Seed", "H1: S recall, B - A", "H1: S recall, D - C",
              "H2: 4F1, calibrated - uncalibrated (D)"]
    return "## 5. Hypotheses (paired by seed)\n\n" + table(header, rows)


def section_per_class(ds2: dict, chosen: str) -> str:
    rows = []
    for variant in ["uncalibrated", "calibrated"]:
        for k, cls in enumerate(["N", "S", "V", "F"]):
            cols = {
                key: [ds2["per_run"][run_name(chosen, s)][variant][key][k] for s in SEEDS]
                for key in ["precision_4", "recall_4", "f1_4"]
            }
            rows.append([variant, cls, ms(cols["precision_4"]), ms(cols["recall_4"]),
                         ms(cols["f1_4"])])
    header = ["Variant", "Class", "Precision", "Recall", "F1"]
    return ("## 6. Per-class results for the selected configuration (Q removed, DS2)\n\n"
            + table(header, rows))


def section_confusion(ds2: dict, chosen: str) -> str:
    blocks = []
    for variant in ["uncalibrated", "calibrated"]:
        mats = np.stack([
            np.asarray(ds2["per_run"][run_name(chosen, s)][variant]["confusion_5x5"])
            for s in SEEDS
        ])
        mean_counts = mats.mean(axis=0)
        rows = [[CLASS_NAMES[i]] + [f"{v:.1f}" for v in mean_counts[i]] for i in range(5)]
        blocks.append(f"**{variant}** (mean count per seed, DS2)\n\n"
                      + table(["true \\ predicted"] + CLASS_NAMES, rows))
    return ("## 7. Confusion matrices for the selected configuration\n\n"
            + "\n\n".join(blocks))


def section_pr_auc(ds2: dict, chosen: str) -> str:
    chance = ds2["chance_baselines_test"]
    rows = []
    for cls in CLASS_NAMES:
        u = ds2["summary"][chosen]["uncalibrated"]["pr_auc"][cls]
        rows.append([cls, f"{chance[cls]:.5f}", ms_dict(u)])
    text = table(["Class", "Chance PR-AUC (DS2 prevalence)", "PR-AUC (uncalibrated, T = 1)"], rows)
    text += ("\n\nThe calibrated row is not shown here. Its PR-AUC depends on the fitted "
             "temperature, so it is not directly comparable with the T = 1 values.")
    return "## 8. PR-AUC against chance (secondary, PREREG Section 5)\n\n" + text


def section_benchmark(bench: dict) -> str:
    res, p, art, par = bench["results"], bench["parameters"], bench["artifacts"], bench["parity"]

    rows = []
    for prec in ["fp32", "int8"]:
        for t in ["1", "6"]:
            s = res[prec][t]
            rows.append([prec.upper(), t, f"{s['median_ms']:.4f}", f"{s['std_ms_ddof1']:.4f}",
                         f"{s['p95_pooled_ms']:.4f}", s["n_calls_measured"]])
    latency = table(["Precision", "Threads (intra-op)", "Median ms", "Std ms (ddof=1)",
                     "p95 ms (pooled)", "Calls"], rows)

    ratios = table(["Threads", "INT8 / FP32 median"],
                   [[t, f"{res['int8'][t]['median_ms'] / res['fp32'][t]['median_ms']:.3f}"]
                    for t in ["1", "6"]])

    repeats = table(["Precision", "Threads", "Repeat medians (ms)"], [
        [prec.upper(), t, ", ".join(f"{v:.4f}" for v in res[prec][t]["per_repeat_median_ms"])]
        for prec in ["fp32", "int8"] for t in ["1", "6"]
    ])

    params = table(["Item", "Value"], [
        ["Total parameters (FP32 model)", f"{p['total']:,}"],
        ["Parameters in nn.Linear (quantized)", f"{p['linear_quantized']:,} "
                                                f"({p['linear_share'] * 100:.2f}%)"],
        ["Other parameters (stay FP32)", f"{p['conv_bn_and_other']:,}"],
        ["INT8 Linear modules", p["int8_linear_modules"]],
        ["FP32 TorchScript size (bytes)", f"{art['fp32']['bytes']:,}"],
        ["INT8 TorchScript size (bytes)", f"{art['int8']['bytes']:,}"],
        ["INT8 size change", f"{(art['int8']['bytes'] - art['fp32']['bytes']) / art['fp32']['bytes'] * 100:+.2f}%"],
    ])

    parity = table(["Check", "Value"], [
        ["Inputs (n)", par["n"]],
        ["FP32 eager vs TorchScript, max |logit diff|", par["fp32_eager_vs_torchscript_max_abs_logit_diff"]],
        ["INT8 eager vs TorchScript, max |logit diff|", par["int8_eager_vs_torchscript_max_abs_logit_diff"]],
        ["INT8 vs FP32 top-1 agreement", par["int8_vs_fp32_top1_agreement"]],
        ["Predicted class counts (FP32)", par["predicted_class_counts_fp32"]],
        ["Predicted class counts (INT8)", par["predicted_class_counts_int8"]],
    ])

    env = bench["environment"]
    setup = table(["Item", "Value"], [
        ["CPU", bench["cpu"]["name"]],
        ["Logical cores", bench["cpu"]["logical_cores"]],
        ["Platform", bench["cpu"]["platform"]],
        ["Torch / quantized engine", f"{env['torch']} / {bench['results']['int8']['1']['engine']}"],
        ["Run notes", bench["notes"]],
        ["Input file SHA-256", bench["inputs"]["sha256"]],
        ["Scope", bench["scope"]],
    ])

    return ("## 9. CPU proxy benchmark (PREREG Section 8)\n\n"
            "### Setup\n\n" + setup + "\n\n"
            "### Latency (model forward per beat)\n\n" + latency + "\n\n"
            "### INT8 / FP32 ratio\n\n" + ratios + "\n\n"
            "### Repeat medians\n\n" + repeats + "\n\n"
            "### Parameters and artifacts\n\n" + params + "\n\n"
            "### Parity checks (no labels used)\n\n" + parity)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    cal_path = CAL_DIR / "calibration.json"
    ds2_path = CAL_DIR / "ds2_results.json"
    bench_path = BENCH_DIR / "benchmark_summary.json"
    manifest_path = STAGE1_DIR / "run_manifest.json"

    cal = load(cal_path)
    ds2 = load(ds2_path)
    bench = load(bench_path)
    manifest = load(manifest_path)
    check_integrity(cal_path, cal, ds2, bench, manifest_path)

    chosen = cal["selected_configuration"]
    sections = [
        section_stage1(manifest),
        section_selection(cal),
        section_calibration(cal),
        section_ds2_summary(ds2, chosen),
        section_hypotheses(ds2),
        section_per_class(ds2, chosen),
        section_confusion(ds2, chosen),
        section_pr_auc(ds2, chosen),
        section_benchmark(bench),
    ]
    text = "# V2 report tables (generated, read-only)\n\n" + "\n\n".join(sections) + "\n"

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORT_DIR / "report_tables.md"
    out.write_text(text, encoding="utf-8")
    print(f"Written: {out}")


if __name__ == "__main__":
    main()