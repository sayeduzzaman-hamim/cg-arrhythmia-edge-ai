"""Paper figures and tables from the official result file. Reads only; runs no model.
Run from the repository root:  python paper/make_paper_assets.py"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = json.loads(pathlib.Path("v3/results/incart_results.json").read_text(encoding="utf-8"))
M = json.loads(pathlib.Path("v3/results/train_manifest.json").read_text(encoding="utf-8"))
FIG, TAB = pathlib.Path("paper/figures"), pathlib.Path("paper/tables")
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

ARMS, CLASSES = ["FULL", "NoPostRR"], ["N", "S", "V", "F"]
COL = {"FULL": "#0072B2", "NoPostRR": "#E69F00"}
plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=300)
    plt.close(fig)


def table(name, title, head, rows):
    lines = [f"# {title}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    (TAB / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def f3(x):
    return f"{x:.3f}"


def ci(r):
    return f"{r['d']:+.4f} [{r['low']:+.4f}, {r['high']:+.4f}]"


# Fig 1: the two confirmatory effects
fig, axes = plt.subplots(2, 1, figsize=(3.5, 2.6))
for ax, key, label, thr in ((axes[0], "H1", "H1: macro-F1, FULL - NoPostRR", 0.02),
                            (axes[1], "H2", "H2: ECE, scaled - unscaled", -0.01)):
    r = R[key]
    ax.errorbar(r["d"], 0, xerr=[[r["d"] - r["low"]], [r["high"] - r["d"]]], fmt="o", color="k", capsize=3)
    ax.axvline(0, color="grey", lw=0.8)
    ax.axvline(thr, color="#D55E00", lw=0.8, ls="--")
    ax.set_yticks([])
    ax.set_xlabel(label + " (97.5% interval)")
save(fig, "fig1_primary_effects")

# Fig 2: H1 per seed
seeds = [r["seed"] for r in M["runs"] if "NoPostRR" not in r["name"]]
d = np.array(R["H1"]["per_seed"])
fig, ax = plt.subplots(figsize=(3.5, 2.2))
ax.bar(range(len(d)), d, color=np.where(d >= 0, COL["FULL"], COL["NoPostRR"]))
ax.axhline(0, color="k", lw=0.8)
ax.axhline(d.mean(), color="k", lw=0.8, ls="--")
ax.set_xticks(range(len(d)), [str(s) for s in seeds], rotation=45)
ax.set_xlabel("Training seed (dashed line: mean)")
ax.set_ylabel("Macro-F1 difference")
save(fig, "fig2_h1_per_seed")

# Fig 3: per-class results
fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.2), sharey=True)
x = np.arange(4)
for ax, key, name in zip(axes, ("se", "ppv", "f1"), ("Sensitivity", "Positive predictivity", "F1")):
    for i, arm in enumerate(ARMS):
        ax.bar(x + (i - 0.5) * 0.38, [R["per_class"][arm][c][key] for c in CLASSES], 0.38, color=COL[arm], label=arm)
    ax.set_xticks(x, CLASSES)
    ax.set_title(name)
    ax.set_ylim(0, 1.25)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
axes[0].legend(frameon=False, ncol=2, loc="upper center")
save(fig, "fig3_per_class")

# Fig 4: per-patient difference
p = {a: np.array(R["per_patient_macro_f1_4"][a]) for a in ARMS}
diff = np.sort(p["FULL"] - p["NoPostRR"])
fig, ax = plt.subplots(figsize=(3.5, 2.2))
ax.bar(range(len(diff)), diff, color=np.where(diff >= 0, COL["FULL"], COL["NoPostRR"]))
ax.axhline(0, color="k", lw=0.8)
ax.set_xlabel(f"Patients, sorted ({(diff > 0).sum()} favour FULL, {(diff < 0).sum()} NoPostRR)")
ax.set_ylabel("Macro-F1 difference")
save(fig, "fig4_per_patient")

# Fig 5: calibration scores
names = ["FULL_raw", "FULL_cal", "NoPostRR_raw"]
labels = ["FULL", "FULL\nscaled", "NoPostRR"]
fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.0))
for ax, key, title in zip(axes, ("ece", "nll", "brier"), ("ECE", "NLL", "Brier score")):
    ax.bar(labels, [R["calibration"][n][key] for n in names], color=[COL["FULL"], "#56B4E9", COL["NoPostRR"]])
    ax.set_title(title + " (lower is better)")
save(fig, "fig5_calibration")

CAPTIONS = [
    "# Figure captions",
    "",
    "Fig. 1. Confirmatory effects on INCART with 97.5% patient-bootstrap intervals. Solid line: zero. Dashed line: pre-declared threshold.",
    "Fig. 2. H1 difference (FULL minus NoPostRR, macro-F1) for each training seed; dashed line: mean.",
    "Fig. 3. Per-class sensitivity, positive predictivity and F1, mean of 10 seeds (descriptive).",
    "Fig. 4. Per-patient macro-F1 difference, mean of 10 seeds (descriptive). A class absent in a patient scores 0.",
    "Fig. 5. Calibration scores. Temperature was fitted on MIT-BIH DS1-Val for each seed (descriptive except ECE of FULL, H2).",
]
(FIG / "captions.md").write_text("\n".join(CAPTIONS) + "\n", encoding="utf-8")

# Tables
table("table1_data", "INCART beats", ["", "N", "S", "V", "F", "Q"],
      [["Reference"] + [int(v) for v in R["reference_beats_N_S_V_F_Q"]],
       ["Scored"] + [int(v) for v in R["scored_beats_N_S_V_F_Q"]]])
table("table2_primary", "Confirmatory results (97.5% patient bootstrap interval)",
      ["Hypothesis", "Estimate [interval]", "Across-seed 95% t-interval", "Pre-declared wording"],
      [[k, ci(R[k]), f"[{R[k]['seed_t_low']:+.4f}, {R[k]['seed_t_high']:+.4f}]", R[k]["wording"]] for k in ("H1", "H2")])
table("table3_per_class", "Per-class results, mean of 10 seeds (descriptive)",
      ["Class", "Support", "Patients", "Arm", "Se", "+P", "F1"],
      [[c, R["per_class"][a][c]["support"], R["per_class"][a][c]["patients_with_class"], a,
        f3(R["per_class"][a][c]["se"]), f3(R["per_class"][a][c]["ppv"]), f3(R["per_class"][a][c]["f1"])]
       for c in CLASSES for a in ARMS])
table("table4_secondary", "Secondary differences, FULL - NoPostRR (unadjusted 95%, descriptive)",
      ["Analysis", "Estimate [interval]"],
      [[n, ci(R["secondary_95"][k])] for k, n in (("NSV_macro_f1", "N/S/V macro-F1"), ("n_mapped_to_N", "n mapped to N"),
                                                  ("detector_matched", "Detector, matched beats"),
                                                  ("detector_end_to_end", "Detector, end to end"))])
table("table5_calibration", "Calibration", ["Model", "ECE", "NLL", "Brier"],
      [[l.replace("\n", " "), f3(R["calibration"][n]["ece"]), f3(R["calibration"][n]["nll"]),
        f3(R["calibration"][n]["brier"])] for n, l in zip(names, labels)])
det = R["detector"]
tp, fp, fn = (sum(r[k] for r in det) for k in ("tp", "fp", "fn"))
off = R["annotation_offset_ms"]
table("table6_detector", "Detector and annotation offset", ["Quantity", "Value"],
      [["Sensitivity", f"{tp / (tp + fn):.4f}"], ["Positive predictivity", f"{tp / (tp + fp):.4f}"],
       ["False detections", fp], ["Lowest record sensitivity",
        "{:.3f} ({})".format(*min((r["tp"] / r["reference"], r["record"]) for r in det))],
       ["Annotation offset, ms (5th / median / 95th)", f"{off['p5']:.1f} / {off['median']:.1f} / {off['p95']:.1f}"]])
print("Written:", len(list(FIG.glob("*.png"))), "figures and", len(list(TAB.glob("table*.md"))), "tables in paper/")
