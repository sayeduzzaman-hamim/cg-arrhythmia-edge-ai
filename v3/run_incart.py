"""V3 evaluation (PREREG_V3). One official run on INCART.

  python v3/run_incart.py --rehearsal   full pipeline on MIT-BIH DS1-Val posing as INCART
  python v3/run_incart.py               official run; needs PREREG_V3 and the OSF record

The rehearsal numbers have no scientific meaning.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import io
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

V3 = Path(__file__).resolve().parent
ROOT = V3.parent
sys.path.insert(0, str(ROOT / "v2"))
sys.path.insert(0, str(V3))

import torch  # noqa: E402
import wfdb  # noqa: E402
from wfdb import processing  # noqa: E402

import analysis as A  # noqa: E402
import common  # noqa: E402
import preprocess as P  # noqa: E402

ARMS = ["FULL", "NoPostRR"]
WINDOW = 55
BEATS = set("NLRBAaJSVrFejnE/fQ?")
FROZEN = ["v3/PREREG_V3.md", "v3/run_incart.py", "v3/analysis.py", "v3/preprocess.py", "v3/train_v3.py",
          "v3/results/train_manifest.json", "v3/results/detector_gate.json", "v2/common.py"]


def stop(msg):
    sys.exit("STOPPED: " + msg)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)


def check_registration():
    record = V3 / "OSF_REGISTRATION.txt"
    for f in FROZEN + ["v3/OSF_REGISTRATION.txt"]:
        if git("ls-files", "--error-unmatch", f).returncode:
            stop(f + " is not committed")
    if git("status", "--porcelain", "--untracked-files=no").stdout.strip():
        stop("there are uncommitted changes")
    info = dict(l.strip().split("=", 1) for l in record.read_text(encoding="utf-8-sig").splitlines() if "=" in l)
    if "osf.io" not in info.get("url", "") or not info.get("date") or not info.get("commit"):
        stop("OSF_REGISTRATION.txt needs url=, date= and commit=")
    if git("diff", "--quiet", info["commit"], "HEAD", "--", *FROZEN).returncode:
        stop("a frozen file differs from the registered commit")
    return info


def load_records(rehearsal):
    """Returns [(record, patient index, lead signal at 257 Hz, annotation samples, symbols)]."""
    out = []
    if rehearsal:
        names = json.loads((V3 / "results" / "detector_gate.json").read_text(encoding="utf-8"))["records"]
        for i, row in enumerate(names):
            path = str(ROOT / "v3_data" / "mitdb_val" / row["record"])
            rec, ann = wfdb.rdrecord(path), wfdb.rdann(path, "atr")
            sig = resample_poly(rec.p_signal[:, rec.sig_name.index("MLII")], 257, 360)
            samples = np.rint(np.asarray(ann.sample) * 257 / 360).astype(np.int64)
            keep = samples < len(sig) - 1
            out.append((row["record"], i, sig, samples[keep], [c for c, k in zip(ann.symbol, keep) if k]))
        return out

    data = ROOT / "v3_data" / "incart"
    expected = {l.split()[1]: l.split()[0].lower() for l in
                (V3 / "INCART_SHA256SUMS.txt").read_text(encoding="utf-8-sig").splitlines() if l.strip()}
    text = (V3 / "incart_raw_comments.txt").read_text(encoding="utf-8-sig")
    patient = {}
    for block in text.split("=== RECORD ")[1:]:
        patient[block.split()[0]] = int(re.search(r"^\s*patient\s+(\d+)", block, re.M).group(1))
    ids = sorted(set(patient.values()))
    if len(patient) != 75 or len(ids) != 32:
        stop(f"expected 75 records and 32 patients, got {len(patient)} and {len(ids)}")
    for name in sorted(patient):
        for ext in ("hea", "dat", "atr"):
            if sha(data / f"{name}.{ext}") != expected[f"{name}.{ext}"]:
                stop(f"hash mismatch: {name}.{ext}")
        rec, ann = wfdb.rdrecord(str(data / name)), wfdb.rdann(str(data / name), "atr")
        if rec.fs != 257:
            stop(name + " is not 257 Hz")
        sig = rec.p_signal[:, rec.sig_name.index("II")]
        out.append((name, ids.index(patient[name]), sig, np.asarray(ann.sample), list(ann.symbol)))
    return out


def true_counts(symbols):
    y = [P.LABEL[c] for c in symbols if c in P.LABEL]
    return np.bincount(y, minlength=5)[:5]


def build_sets(records):
    """All preprocessing and the detector run finish before any model is loaded."""
    sets = {k: {"X": [], "RR": [], "y": [], "pat": []} for k in ("annot", "nsens", "det")}
    n_pat = 1 + max(r[1] for r in records)
    reference = np.zeros((n_pat, 5))
    det_log = []
    for name, pat, lead, samples, symbols in records:
        if not np.all(np.isfinite(lead)):
            stop(name + ": non-finite signal values")
        raw = resample_poly(np.asarray(lead, dtype=np.float64), 360, 257)
        filtered = P.bandpass(raw)
        scaled = P.scale_indices(samples)
        P.check_alignment(samples, scaled, len(raw))
        beat = np.array([c in BEATS for c in symbols])
        ref, ref_sym = scaled[beat], [c for c, k in zip(symbols, beat) if k]
        reference[pat] += true_counts(ref_sym)

        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            det = np.asarray(processing.xqrs_detect(raw, fs=360, learn=True, verbose=True), dtype=int)
        cmp = processing.compare_annotations(ref, det, WINDOW)
        det_sym = ["n"] * len(det)  # unmatched detections shape RR but are not scored
        for r_i, d_i in enumerate(cmp.matching_sample_nums):
            if d_i >= 0:
                det_sym[d_i] = ref_sym[r_i]
        det_log.append({"record": name, "reference": len(ref), "detected": len(det), "tp": int(cmp.tp),
                        "fp": int(cmp.fp), "fn": int(cmp.fn),
                        "default_parameters_used": "default parameters" in log.getvalue()})

        variants = {"annot": (scaled, symbols),
                    "nsens": (scaled, ["N" if c == "n" else c for c in symbols]),
                    "det": (det, det_sym)}
        for key, (pos, sym) in variants.items():
            X, RR, y = P.extract_beats(filtered, pos, sym)
            s = sets[key]
            s["X"].append(X)
            s["RR"].append(RR)
            s["y"].append(y)
            s["pat"].append(np.full(len(y), pat))
    for s in sets.values():
        for k in s:
            s[k] = np.concatenate(s[k])
    return sets, reference, det_log, n_pat


def predict_all(sets, manifest, out):
    mean, std = np.asarray(manifest["rr_mean"], np.float32), np.asarray(manifest["rr_std"], np.float32)
    ckpts = ROOT / "v3_artifacts" / "train" / "checkpoints"
    for run in manifest["runs"]:  # verify every checkpoint before the first prediction
        if sha(ckpts / f"{run['name']}.pt").lower() != run["checkpoint_sha256"].lower():
            stop("checkpoint hash mismatch: " + run["name"])
    logits = {}
    for run in manifest["runs"]:
        arm = "NoPostRR" if "NoPostRR" in run["name"] else "FULL"
        cache = out / f"{run['name']}.npz"
        if not cache.exists():
            state = torch.load(ckpts / f"{run['name']}.pt", map_location=common.DEVICE, weights_only=False)
            model = common.build_model(use_rr=True, use_se=False)
            model.load_state_dict(state["state_dict"])
            result = {}
            for key, s in sets.items():
                RR = P.apply_arm((s["RR"] - mean) / std, arm)
                result[key], _ = common.predict_logits(model, common.make_eval_loader(s["X"], RR, s["y"]))
            np.savez(cache, **result)
        logits[(arm, run["seed"])] = dict(np.load(cache))
        print("predicted", run["name"], flush=True)
    return logits


def interval95(a, b, fn, w):
    ones = np.ones((1, a.shape[1]))
    d = float((A._metric(a, ones, fn) - A._metric(b, ones, fn)).mean())
    boot = (A._metric(a, w, fn) - A._metric(b, w, fn)).mean(axis=0)
    low, high = np.percentile(boot, (2.5, 97.5))
    return {"d": d, "low": float(low), "high": float(high)}


def nsv_f1(conf):
    c = np.array(conf, dtype=np.float64)
    c[..., 4, :] = 0
    tp = np.diagonal(c, axis1=-2, axis2=-1)[..., :3]
    den = c.sum(axis=-1)[..., :3] + c.sum(axis=-2)[..., :3]
    return np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0).mean(axis=-1)


def per_class(conf_seeds):
    rows = {}
    for i, name in enumerate("NSVF"):
        vals = []
        for conf in conf_seeds:
            c = conf.sum(axis=0).copy()
            c[4, :] = 0
            tp, support, predicted = c[i, i], c[i].sum(), c[:, i].sum()
            vals.append((tp / support if support else 0.0, tp / predicted if predicted else 0.0,
                         2 * tp / (support + predicted) if support + predicted else 0.0))
        se, ppv, f1 = np.mean(vals, axis=0)
        rows[name] = {"se": float(se), "ppv": float(ppv), "f1": float(f1),
                      "support": int(conf_seeds[0].sum(axis=0)[i].sum()),
                      "patients_with_class": int((conf_seeds[0][:, i].sum(axis=1) > 0).sum())}
    return rows


def evaluate(sets, reference, logits, manifest, n_pat):
    seeds = [r["seed"] for r in manifest["runs"] if "NoPostRR" not in r["name"]]
    temps = {r["seed"]: r["temperature"] for r in manifest["runs"] if "NoPostRR" not in r["name"]}
    w = A.patient_weights(n_pat)
    conf = {}
    for key in ("annot", "nsens", "det"):
        for arm in ARMS:
            s = sets[key]
            conf[key, arm] = np.stack([A.confusion_by_patient(s["y"], logits[arm, sd][key].argmax(1), s["pat"], n_pat)
                                       for sd in seeds])

    s = sets["annot"]
    ece = {}
    scores = {}
    for label, arm, use_t in (("FULL_raw", "FULL", False), ("FULL_cal", "FULL", True), ("NoPostRR_raw", "NoPostRR", False)):
        stats, nll, brier = [], [], []
        for sd in seeds:
            probs = A.softmax64(logits[arm, sd]["annot"], temps[sd] if use_t else 1.0)
            stats.append(A.ece_stats_by_patient(probs, s["y"], s["pat"], n_pat))
            keep = s["y"] != 4
            pk, yk = probs[keep], s["y"][keep]
            nll.append(-np.log(np.clip(pk[np.arange(len(yk)), yk], 1e-300, 1)).mean())
            brier.append(((pk - np.eye(5)[yk]) ** 2).sum(axis=1).mean())
        ece[label] = np.stack(stats)
        scores[label] = {"ece": float(np.mean([A.ece_from_stats(x.sum(axis=0)) for x in stats])),
                         "nll": float(np.mean(nll)), "brier": float(np.mean(brier))}

    f1 = A.macro_f1_from_confusion
    h1 = A.paired_difference(conf["annot", "FULL"], conf["annot", "NoPostRR"], f1, w)
    h1["wording"] = A.outcome_h1(h1["d"], h1["low"], h1["high"])
    h2 = A.paired_difference(ece["FULL_cal"], ece["FULL_raw"], A.ece_from_stats, w)
    h2["wording"] = A.outcome_h2(h2["d"], h2["low"], h2["high"])

    end_to_end = {}
    for arm in ARMS:
        c = conf["det", arm].copy()
        missed = reference[None, :, :4] - c[:, :, :4, :].sum(axis=-1)
        c[:, :, :4, 4] += missed  # a missed beat is a false negative of its class
        end_to_end[arm] = c

    def pair(table, fn=f1):
        return interval95(table["FULL"], table["NoPostRR"], fn, w)

    annot = {a: conf["annot", a] for a in ARMS}
    matched = {a: conf["det", a] for a in ARMS}
    return {
        "H1": h1, "H2": h2,
        "macro_f1_4": {a: float(np.mean([f1(c.sum(axis=0)) for c in conf["annot", a]])) for a in ARMS},
        "calibration": scores,
        "per_class": {a: per_class(conf["annot", a]) for a in ARMS},
        "secondary_95": {"NSV_macro_f1": pair(annot, nsv_f1),
                         "n_mapped_to_N": pair({a: conf["nsens", a] for a in ARMS}),
                         "detector_matched": pair(matched),
                         "detector_end_to_end": pair(end_to_end)},
        "per_patient_macro_f1_4": {a: f1(conf["annot", a]).mean(axis=0).tolist() for a in ARMS},
        "reference_beats_N_S_V_F_Q": reference.sum(axis=0).tolist(),
        "scored_beats_N_S_V_F_Q": conf["annot", "FULL"][0].sum(axis=(0, 2)).tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rehearsal", action="store_true")
    args = ap.parse_args()
    result = ROOT / "v3_artifacts" / "rehearsal" / "results.json" if args.rehearsal \
        else V3 / "results" / "incart_results.json"
    registration = None
    if not args.rehearsal:
        if result.exists():
            stop("the official result already exists")
        registration = check_registration()

    out = ROOT / "v3_artifacts" / ("rehearsal" if args.rehearsal else "incart")
    out.mkdir(parents=True, exist_ok=True)
    if args.rehearsal:
        for old in out.glob("*.npz"):
            old.unlink()
    with open(out / "attempts.log", "a", encoding="utf-8") as f:
        f.write(f"{dt.datetime.now(dt.timezone.utc).isoformat()} {git('rev-parse', 'HEAD').stdout.strip()}\n")

    manifest = json.loads((V3 / "results" / "train_manifest.json").read_text(encoding="utf-8"))
    sets, reference, det_log, n_pat = build_sets(load_records(args.rehearsal))
    print("preprocessing done:", {k: len(v["y"]) for k, v in sets.items()}, flush=True)
    logits = predict_all(sets, manifest, out)
    res = evaluate(sets, reference, logits, manifest, n_pat)
    res.update({"mode": "rehearsal" if args.rehearsal else "official", "registration": registration,
                "detector": det_log, "environment": common.environment_info(), "wfdb": wfdb.__version__})
    common.save_json(res, result)
    for h in ("H1", "H2"):
        r = res[h]
        print(f"{h}: d = {r['d']:+.4f}  97.5% interval [{r['low']:+.4f}, {r['high']:+.4f}]  {r['wording']}")
    print("macro-F1:", {k: round(v, 4) for k, v in res["macro_f1_4"].items()})
    print("Saved:", result)


if __name__ == "__main__":
    main()
