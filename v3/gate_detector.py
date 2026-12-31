"""DS1-Val detector gate (decision_log D0.7 section 4, window from D0.9).

Uses only MIT-BIH DS1-Val. INCART is never touched. Run once:
  python v3/gate_detector.py
"""
import contextlib
import inspect
import io
import json
import pathlib
import sys

import numpy as np
import wfdb
from wfdb import processing

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "v3_data" / "mitdb_val"
OUT = ROOT / "v3" / "results"
RECORDS = ["114", "124", "205", "220", "223"]
BEATS = set("NLRBAaJSVrFejnE/fQ?")  # beat annotations; rhythm and noise marks are excluded
WINDOW = 55  # compare() matches |difference| < 55, so up to 54 samples = 150 ms at 360 Hz
THRESHOLD = 0.99


def main():
    result_file = OUT / "detector_gate.json"
    if result_file.exists():
        sys.exit("STOPPED: the gate result already exists. It is run only once.")
    if not all((DATA / f"{r}.dat").exists() for r in RECORDS):
        wfdb.dl_database("mitdb", str(DATA), records=RECORDS, annotators=["atr"])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "comparator_source.txt").write_text(inspect.getsource(processing.Comparator), encoding="utf-8")

    rows, total = [], np.zeros(3, dtype=int)
    for name in RECORDS:
        rec = wfdb.rdrecord(str(DATA / name))
        ann = wfdb.rdann(str(DATA / name), "atr")
        if rec.fs != 360:
            sys.exit(f"STOPPED: {name} is not 360 Hz")
        signal = rec.p_signal[:, rec.sig_name.index("MLII")]  # by name: 114 lists V5 first
        ref = np.array([s for s, c in zip(ann.sample, ann.symbol) if c in BEATS], dtype=int)
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            det = np.asarray(processing.xqrs_detect(signal, fs=360, learn=True, verbose=True), dtype=int)
        cmp = processing.compare_annotations(ref, det, WINDOW)
        counts = np.array([cmp.tp, cmp.fp, cmp.fn], dtype=int)
        total += counts
        tp, fp, fn = (int(v) for v in counts)
        rows.append({"record": name, "reference": len(ref), "detected": len(det), "tp": tp, "fp": fp,
                     "fn": fn, "sensitivity": tp / (tp + fn), "ppv": tp / (tp + fp),
                     "detector_log": log.getvalue()})
        print(f"{name}: sensitivity {tp / (tp + fn):.4f} | PPV {tp / (tp + fp):.4f}")

    tp, fp, fn = (int(v) for v in total)
    sens, ppv = tp / (tp + fn), tp / (tp + fp)
    passed = sens >= THRESHOLD and ppv >= THRESHOLD
    result = {"records": rows, "pooled": {"tp": tp, "fp": fp, "fn": fn, "sensitivity": sens, "ppv": ppv},
              "threshold": THRESHOLD, "window_width": WINDOW, "input": "raw MLII, 360 Hz, unfiltered",
              "passed": bool(passed), "wfdb": wfdb.__version__}
    result_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nPOOLED sensitivity {sens:.4f} | PPV {ppv:.4f} | GATE {'PASSED' if passed else 'FAILED'}")


if __name__ == "__main__":
    main()
