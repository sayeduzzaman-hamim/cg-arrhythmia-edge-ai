"""Train the two V3 arms (FULL, NoPostRR) with the locked V2 model D recipe.

MIT-BIH DS1 only. DS2 is dropped right after loading. INCART is never read.
  python v3/train_v3.py --smoke     pipeline test: 2 epochs, 1 seed, subset
  python v3/train_v3.py             official run: clean git tree, 10 seeds
  python v3/train_v3.py --resume    continue an interrupted official run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

V3 = Path(__file__).resolve().parent
ROOT = V3.parent
sys.path.insert(0, str(ROOT / "v2"))
sys.path.insert(0, str(V3))

import common  # noqa: E402
from calibrate_and_eval import fit_temperature  # noqa: E402
from preprocess import apply_arm  # noqa: E402
from train_ablation import git_tree_is_dirty, save_run, train_one_run  # noqa: E402

SEEDS = [42, 123, 456, 789, 2024, 7, 31, 101, 314, 999]
ARMS = ["FULL", "NoPostRR"]
CODE = [V3 / "train_v3.py", V3 / "preprocess.py", ROOT / "v2" / "common.py",
        ROOT / "v2" / "train_ablation.py", ROOT / "v2" / "calibrate_and_eval.py"]


def fingerprint():
    h = hashlib.sha256()
    for p in CODE:
        h.update(p.read_bytes())
    return h.hexdigest().upper()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    if not args.smoke and git_tree_is_dirty():
        raise SystemExit("Commit all tracked changes before the official run.")

    out = ROOT / "v3_artifacts" / ("smoke" if args.smoke else "train")
    paths = {"root": out, "checkpoints": out / "checkpoints",
             "val_logits": out / "val_logits", "runs": out / "runs"}
    if (out / "start.json").exists() and not (args.resume or args.smoke):
        raise SystemExit(f"{out} already holds a run. Use --resume.")
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)

    code = fingerprint()
    if args.resume and (out / "start.json").exists():
        if json.loads((out / "start.json").read_text(encoding="utf-8"))["code"] != code:
            raise SystemExit("The code changed since this run started.")
    common.save_json({"code": code, "environment": common.environment_info()}, out / "start.json")

    ds = common.load_dataset()
    splits = ds["splits"]
    del splits["test"]  # DS2 is not used in V3 training
    class_w = common.class_weights_from_counts(np.bincount(splits["train"]["y"], minlength=common.N_CLASSES))

    seeds, epochs = SEEDS, common.MAX_EPOCHS
    if args.smoke:
        seeds, epochs = SEEDS[:1], 2
        idx = np.sort(np.random.default_rng(0).choice(len(splits["train"]["y"]), 3000, replace=False))
        splits["train"] = {k: v[idx] for k, v in splits["train"].items()}

    runs = []
    for arm in ARMS:
        arm_splits = {k: {"X": v["X"], "RR": apply_arm(v["RR"], arm), "y": v["y"]} for k, v in splits.items()}
        cfg = {"name": f"V3_{arm}", "use_rr": True, "use_se": False, "gamma": 2.0}
        for seed in seeds:
            name = f"{cfg['name']}_seed{seed}"
            path = paths["runs"] / f"{name}.json"
            run = json.loads(path.read_text(encoding="utf-8")) if path.exists() and not args.smoke else {}
            if "temperature" not in run:
                print(f"\n=== {name} ===", flush=True)
                res = train_one_run(cfg, seed, arm_splits, class_w, epochs)
                run = save_run(cfg, seed, res, paths)
                run["temperature"], run["temperature_at_bound"] = fit_temperature(res["val_logits"], res["val_y"])
                common.save_json(run, path)
            runs.append({k: run[k] for k in ("name", "seed", "params", "best_epoch", "best_val_macro_f1_4",
                                             "temperature", "temperature_at_bound", "checkpoint_sha256")})
            print(f"done {name} | DS1 val 4F1 {run['best_val_macro_f1_4']:.4f} | T {run['temperature']:.3f}", flush=True)

    manifest = {"mode": "smoke" if args.smoke else "official", "code_fingerprint": code,
                "data_sha256": common.DATA_SHA256, "rr_mean": ds["rr_mean"], "rr_std": ds["rr_std"],
                "class_weights": class_w, "environment": common.environment_info(), "runs": runs}
    dest = out / "train_manifest.json" if args.smoke else V3 / "results" / "train_manifest.json"
    common.save_json(manifest, dest)
    print(f"\n{len(runs)} runs complete. Manifest: {dest}")


if __name__ == "__main__":
    main()
