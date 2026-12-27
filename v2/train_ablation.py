"""Stage 1 of the V2 pipeline: train configurations A-E over the locked seeds.

Follows v2/PREREG_V2.md Sections 6 and 9. Its output is the input to Section 7.1.

This script
- trains each configuration and seed with the locked recipe,
- early-stops on DS1 validation 4-class macro-F1 (the locked Section 4 formula),
- keeps the best checkpoint and saves its DS1 validation logits,
- writes one JSON per run and a run manifest. The manifest logs the chance
    baseline for PR-AUC (class prevalence) for every split (Section 5).

This script never evaluates DS2 (test). DS2 is used only by the next stage,
calibrate_and_eval.py, after the configuration and the bias are fixed.

Run from the repository root:
  python v2/train_ablation.py            official run: clean git tree, all configs, all seeds
  python v2/train_ablation.py --resume   continue an interrupted official run
  python v2/train_ablation.py --smoke    pipeline test only: separate folder, never use for results
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from common import (
    ARTIFACT_DIR,
    CLASS_NAMES,
    DATA_PATH,
    DATA_SHA256,
    DEVICE,
    EVAL_BATCH,
    EXPERIMENTS,
    MAX_EPOCHS,
    N_CLASSES,
    PATIENCE,
    REPO_ROOT,
    SEEDS,
    TRAIN_BATCH,
    NormalizedFocalLoss,
    build_model,
    class_weights_from_counts,
    count_params,
    environment_info,
    full_metrics,
    load_dataset,
    make_eval_loader,
    make_train_loader,
    predict_labels,
    predict_logits,
    primary_scores,
    save_json,
    set_seed,
    sha256_file,
)

# Locked training recipe (PREREG Section 6).
LR = 1e-3
WEIGHT_DECAY = 1e-4
ETA_MIN = 1e-5
GRAD_CLIP_NORM = 1.0

# Commit that locked v2/PREREG_V2.md (PREREG Section 9).
LOCK_COMMIT = "141e98e72ca8462c10a47b7b93b48bc0ffb6cfdf"

SMOKE_EPOCHS = 2
SMOKE_TRAIN_BEATS = 3000
SMOKE_SEED = SEEDS[0]

OFFICIAL_RUN_DIR = ARTIFACT_DIR / "train_ablation"
SMOKE_RUN_DIR = ARTIFACT_DIR / "smoke_train_ablation"
CODE_FILES = [Path(__file__).resolve(), Path(__file__).resolve().parent / "common.py"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def git_tree_is_dirty() -> bool:
    """True if tracked files differ from HEAD. Untracked files (such as __pycache__) are ignored."""
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=REPO_ROOT, capture_output=True, text=True, check=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit("git is required for an official run.") from exc
    return bool(out.stdout.strip())


def code_fingerprint() -> str:
    """Hash of this script and common.py. A resumed run must use the same code."""
    h = hashlib.sha256()
    for path in CODE_FILES:
        h.update(path.read_bytes())
    return h.hexdigest().upper()


def prevalence_table(y: np.ndarray) -> dict:
    """Class counts and prevalence. Prevalence is the chance baseline for PR-AUC (PREREG Section 5)."""
    counts = np.bincount(y, minlength=N_CLASSES)
    n = int(len(y))
    return {
        "n": n,
        "counts": {name: int(c) for name, c in zip(CLASS_NAMES, counts)},
        "chance_pr_auc": {name: float(c) / n for name, c in zip(CLASS_NAMES, counts)},
    }


def select_configs(only: str) -> list[dict]:
    if not only:
        return list(EXPERIMENTS)
    known = {c["name"]: c for c in EXPERIMENTS}
    wanted = [w.strip() for w in only.split(",") if w.strip()]
    unknown = [w for w in wanted if w not in known]
    if unknown:
        raise SystemExit(f"Unknown configuration(s): {unknown}. Known: {list(known)}")
    return [known[w] for w in wanted]


def run_paths(smoke: bool) -> dict:
    root = SMOKE_RUN_DIR if smoke else OFFICIAL_RUN_DIR
    paths = {
        "root": root,
        "checkpoints": root / "checkpoints",
        "val_logits": root / "val_logits",
        "runs": root / "runs",
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths


def load_run(root: Path, name: str) -> dict:
    return json.loads((root / "runs" / f"{name}.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Training (same steps as v2_02)
# ---------------------------------------------------------------------------
def _train_epoch(model, loader, criterion, optimizer) -> float:
    model.train()
    total, n = 0.0, 0
    for xb, rrb, yb in loader:
        xb, rrb, yb = xb.to(DEVICE), rrb.to(DEVICE), yb.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(xb, rrb), yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
        optimizer.step()
        total += float(loss.item()) * len(yb)
        n += len(yb)
    return total / n


def train_one_run(cfg: dict, seed: int, splits: dict, class_w: np.ndarray, max_epochs: int) -> dict:
    set_seed(seed)
    tr, va = splits["train"], splits["val"]
    train_loader = make_train_loader(tr["X"], tr["RR"], tr["y"], seed)
    val_loader = make_eval_loader(va["X"], va["RR"], va["y"])

    model = build_model(use_rr=cfg["use_rr"], use_se=cfg["use_se"])
    criterion = NormalizedFocalLoss(class_w, gamma=cfg["gamma"]).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_epochs, eta_min=ETA_MIN
    )

    best_val_f1, best_epoch, best_state = -1.0, 0, None
    no_improve, epoch_log = 0, []
    t0 = time.time()

    for epoch in range(1, max_epochs + 1):
        train_loss = _train_epoch(model, train_loader, criterion, optimizer)
        scheduler.step()

        val_logits, val_y = predict_logits(model, val_loader)
        val_f1 = primary_scores(val_y, predict_labels(val_logits))["macro_f1_4"]
        epoch_log.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_macro_f1_4": val_f1,
            "lr": optimizer.param_groups[0]["lr"],
        })
        print(f"    epoch {epoch:2d} | loss {train_loss:.4f} | DS1 val 4F1 {val_f1:.4f}", flush=True)

        if val_f1 > best_val_f1:  # strict improvement, as in v2_02
            best_val_f1, best_epoch = val_f1, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                break

    # Restore the best checkpoint and check that it reproduces its tracked score.
    model.load_state_dict(best_state)
    val_logits, val_y = predict_logits(model, val_loader)
    val_metrics = full_metrics(val_logits, val_y)
    if abs(val_metrics["macro_f1_4"] - best_val_f1) > 1e-12:
        raise RuntimeError("Restored checkpoint does not reproduce its tracked validation score.")

    return {
        "best_state": best_state,
        "best_epoch": best_epoch,
        "epochs_run": len(epoch_log),
        "best_val_macro_f1_4": best_val_f1,
        "val_logits": val_logits,
        "val_y": val_y,
        "val_metrics": val_metrics,
        "params": count_params(model),
        "train_seconds": time.time() - t0,
        "epoch_log": epoch_log,
    }


def save_run(cfg: dict, seed: int, res: dict, paths: dict) -> dict:
    name = f"{cfg['name']}_seed{seed}"

    ckpt_path = paths["checkpoints"] / f"{name}.pt"
    torch.save({
        "state_dict": res["best_state"],
        "config": cfg,
        "seed": seed,
        "best_epoch": res["best_epoch"],
        "best_val_macro_f1_4": res["best_val_macro_f1_4"],
    }, ckpt_path)

    logits_path = paths["val_logits"] / f"{name}.npz"
    np.savez(logits_path, logits=res["val_logits"], y=res["val_y"])

    # The run JSON is written last, so an interrupted run is retried on --resume.
    run = {
        "name": name,
        "config": cfg,
        "seed": seed,
        "params": res["params"],
        "best_epoch": res["best_epoch"],
        "epochs_run": res["epochs_run"],
        "best_val_macro_f1_4": res["best_val_macro_f1_4"],
        "val_metrics": res["val_metrics"],
        "epoch_log": res["epoch_log"],
        "train_seconds": round(res["train_seconds"], 1),
        "checkpoint": str(ckpt_path.relative_to(paths["root"])),
        "checkpoint_sha256": sha256_file(ckpt_path),
        "val_logits": str(logits_path.relative_to(paths["root"])),
        "val_logits_sha256": sha256_file(logits_path),
    }
    save_json(run, paths["runs"] / f"{name}.json")
    return run


# ---------------------------------------------------------------------------
# Manifest and summary
# ---------------------------------------------------------------------------
def build_manifest(mode, configs, seeds, max_epochs, fingerprint, split_info, class_w, rr_mean, rr_std) -> dict:
    return {
        "stage": "train_ablation",
        "mode": mode,
        "status": "running",
        "started_utc": utc_now(),
        "finished_utc": None,
        "prereg": {"file": "v2/PREREG_V2.md", "lock_commit": LOCK_COMMIT},
        "environment": environment_info(),
        "code_fingerprint_sha256": fingerprint,
        "data": {"file": str(DATA_PATH.relative_to(REPO_ROOT)), "sha256": DATA_SHA256},
        "splits": split_info,
        "class_weights": class_w.tolist(),
        "rr_scaler": {"mean": rr_mean.tolist(), "std": rr_std.tolist()},
        "hyperparameters": {
            "optimizer": "AdamW",
            "lr": LR,
            "weight_decay": WEIGHT_DECAY,
            "scheduler": "CosineAnnealingLR",
            "T_max": max_epochs,
            "eta_min": ETA_MIN,
            "grad_clip_norm": GRAD_CLIP_NORM,
            "train_batch": TRAIN_BATCH,
            "eval_batch": EVAL_BATCH,
            "max_epochs": max_epochs,
            "patience": PATIENCE,
            "early_stop_metric": "DS1 validation macro_f1_4 (PREREG Section 4), strict improvement",
        },
        "max_epochs": max_epochs,
        "configs": [c["name"] for c in configs],
        "seeds": seeds,
        "validation_summary": None,
    }


def check_resume_compatible(manifest, fingerprint, configs, seeds, max_epochs) -> None:
    if manifest["code_fingerprint_sha256"] != fingerprint:
        raise SystemExit("The code changed since this run started. Start a new run folder.")
    if manifest["max_epochs"] != max_epochs or manifest["seeds"] != seeds:
        raise SystemExit("Epochs or seeds differ from the earlier run. Start a new run folder.")
    if manifest["configs"] != [c["name"] for c in configs]:
        raise SystemExit("Configurations differ from the earlier run. Use the same --only, or start a new folder.")


def summarise_validation(configs, seeds, root: Path) -> dict:
    """DS1 validation only. Mean and sample standard deviation (ddof=1) over seeds."""
    summary = {}
    for cfg in configs:
        vals = [load_run(root, f"{cfg['name']}_seed{s}")["best_val_macro_f1_4"] for s in seeds]
        arr = np.asarray(vals, dtype=np.float64)
        summary[cfg["name"]] = {
            "per_seed": vals,
            "mean": float(arr.mean()),
            "std_sample_ddof1": float(arr.std(ddof=1)) if len(arr) > 1 else None,
        }
    return summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="V2 stage 1: train configurations A-E.")
    p.add_argument("--smoke", action="store_true",
                   help="pipeline test only: 2 epochs, 1 seed, subset of DS1 Train, separate folder")
    p.add_argument("--resume", action="store_true",
                   help="continue an interrupted run in the same folder")
    p.add_argument("--only", default="",
                   help="comma-separated configuration names (smoke runs only)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    smoke = args.smoke

    if not smoke and args.only:
        raise SystemExit("An official run must include all five configurations. Use --smoke for a subset.")
    if not smoke and git_tree_is_dirty():
        raise SystemExit("Tracked files have uncommitted changes. Commit the code before an official run.")

    configs = select_configs(args.only)
    seeds = [SMOKE_SEED] if smoke else list(SEEDS)
    max_epochs = SMOKE_EPOCHS if smoke else MAX_EPOCHS
    fingerprint = code_fingerprint()
    paths = run_paths(smoke)

    print(f"Device: {DEVICE}")
    print(f"Mode: {'smoke' if smoke else 'official'} | configs: {[c['name'] for c in configs]} "
          f"| seeds: {seeds} | max epochs: {max_epochs}")

    ds = load_dataset()
    splits = ds["splits"]
    # Class weights and chance baselines come from the full DS1 Train and the full splits.
    class_w = class_weights_from_counts(np.bincount(splits["train"]["y"], minlength=N_CLASSES))
    split_info = {name: prevalence_table(sp["y"]) for name, sp in splits.items()}

    if smoke:
        rng = np.random.default_rng(0)
        idx = np.sort(rng.choice(len(splits["train"]["y"]), size=SMOKE_TRAIN_BEATS, replace=False))
        splits["train"] = {k: v[idx] for k, v in splits["train"].items()}

    manifest_path = paths["root"] / "run_manifest.json"
    if manifest_path.exists():
        if not args.resume:
            raise SystemExit(f"{manifest_path} already exists. Use --resume, or move the folder away.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        check_resume_compatible(manifest, fingerprint, configs, seeds, max_epochs)
        print("Resuming an earlier run in the same folder.")
    else:
        if args.resume:
            print("No earlier run found. Starting a new one.")
        manifest = build_manifest(
            "smoke" if smoke else "official", configs, seeds, max_epochs,
            fingerprint, split_info, class_w, ds["rr_mean"], ds["rr_std"],
        )
        save_json(manifest, manifest_path)

    for cfg in configs:
        for seed in seeds:
            name = f"{cfg['name']}_seed{seed}"
            if (paths["runs"] / f"{name}.json").exists():
                print(f"[skip] {name}: already finished")
                continue
            print(f"\n=== {name} ===", flush=True)
            res = train_one_run(cfg, seed, splits, class_w, max_epochs)
            run = save_run(cfg, seed, res, paths)
            print(f"  done {name} | best epoch {run['best_epoch']} | "
                  f"DS1 val 4F1 {run['best_val_macro_f1_4']:.4f} | "
                  f"params {run['params']:,} | {run['train_seconds']} s", flush=True)

    summary = summarise_validation(configs, seeds, paths["root"])
    print("\nDS1 validation 4-class macro-F1 (best checkpoints):")
    for name, s in summary.items():
        std = "n/a" if s["std_sample_ddof1"] is None else f"{s['std_sample_ddof1']:.4f}"
        print(f"  {name:16s} mean {s['mean']:.4f} | std {std}")

    manifest["status"] = "complete"
    manifest["finished_utc"] = utc_now()
    manifest["validation_summary"] = summary
    save_json(manifest, manifest_path)
    save_json(summary, paths["root"] / "validation_summary.json")
    print(f"\nManifest: {manifest_path}")


if __name__ == "__main__":
    main()