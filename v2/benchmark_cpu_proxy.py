"""Section 8 of v2/PREREG_V2.md: CPU proxy latency benchmark.

Measures single-beat inference latency on this PC's CPU for the seed-42 checkpoint
of the configuration selected in Section 7.1, in two forms:
- FP32 TorchScript (eval-mode model, traced)
- INT8 TorchScript (torch.ao dynamic quantization of nn.Linear layers only,
    onednn engine; convolution layers stay FP32)

This is a CPU proxy. It is not a microcontroller measurement, and it excludes
the wait for the next beat that post_rr requires on a real device.

Layout
  parent (default): verifies the chain of custody, builds the model, exports both
  TorchScript artifacts, runs parity checks, then runs four worker processes
  (fp32 and int8, each at 1 and 6 threads). Each worker is a fresh Python process.
  worker (--worker): loads one TorchScript artifact and times it. Labels are never read.

Run from the repository root:
  python v2/benchmark_cpu_proxy.py --notes "plugged in; high-performance power plan; browser closed"
  python v2/benchmark_cpu_proxy.py --smoke      pipeline test only, separate folder
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.ao.nn.quantized.dynamic as nnqd

from common import (
    ARTIFACT_DIR,
    EXPERIMENTS,
    REPO_ROOT,
    ControlledECGNet,
    count_params,
    environment_info,
    load_dataset,
    save_json,
    sha256_file,
)

# ---------------------------------------------------------------------------
# Locked constants (PREREG Section 8)
# ---------------------------------------------------------------------------
SEED_FOR_MODEL = 42
PRECISIONS = ["fp32", "int8"]
THREAD_SETTINGS = [1, 6]
ENGINE = "onednn"

N_INPUTS = 500
WARMUP_CALLS = 50
REPEATS = 5

SMOKE_N_INPUTS = 50
SMOKE_WARMUP_CALLS = 5
SMOKE_REPEATS = 1

CALIB_DIR = ARTIFACT_DIR / "calibrate_and_eval"
STAGE1_DIR = ARTIFACT_DIR / "train_ablation"
OFFICIAL_OUT = ARTIFACT_DIR / "benchmark_cpu_proxy"
SMOKE_OUT = ARTIFACT_DIR / "smoke_benchmark_cpu_proxy"
CODE_FILES = [Path(__file__).resolve(), Path(__file__).resolve().parent / "common.py"]
BY_NAME = {c["name"]: c for c in EXPERIMENTS}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def git_tree_is_dirty() -> bool:
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=REPO_ROOT, capture_output=True, text=True, check=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit("git is required for an official benchmark run.") from exc
    return bool(out.stdout.strip())


def code_fingerprint() -> str:
    h = hashlib.sha256()
    for path in CODE_FILES:
        h.update(path.read_bytes())
    return h.hexdigest().upper()


def cpu_name() -> str:
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
            capture_output=True, text=True, timeout=30, check=True,
        )
        return out.stdout.strip() or platform.processor() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return platform.processor() or "unknown"


def _fmt(x) -> str:
    return "n/a" if x is None else f"{x:.4f}"


# ---------------------------------------------------------------------------
# Chain of custody: calibration -> selected configuration -> checkpoint
# ---------------------------------------------------------------------------
def verify_chain() -> dict:
    cal_path = CALIB_DIR / "calibration.json"
    sha_path = CALIB_DIR / "calibration.sha256"
    if not cal_path.exists() or not sha_path.exists():
        raise SystemExit("Run calibrate_and_eval.py first.")
    if sha256_file(cal_path) != sha_path.read_text(encoding="utf-8").strip():
        raise SystemExit("calibration.json changed after it was frozen.")

    cal = load_json(cal_path)
    chosen = cal["selected_configuration"]
    if chosen not in BY_NAME:
        raise SystemExit(f"Unknown selected configuration: {chosen}")

    manifest_path = STAGE1_DIR / "run_manifest.json"
    manifest = load_json(manifest_path)
    if manifest["status"] != "complete" or manifest["mode"] != "official":
        raise SystemExit("Stage 1 manifest is not a complete official run.")
    manifest_sha = sha256_file(manifest_path)
    if manifest_sha != cal["stage1_manifest_sha256"]:
        raise SystemExit("Stage 1 manifest differs from the one used for the freeze.")

    rec = load_json(STAGE1_DIR / "runs" / f"{chosen}_seed{SEED_FOR_MODEL}.json")
    ckpt_path = STAGE1_DIR / rec["checkpoint"]
    if sha256_file(ckpt_path) != rec["checkpoint_sha256"]:
        raise SystemExit("Checkpoint hash does not match the stage 1 record.")

    return {
        "cfg": BY_NAME[chosen],
        "ckpt_path": ckpt_path,
        "ckpt_sha256": rec["checkpoint_sha256"],
        "calibration_sha256": sha_path.read_text(encoding="utf-8").strip(),
        "stage1_manifest_sha256": manifest_sha,
    }


# ---------------------------------------------------------------------------
# Model, quantization, export
# ---------------------------------------------------------------------------
def load_cpu_model(cfg: dict, ckpt_path: Path) -> ControlledECGNet:
    # Built on CPU deliberately. common.build_model() would move the model to CUDA.
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if ckpt["config"] != cfg or ckpt["seed"] != SEED_FOR_MODEL:
        raise SystemExit("Checkpoint metadata does not match the selected configuration.")
    model = ControlledECGNet(use_rr=cfg["use_rr"], use_se=cfg["use_se"])
    model.load_state_dict(ckpt["state_dict"])
    return model.eval()


def make_int8(model_fp32: ControlledECGNet) -> torch.nn.Module:
    if ENGINE not in torch.backends.quantized.supported_engines:
        raise SystemExit(f"Quantized engine {ENGINE!r} is not available on this machine.")
    torch.backends.quantized.engine = ENGINE
    return torch.ao.quantization.quantize_dynamic(
        model_fp32, {torch.nn.Linear}, dtype=torch.qint8
    )


def param_summary(model_fp32: ControlledECGNet, model_int8: torch.nn.Module) -> dict:
    total = count_params(model_fp32)
    linear = 0
    for m in model_fp32.modules():
        if isinstance(m, torch.nn.Linear):
            linear += m.weight.numel() + (m.bias.numel() if m.bias is not None else 0)
    return {
        "total": total,
        "linear_quantized": linear,
        "linear_share": linear / total,
        "conv_bn_and_other": total - linear,
        "int8_linear_modules": sum(isinstance(m, nnqd.Linear) for m in model_int8.modules()),
    }


def export_torchscript(model: torch.nn.Module, x0: torch.Tensor, rr0: torch.Tensor, path: Path) -> list[str]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with torch.no_grad():
            traced = torch.jit.trace(model, (x0, rr0))
        traced.eval()
        torch.jit.save(traced, str(path))
    return [str(w.message) for w in caught]


# ---------------------------------------------------------------------------
# Inputs and parity checks (no labels are used)
# ---------------------------------------------------------------------------
def build_bench_inputs(test: dict, out_dir: Path) -> Path:
    path = out_dir / "bench_inputs_ds2_first500.npz"
    np.savez(path, X=test["X"][:N_INPUTS], RR=test["RR"][:N_INPUTS])
    return path


@torch.no_grad()
def _run_single_beats(model: torch.nn.Module, X: torch.Tensor, RR: torch.Tensor) -> np.ndarray:
    out = [model(X[i:i + 1], RR[i:i + 1]).numpy()[0] for i in range(len(X))]
    return np.stack(out)


def parity_checks(model_fp32, model_int8, fp32_path: Path, int8_path: Path,
                  X: torch.Tensor, RR: torch.Tensor) -> dict:
    fp32_ts = torch.jit.load(str(fp32_path), map_location="cpu").eval()
    int8_ts = torch.jit.load(str(int8_path), map_location="cpu").eval()
    e32 = _run_single_beats(model_fp32, X, RR)
    t32 = _run_single_beats(fp32_ts, X, RR)
    e8 = _run_single_beats(model_int8, X, RR)
    t8 = _run_single_beats(int8_ts, X, RR)
    p32, p8 = e32.argmax(axis=1), e8.argmax(axis=1)
    return {
        "n": int(len(X)),
        "fp32_eager_vs_torchscript_max_abs_logit_diff": float(np.abs(e32 - t32).max()),
        "int8_eager_vs_torchscript_max_abs_logit_diff": float(np.abs(e8 - t8).max()),
        "int8_vs_fp32_top1_agreement": float((p8 == p32).mean()),
        "predicted_class_counts_fp32": np.bincount(p32, minlength=5).tolist(),
        "predicted_class_counts_int8": np.bincount(p8, minlength=5).tolist(),
    }


# ---------------------------------------------------------------------------
# Worker: one fresh process, one artifact, one thread setting
# ---------------------------------------------------------------------------
def worker_main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--worker", action="store_true")
    p.add_argument("--precision", choices=PRECISIONS, required=True)
    p.add_argument("--threads", type=int, required=True)
    p.add_argument("--artifact", required=True)
    p.add_argument("--expected-sha", required=True)
    p.add_argument("--inputs", required=True)
    p.add_argument("--n-inputs", type=int, required=True)
    p.add_argument("--warmup", type=int, required=True)
    p.add_argument("--repeats", type=int, required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    torch.set_num_threads(a.threads)
    if torch.get_num_threads() != a.threads:
        raise SystemExit("Could not set the requested thread count.")
    if a.precision == "int8":
        torch.backends.quantized.engine = ENGINE

    if sha256_file(Path(a.artifact)) != a.expected_sha:
        raise SystemExit("Artifact hash mismatch in worker.")
    model = torch.jit.load(a.artifact, map_location="cpu").eval()

    data = np.load(a.inputs)
    X = torch.from_numpy(np.ascontiguousarray(data["X"][: a.n_inputs, None, :])).float()
    RR = torch.from_numpy(np.ascontiguousarray(data["RR"][: a.n_inputs])).float()
    xs = [X[i:i + 1].clone() for i in range(a.n_inputs)]
    rrs = [RR[i:i + 1].clone() for i in range(a.n_inputs)]

    repeats_ms = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with torch.no_grad():
            for k in range(a.warmup):                      # warm-up, not timed
                j = k % a.n_inputs
                model(xs[j], rrs[j])
            for _ in range(a.repeats):
                times_ns = []
                for i in range(a.n_inputs):                # each beat once, in file order
                    t0 = time.perf_counter_ns()
                    model(xs[i], rrs[i])
                    times_ns.append(time.perf_counter_ns() - t0)
                repeats_ms.append([t / 1e6 for t in times_ns])

    save_json({
        "precision": a.precision,
        "threads_requested": a.threads,
        "torch_num_threads": torch.get_num_threads(),
        "torch_num_interop_threads": torch.get_num_interop_threads(),
        "engine": torch.backends.quantized.engine,
        "artifact_sha256": a.expected_sha,
        "warmup_calls": a.warmup,
        "repeats_ms": repeats_ms,
        "warnings": [str(w.message) for w in caught],
    }, Path(a.out))


# ---------------------------------------------------------------------------
# Statistics (PREREG Section 8, with the CHANGELOG specifications)
# ---------------------------------------------------------------------------
def latency_stats(repeats_ms: list[list[float]]) -> dict:
    per_repeat_median = [float(np.median(r)) for r in repeats_ms]
    per_repeat_p95 = [float(np.percentile(r, 95)) for r in repeats_ms]
    pooled = np.concatenate([np.asarray(r) for r in repeats_ms])
    med = np.asarray(per_repeat_median)
    return {
        "median_ms": float(np.median(med)),
        "std_ms_ddof1": float(med.std(ddof=1)) if len(med) > 1 else None,
        "p95_pooled_ms": float(np.percentile(pooled, 95)),
        "per_repeat_median_ms": per_repeat_median,
        "per_repeat_p95_ms": per_repeat_p95,
        "n_calls_measured": int(pooled.size),
    }


# ---------------------------------------------------------------------------
# Parent
# ---------------------------------------------------------------------------
def parent_main(args: argparse.Namespace) -> None:
    if not args.smoke:
        if git_tree_is_dirty():
            raise SystemExit("Tracked files have uncommitted changes. Commit before an official run.")
        if not args.notes.strip():
            raise SystemExit("Give --notes with the power and background conditions.")

    out_dir = SMOKE_OUT if args.smoke else OFFICIAL_OUT
    if not args.smoke and (out_dir / "benchmark_summary.json").exists():
        raise SystemExit("An official benchmark already exists here. Move the folder away to rerun.")
    out_dir.mkdir(parents=True, exist_ok=True)

    n = SMOKE_N_INPUTS if args.smoke else N_INPUTS
    warmup = SMOKE_WARMUP_CALLS if args.smoke else WARMUP_CALLS
    repeats = SMOKE_REPEATS if args.smoke else REPEATS
    started = utc_now()

    chain = verify_chain()
    cfg = chain["cfg"]
    print(f"Selected configuration: {cfg['name']} (seed {SEED_FOR_MODEL})")

    test = load_dataset()["splits"]["test"]               # labels are loaded but never used here
    inputs_path = build_bench_inputs(test, out_dir)
    inputs_sha = sha256_file(inputs_path)

    model_fp32 = load_cpu_model(cfg, chain["ckpt_path"])
    model_int8 = make_int8(model_fp32)
    params = param_summary(model_fp32, model_int8)

    X0 = torch.from_numpy(np.ascontiguousarray(test["X"][:1, None, :])).float()
    RR0 = torch.from_numpy(np.ascontiguousarray(test["RR"][:1])).float()
    artifacts, export_warnings = {}, {}
    for precision, model in [("fp32", model_fp32), ("int8", model_int8)]:
        path = out_dir / f"{precision}_ts.pt"
        export_warnings[precision] = export_torchscript(model, X0, RR0, path)
        artifacts[precision] = {
            "path": str(path),
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }
    print(f"Exported: fp32 {artifacts['fp32']['bytes']:,} bytes | "
          f"int8 {artifacts['int8']['bytes']:,} bytes")

    X_all = torch.from_numpy(np.ascontiguousarray(test["X"][:n, None, :])).float()
    RR_all = torch.from_numpy(np.ascontiguousarray(test["RR"][:n])).float()
    parity = parity_checks(model_fp32, model_int8, out_dir / "fp32_ts.pt",
                           out_dir / "int8_ts.pt", X_all, RR_all)
    print(f"Parity: fp32 max diff {parity['fp32_eager_vs_torchscript_max_abs_logit_diff']:.2e} | "
          f"int8 max diff {parity['int8_eager_vs_torchscript_max_abs_logit_diff']:.2e} | "
          f"INT8 vs FP32 top-1 agreement {parity['int8_vs_fp32_top1_agreement']:.4f}")

    worker_out = {}
    for precision in PRECISIONS:
        for threads in THREAD_SETTINGS:
            key = f"{precision}_t{threads}"
            out_path = out_dir / f"worker_{key}.json"
            cmd = [
                sys.executable, str(Path(__file__).resolve()), "--worker",
                "--precision", precision,
                "--threads", str(threads),
                "--artifact", artifacts[precision]["path"],
                "--expected-sha", artifacts[precision]["sha256"],
                "--inputs", str(inputs_path),
                "--n-inputs", str(n),
                "--warmup", str(warmup),
                "--repeats", str(repeats),
                "--out", str(out_path),
            ]
            print(f"\nWorker: {key}", flush=True)
            subprocess.run(cmd, check=True, cwd=REPO_ROOT)
            worker_out[key] = load_json(out_path)

    results = {p: {} for p in PRECISIONS}
    for precision in PRECISIONS:
        for threads in THREAD_SETTINGS:
            wr = worker_out[f"{precision}_t{threads}"]
            if wr["torch_num_threads"] != threads:
                raise SystemExit(f"Worker {precision}_t{threads} ran with the wrong thread count.")
            stats = latency_stats(wr["repeats_ms"])
            stats.update({
                "torch_num_threads": wr["torch_num_threads"],
                "torch_num_interop_threads": wr["torch_num_interop_threads"],
                "engine": wr["engine"],
                "warnings_in_timed_loop": wr["warnings"],
            })
            results[precision][str(threads)] = stats

    summary = {
        "stage": "benchmark_cpu_proxy",
        "mode": "smoke" if args.smoke else "official",
        "started_utc": started,
        "finished_utc": utc_now(),
        "scope": ("CPU proxy. Model forward time per beat. Excludes the wait for the next beat "
                  "required by post_rr, and any device I/O. Not a microcontroller measurement."),
        "notes": args.notes,
        "cpu": {"name": cpu_name(), "logical_cores": os.cpu_count(), "platform": platform.platform()},
        "environment": environment_info(),
        "code_fingerprint_sha256": code_fingerprint(),
        "selected_configuration": cfg["name"],
        "model_source": {
            "seed": SEED_FOR_MODEL,
            "checkpoint_sha256": chain["ckpt_sha256"],
            "calibration_sha256": chain["calibration_sha256"],
            "stage1_manifest_sha256": chain["stage1_manifest_sha256"],
        },
        "inputs": {
            "file": str(inputs_path),
            "sha256": inputs_sha,
            "n": n,
            "source": ("DS2 test, first beats in file order, RR scaled with DS1-Train "
                       "statistics. No labels are used."),
        },
        "protocol": {
            "precisions": PRECISIONS,
            "thread_settings": THREAD_SETTINGS,
            "engine_int8": ENGINE,
            "warmup_calls": warmup,
            "repeats": repeats,
            "calls_per_repeat": n,
            "order": "fp32 t1, fp32 t6, int8 t1, int8 t6; one fresh process each",
        },
        "parameters": params,
        "artifacts": artifacts,
        "export_warnings": export_warnings,
        "parity": parity,
        "results": results,
    }
    save_json(summary, out_dir / "benchmark_summary.json")

    print("\nCPU proxy latency (ms per beat, model forward only):")
    for precision in PRECISIONS:
        for threads in THREAD_SETTINGS:
            s = results[precision][str(threads)]
            print(f"  {precision.upper():5s} threads={threads}: median {s['median_ms']:.4f} "
                  f"± {_fmt(s['std_ms_ddof1'])} | p95 {s['p95_pooled_ms']:.4f}")
    print(f"\nSummary: {out_dir / 'benchmark_summary.json'}")


def parent_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="V2 Section 8: CPU proxy latency benchmark.")
    p.add_argument("--smoke", action="store_true", help="pipeline test only; separate folder")
    p.add_argument("--notes", default="",
                   help="conditions to record, e.g. power plan, plugged in, background apps")
    return p.parse_args()


if __name__ == "__main__":
    if "--worker" in sys.argv:
        worker_main()
    else:
        parent_main(parent_args())