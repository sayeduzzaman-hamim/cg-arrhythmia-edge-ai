"""Two-stage read-only INCART metadata inspector (STEP-1A).

Run from repository root:
  python -m v3.inspect_incart_metadata --stage 1
  python -m v3.inspect_incart_metadata --stage 2
"""

import v3.guard_stage1a  # noqa: F401 - installs runtime guard first

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import wfdb

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "v3_data" / "incart"
RECORDS_PATH = DATA_DIR / "RECORDS"
SHA256_PATH = REPO_ROOT / "v3" / "INCART_SHA256SUMS.txt"
STAGE1_NAMES_PATH = REPO_ROOT / "v3" / "stage1_sig_names.txt"
APPROVED_NAMES_PATH = REPO_ROOT / "v3" / "lead_II_names_approved.txt"
RAW_COMMENTS_PATH = REPO_ROOT / "v3" / "incart_raw_comments.txt"
RAW_COMMENTS_TMP_PATH = REPO_ROOT / "v3" / "incart_raw_comments.txt.tmp"
SUMMARY_PATH = REPO_ROOT / "v3" / "incart_metadata_summary.json"

DATE_REGEX = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_records() -> list[str]:
    if not RECORDS_PATH.is_file():
        raise RuntimeError(
            f"Missing {RECORDS_PATH}. Create RECORDS from the .hea file list "
            "and log the manual step in v3/execution_log.md before running Stage 1."
        )
    with open(RECORDS_PATH, "r", encoding="utf-8") as fh:
        records = [line.strip() for line in fh if line.strip()]
    if not records:
        raise RuntimeError(f"{RECORDS_PATH} is empty.")
    return records


def _check_file_counts(record_ids: list[str]) -> None:
    ext_counts: Counter[str] = Counter()
    for entry in DATA_DIR.iterdir():
        if not entry.is_file():
            continue
        ext = entry.suffix.lower()
        ext_counts[ext if ext else "<no_ext>"] += 1

    n_rec = len(record_ids)
    n_hea = ext_counts.get(".hea", 0)
    n_dat = ext_counts.get(".dat", 0)
    n_atr = ext_counts.get(".atr", 0)

    print(f"RECORDS count: {n_rec}")
    print(f"File counts -> .hea: {n_hea}, .dat: {n_dat}, .atr: {n_atr}")
    extra = {k: v for k, v in sorted(ext_counts.items()) if k not in {".hea", ".dat", ".atr"}}
    print(f"Extra file extensions: {extra if extra else 'NONE'}")

    if not (n_hea == n_rec and n_dat == n_hea and n_atr == n_hea):
        raise RuntimeError(
            f"File count mismatch: RECORDS={n_rec}, .hea={n_hea}, .dat={n_dat}, .atr={n_atr}"
        )


def _load_sha256_manifest() -> dict[str, str]:
    if not SHA256_PATH.is_file():
        raise RuntimeError(f"Missing {SHA256_PATH}. Generate hashes before running Stage 2.")
    manifest: dict[str, str] = {}
    with open(SHA256_PATH, "r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            parts = line.split(None, 1)
            if len(parts) < 2:
                raise RuntimeError(f"Malformed line {lineno} in {SHA256_PATH}: {line}")
            digest = parts[0].strip().lower()
            filename = parts[1].strip()
            manifest[filename] = digest
    return manifest


def _verify_data_hashes() -> None:
    manifest = _load_sha256_manifest()
    target_exts = {".hea", ".dat", ".atr"}
    checked = 0
    for entry in sorted(DATA_DIR.iterdir(), key=lambda p: p.name):
        if not entry.is_file():
            continue
        if entry.suffix.lower() not in target_exts:
            continue
        fname = entry.name
        if fname not in manifest:
            raise RuntimeError(f"File {fname} missing from {SHA256_PATH}.")
        actual = _sha256_file(entry).lower()
        if actual != manifest[fname]:
            raise RuntimeError(
                f"SHA-256 mismatch for {fname}: expected {manifest[fname]}, got {actual}"
            )
        checked += 1
    if checked == 0:
        raise RuntimeError(f"No .hea/.dat/.atr files found in {DATA_DIR}.")


def _validate_approval_file(expected_sig_names: list[str]) -> tuple[str, list[str]]:
    if not APPROVED_NAMES_PATH.is_file():
        raise RuntimeError(f"Missing {APPROVED_NAMES_PATH}.")
    with open(APPROVED_NAMES_PATH, "r", encoding="utf-8") as fh:
        lines = [line.strip() for line in fh.readlines()]
    while lines and lines[-1] == "":
        lines.pop()
    if len(lines) < 2:
        raise RuntimeError(
            f"{APPROVED_NAMES_PATH} must have YYYY-MM-DD on line 1 and >=1 approved name on line 2+."
        )
    approval_date = lines[0]
    if not DATE_REGEX.match(approval_date):
        raise RuntimeError(f"Invalid approval date format: '{approval_date}' (expected YYYY-MM-DD).")
    try:
        datetime.strptime(approval_date, "%Y-%m-%d")
    except ValueError as exc:
        raise RuntimeError(f"Impossible approval date: '{approval_date}'.") from exc

    approved_names = [name for name in lines[1:] if name]
    if not approved_names:
        raise RuntimeError(f"No approved lead names found in {APPROVED_NAMES_PATH}.")

    expected_set = set(expected_sig_names)
    unknown = [name for name in approved_names if name not in expected_set]
    if unknown:
        raise RuntimeError(
            f"Approved name(s) not in Stage 1 sig_name list: {unknown}"
        )
    return approval_date, approved_names


def run_stage1() -> int:
    record_ids = _read_records()
    _check_file_counts(record_ids)

    first_rec = record_ids[0]
    first_path = str(DATA_DIR / first_rec)
    first_hdr = wfdb.rdheader(first_path)
    print("\n--- Single-record test (first entry in RECORDS) ---")
    print(f"record_name: {getattr(first_hdr, 'record_name', first_rec)}")
    print(f"fs: {first_hdr.fs}")
    print(f"sig_name: {first_hdr.sig_name}")
    print(f"sig_len: {first_hdr.sig_len}")
    print(f"comments: {first_hdr.comments}")
    try:
        first_ann = wfdb.rdann(first_path, "atr")
        print(f"annotation symbol count: {len(first_ann.symbol)}")
    except Exception as exc:
        print(f"[Stage 1 rdann error] record={first_rec}: {exc}")

    unique_sig_names: set[str] = set()
    rdann_errors: list[str] = []
    for rec in record_ids:
        rec_path = str(DATA_DIR / rec)
        hdr = wfdb.rdheader(rec_path)
        for name in hdr.sig_name:
            unique_sig_names.add(name)
        try:
            wfdb.rdann(rec_path, "atr")
        except Exception as exc:
            msg = f"[Stage 1 rdann error] record={rec}: {exc}"
            print(msg)
            rdann_errors.append(msg)

    sorted_names = sorted(unique_sig_names)
    STAGE1_NAMES_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(STAGE1_NAMES_PATH, "w", encoding="utf-8", newline="\n") as fh:
        for name in sorted_names:
            fh.write(f"{name}\n")

    print("\n--- All unique sig_name values ---")
    for name in sorted_names:
        print(f"  {name}")
    print(f"\nWrote {STAGE1_NAMES_PATH}")
    if rdann_errors:
        print(f"Stage 1 rdann errors encountered: {len(rdann_errors)}")
    print("Awaiting Lead II name approval")
    return 0


def run_stage2() -> int:
    record_ids = _read_records()

    # Step 1: Validate everything BEFORE modifying or deleting any previous outputs
    _verify_data_hashes()

    if not STAGE1_NAMES_PATH.is_file():
        raise RuntimeError(f"Missing {STAGE1_NAMES_PATH}. Run Stage 1 first.")
    with open(STAGE1_NAMES_PATH, "r", encoding="utf-8") as fh:
        expected_sig_names = [line.strip() for line in fh if line.strip()]

    approval_date, approved_names = _validate_approval_file(expected_sig_names)
    approved_set = set(approved_names)

    current_sig_names: set[str] = set()
    for rec in record_ids:
        hdr = wfdb.rdheader(str(DATA_DIR / rec))
        for name in hdr.sig_name:
            current_sig_names.add(name)
    if sorted(current_sig_names) != sorted(expected_sig_names):
        raise RuntimeError(
            "Current .hea unique sig_name set does not match v3/stage1_sig_names.txt."
        )

    # Step 2: Write raw comments to a temp file first; clean up .tmp on any failure
    unique_fs: set[float | int] = set()
    lead_ii_index: dict[str, int | None] = {}
    matching_count: dict[str, int] = {}
    total_channels: dict[str, int] = {}
    symbol_counts: Counter[str] = Counter()

    if RAW_COMMENTS_TMP_PATH.exists():
        RAW_COMMENTS_TMP_PATH.unlink()

    try:
        with open(RAW_COMMENTS_TMP_PATH, "w", encoding="utf-8", newline="\n") as cf:
            for rec in record_ids:
                rec_path = str(DATA_DIR / rec)
                hdr = wfdb.rdheader(rec_path)
                unique_fs.add(hdr.fs)
                total_channels[rec] = len(hdr.sig_name)

                matches = [idx for idx, name in enumerate(hdr.sig_name) if name in approved_set]
                matching_count[rec] = len(matches)
                lead_ii_index[rec] = matches[0] if matches else None

                cf.write(f"=== RECORD {rec} ===\n")
                for comment in hdr.comments:
                    cf.write(f"{comment}\n")
                cf.write("\n")

                try:
                    ann = wfdb.rdann(rec_path, "atr")
                except Exception as exc:
                    raise RuntimeError(f"Stage 2 rdann failed for record {rec}: {exc}") from exc

                if len(ann.sample) != len(ann.symbol):
                    raise RuntimeError(
                        f"Annotation length mismatch in record {rec}: "
                        f"samples={len(ann.sample)}, symbols={len(ann.symbol)}"
                    )
                symbol_counts.update(ann.symbol)
    except Exception:
        if RAW_COMMENTS_TMP_PATH.exists():
            RAW_COMMENTS_TMP_PATH.unlink()
        raise

    # Step 3: Atomically replace raw comments ONLY after all records succeed
    os.replace(RAW_COMMENTS_TMP_PATH, RAW_COMMENTS_PATH)

    # Step 4: Hash strictly AFTER files are closed
    raw_comments_sha256 = _sha256_file(RAW_COMMENTS_PATH)
    raw_comments_bytes = RAW_COMMENTS_PATH.stat().st_size
    stage1_sig_names_sha256 = _sha256_file(STAGE1_NAMES_PATH)

    # Step 5: Write summary JSON with exact top-level keys
    summary = {
        "record_count": len(record_ids),
        "unique_fs": sorted(unique_fs),
        "unique_sig_names": sorted(current_sig_names),
        "records_lead_II_channel_index": lead_ii_index,
        "records_matching_channel_count": matching_count,
        "records_total_channels": total_channels,
        "annotation_symbol_counts": dict(sorted(symbol_counts.items())),
        "raw_comments_path": "v3/incart_raw_comments.txt",
        "raw_comments_sha256": raw_comments_sha256,
        "raw_comments_bytes": raw_comments_bytes,
        "stage1_sig_names_sha256": stage1_sig_names_sha256,
        "approval_date": approval_date,
    }
    with open(SUMMARY_PATH, "w", encoding="utf-8", newline="\n") as sf:
        json.dump(summary, sf, indent=2)
        sf.write("\n")

    print(f"Wrote {RAW_COMMENTS_PATH} ({raw_comments_bytes} bytes)")
    print(f"Wrote {SUMMARY_PATH}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="STEP-1A two-stage INCART metadata inspector")
    parser.add_argument("--stage", type=int, choices=[1, 2], required=True)
    args = parser.parse_args()
    if args.stage == 1:
        return run_stage1()
    return run_stage2()


if __name__ == "__main__":
    sys.exit(main())
