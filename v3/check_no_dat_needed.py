"""STEP-1A runtime check: rdheader and rdann must work WITHOUT the .dat file.

.dat holds the signal samples. If rdheader and rdann can read a record without
its .dat file, they do not need the signal data.

Method: copy the first record's .hea and .atr files (not .dat) into a temporary
folder, then call rdheader and rdann on that copy.

Run from the repository root:
    python -m v3.check_no_dat_needed
Output: v3/no_dat_check.txt
"""

import v3.guard_stage1a  # noqa: F401 - installs the rdrecord guard first

import shutil
import sys
import tempfile
from pathlib import Path

import wfdb

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "v3_data" / "incart"
RECORDS_PATH = DATA_DIR / "RECORDS"
OUT_PATH = REPO_ROOT / "v3" / "no_dat_check.txt"


def first_record() -> str:
    with open(RECORDS_PATH, "r", encoding="utf-8") as fh:
        for line in fh:
            name = line.strip()
            if name:
                return name
    raise RuntimeError(f"{RECORDS_PATH} is empty.")


def main() -> int:
    rec = first_record()
    src_hea = DATA_DIR / f"{rec}.hea"
    src_atr = DATA_DIR / f"{rec}.atr"
    src_dat = DATA_DIR / f"{rec}.dat"
    for path in (src_hea, src_atr, src_dat):
        if not path.is_file():
            raise RuntimeError(f"Missing file: {path}")

    lines = [
        f"wfdb_version: {wfdb.__version__}",
        f"test_record: {rec} (first entry in RECORDS)",
        f"copied: {rec}.hea, {rec}.atr",
        f"NOT copied: {rec}.dat",
    ]
    rdheader_ok = False
    rdann_ok = False

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        shutil.copy2(src_hea, tmp_dir / src_hea.name)
        shutil.copy2(src_atr, tmp_dir / src_atr.name)
        rec_path = str(tmp_dir / rec)

        try:
            hdr = wfdb.rdheader(rec_path)
            lines.append(f"rdheader: OK (fs={hdr.fs}, sig_name={hdr.sig_name})")
            rdheader_ok = True
        except Exception as exc:
            lines.append(f"rdheader: FAILED: {type(exc).__name__}: {exc}")

        try:
            ann = wfdb.rdann(rec_path, "atr")
            lines.append(f"rdann: OK (annotation symbols={len(ann.symbol)})")
            rdann_ok = True
        except Exception as exc:
            lines.append(f"rdann: FAILED: {type(exc).__name__}: {exc}")

    if rdheader_ok and rdann_ok:
        result = "PASS: rdheader and rdann work without the .dat file"
        code = 0
    else:
        result = "FAIL: rdheader or rdann may need the .dat file. STOP and investigate."
        code = 1
    lines.append(f"RESULT: {result}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"Written: {OUT_PATH}")
    return code


if __name__ == "__main__":
    sys.exit(main())
