"""Automated AST call-graph check for wfdb.rdheader and wfdb.rdann (STEP-1A).

Checks direct calls inside rdheader and rdann plus one level deep into
wfdb-defined module-level helper functions.
"""

import ast
import os
from pathlib import Path
import sys
import wfdb

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = REPO_ROOT / "v3" / "wfdb_source_check.txt"

FLAG_NAMES = {
    "rdrecord",
    "rdsamp",
    "_rdsegment",
    "_read_signal",
    "read_dat",
    "fromfile",
}

INFO_NAMES = {"open"}

TARGET_FUNCS = ("rdheader", "rdann")


def _extract_called_names(func_node: ast.FunctionDef) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(func_node):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                names.add(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                names.add(node.func.attr)
    return names


def main() -> int:
    pkg_dir = os.path.dirname(wfdb.__file__)
    print(f"wfdb package directory: {pkg_dir}")

    all_module_funcs: dict[str, list[tuple[str, ast.FunctionDef]]] = {}
    target_defs: dict[str, list[tuple[str, ast.FunctionDef]]] = {
        name: [] for name in TARGET_FUNCS
    }

    for root, _, files in os.walk(pkg_dir):
        for fname in sorted(files):
            if not fname.endswith(".py"):
                continue
            fpath = os.path.join(root, fname)
            with open(fpath, "r", encoding="utf-8", errors="replace") as fh:
                source = fh.read()
            try:
                tree = ast.parse(source, filename=fpath)
            except SyntaxError:
                continue

            for node in tree.body:
                if isinstance(node, ast.FunctionDef):
                    all_module_funcs.setdefault(node.name, []).append((fpath, node))
                    if node.name in target_defs:
                        target_defs[node.name].append((fpath, node))

    lines: list[str] = []
    lines.append(f"wfdb_version: {getattr(wfdb, '__version__', 'UNKNOWN')}")
    lines.append(f"wfdb_package_dir: {pkg_dir}")
    lines.append(
        "scope: direct calls inside rdheader/rdann and 1-level-deep wfdb module-level helpers"
    )
    lines.append("")

    flags_found: set[str] = set()
    info_found: set[str] = set()
    missing_targets: list[str] = []

    for target in TARGET_FUNCS:
        defs = target_defs[target]
        if not defs:
            missing_targets.append(target)
            lines.append(f"[{target}] NOT FOUND")
            lines.append("")
            continue

        direct_calls: set[str] = set()
        helper_calls: set[str] = set()
        helper_sources: list[str] = []
        def_files: list[str] = []

        for fpath, fnode in defs:
            def_files.append(os.path.relpath(fpath, pkg_dir))
            direct_calls.update(_extract_called_names(fnode))

        for callee in sorted(direct_calls):
            if callee in all_module_funcs:
                for hfpath, helper_node in all_module_funcs[callee]:
                    rel_hf = os.path.relpath(hfpath, pkg_dir)
                    h_calls = _extract_called_names(helper_node)
                    helper_calls.update(h_calls)
                    helper_sources.append(f"{callee} ({rel_hf})")

        combined = direct_calls | helper_calls
        flags_found.update(combined & FLAG_NAMES)
        info_found.update(combined & INFO_NAMES)

        lines.append(f"[{target}]")
        lines.append(f"defining_files: {', '.join(sorted(set(def_files)))}")
        lines.append(f"direct_calls ({len(direct_calls)}): {', '.join(sorted(direct_calls))}")
        lines.append(
            f"one_level_deep_wfdb_helpers: {', '.join(sorted(set(helper_sources))) or 'NONE'}"
        )
        lines.append(
            f"one_level_deep_wfdb_helper_calls ({len(helper_calls)}): "
            f"{', '.join(sorted(helper_calls))}"
        )
        lines.append("")

    lines.append("INFO (expected file I/O, not a signal-loading flag):")
    lines.append(", ".join(sorted(info_found)) if info_found else "NONE")
    lines.append("")

    lines.append("FLAGS:")
    if flags_found:
        for flag in sorted(flags_found):
            lines.append(f"- {flag}")
        lines.append("STATUS: UNVERIFIED (flags raised)")
    elif missing_targets:
        lines.append(f"- MISSING_TARGETS: {', '.join(missing_targets)}")
        lines.append("STATUS: UNVERIFIED (target functions not found)")
    else:
        lines.append("NONE")
        lines.append("STATUS: no direct or one-level-deep signal loading detected")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as out:
        out.write("\n".join(lines) + "\n")

    print(f"Wrote {OUTPUT_PATH}")
    if flags_found or missing_targets:
        print("FLAGS RAISED OR TARGETS MISSING — exiting non-zero.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
