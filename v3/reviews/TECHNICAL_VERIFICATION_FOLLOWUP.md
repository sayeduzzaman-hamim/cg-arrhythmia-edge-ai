# Technical Verification Follow-up (V3)

Read-only. HEAD `ab0ef6501cacd1473999f4e38d50d97bed5a7b62`. No repository file was changed; no training, experiment or INCART inference was run; the guard was not executed.

## B. WFDB annotation matching

### B1. Three environments

| Environment | What is known | Evidence |
|---|---|---|
| PyPI `wfdb` 7.0.0 | Source read and tested. Wheel SHA-256 `d2b851d37cbffbe8cb7ca1bee1919554865daaff25a9ad946667fac5c87addef` | `wfdb/processing/evaluate.py` |
| Repository lock (V3) | `wfdb==7.0.0` pinned. The V2 lock has no `wfdb` entry | `v3/env_stage1a.txt` L45; `v2/DATA_ENV_LOCK.json` |
| Owner's local `.venv` | Not accessible. Records say 7.0.0 at `E:\cg-arrhythmia-edge-ai\.venv\...`; the line numbers 2656 and 2699 cited for `io/annotation.py` agree with PyPI | `v3/wfdb_source_check.txt` L1-2; `v3/execution_log.md` L22 |

Agreement of version and two line numbers does not prove the local `evaluate.py` is identical.

### B2. Implementation
`compare_annotations` (`evaluate.py` L439) builds `Comparator` and calls `compare()` (L150). Matching condition, L228 and L242:

    if smallest_samp_diff < self.window_width:

The docstring of `compare_annotations` (from L451) calls `window_width` the "maximum absolute difference" permitted. The code is strict.

### B3. One-to-one
Yes. Each reference gets at most one detection, and matched detection indices only increase (`last_matched_test_num`, L186, L218, L230, L244). It is a greedy pass in sample order, not a global optimisation. No sortedness check was found in `evaluate.py`, so inputs should be sorted. The `Comparator` class docstring does not state the one-to-one rule.

### B4. Test on the PyPI wheel
Toy integers only, no ECG data. Isolated environment: wfdb 7.0.0, numpy 2.6.0, Python 3.13.18 (the lock has numpy 2.5.5).

| window_width | diff 53 | diff 54 | diff 55 |
|---|---|---|---|
| 54 | match | **no match** | no match |
| 55 | match | **match** | no match |

Same result for positive and negative differences. Two references with one detection: 1 TP, 1 FN. One reference with two detections: 1 TP, 1 FP. 20,000 random sorted cases: no detection used twice and no matched pair with difference >= 54.

### B5. Decision log against implementation

| Statement | Location | Verdict |
|---|---|---|
| Inclusive, `\|difference\| <= 54` | `v3/decision_log.md` L42 | **Wrong** for 7.0.0 |
| One-to-one rule not confirmed; confirm from class docstring | L43 | Behaviour confirmed from code; the named source does not contain it |
| Matching "within +/-150 ms" | L41, gate L49 | With 54, a difference of exactly 150 ms is rejected |

## C. Stage 1A guard

`v3/guard_stage1a.py` L10 rebinds one attribute: `wfdb.rdrecord`. **It can be bypassed.** Source references are to PyPI 7.0.0.

| Path | Blocked? | Why |
|---|---|---|
| `wfdb.rdrecord` | Yes, if called through `wfdb` after the guard is imported | The rebound name |
| `wfdb.io.rdrecord`, `wfdb.io.record.rdrecord` | No | Separate bindings |
| `from wfdb import rdrecord` before the guard import | No | Original object already bound |
| `wfdb.rdsamp` | No | Calls the module-global `rdrecord` (`io/record.py` L4639) |
| `wfdb.read_record` | No | Separate reader: `read_single_segment` (L3869) or `read_multi_segment` (L3895), then `_signal._rd_segment` (`io/_read_model.py` L375) |
| `_rdrecord`, `_signal` functions | No | Not patched |
| Converters, plotting, `processing/filter.py` helpers | No | They hold their own references to `rdrecord` |
| Direct file reads (`open`, `numpy.fromfile`) | No | Outside `wfdb` |

`wfdb.read_record` is the most relevant gap: it is the public replacement that the deprecation warning for `rdrecord` recommends (seen in saved output of `v2/v2_01_dataset_recordwise_split.ipynb`).

**Related weakness in the AST check.** `v3/check_wfdb_calls.py` L16-23 flags `_rdsegment`, `_read_signal` and `read_dat`. None of these is defined in 7.0.0; the loader is `_rd_segment`, which is not in the list. `read_record` is not listed either. The AST result is therefore weak evidence. The no-dat runtime test (`v3/no_dat_check.txt`) is the stronger support for the D1.4 claim.

**What this does not show.** A search of `v3/*.py` found no call to a signal loader other than through the guard's own definition and check lists. No evidence that STEP-1A loaded signals. The inspector does read `.dat` bytes for hashing (`inspect_incart_metadata.py` L97-109), which the log discloses. The logged guard test (`execution_log.md` L47) exercised `wfdb.rdrecord` only.

## D. Documentation reconciliation (not corrected)

### D1. Status conflicts and stale statements

| # | Finding | Location |
|---|---|---|
| 1 | B-to-N accepted in one log, still PROPOSED with blank date in the other | `decision_log.md` L56; `execution_log.md` L160 |
| 2 | "Not yet done" lists lead approval, Stage 1, Stage 2 although entries 11-13 record them | `execution_log.md` L74-77 vs L90-113 |
| 3 | Unchecked box for meanings of B and n, resolved in entry 17 | L122 vs L126 onward |
| 4 | Entry 17 still shows B as excluded; superseded by entry 19's heading, no note in entry 17 | L131, L146 |
| 5 | "(None yet - initial lock commit.)" followed by 35 changelog entries | `v2/PREREG_V2.md` L173 |
| 6 | README reports V1 results (139,493 parameters) and does not mention V2 or V3; V2 reports 139,557 for model D | `README.md` L30; `v2/REPORT_V2.md` L194 |

### D2. Missing references

| Reference | Location |
|---|---|
| D0.1 to D0.6, STEP-0 record | `decision_log.md` L5-6 |
| "Prerequisite B" | `execution_log.md` L38 |
| "see the one-line check run after Stage 2" (output not recorded) | L111 |
| "see entry 15" | L118 |
| "literature rows 1 and 3"; `v3/literature_log.md` not created | L143, L78 |
| "the locked rule" requiring the DOI to resolve | L144 |
| Ayub & Mosleh mapping source | L159 |

### D3. Specification gaps in D0.7
- No outcome rule for an interval excluding 0 with diff1 <= -0.02 (L26-29).
- D0.7 does not state the 10 seed values, the architecture/loss configuration, the ECE definition, the INCART filtering pipeline or the alignment-check pass criterion (L11-30, L58-60). Some may be in D0.1 to D0.6.

### D4. Subject overlap
Record 201 is in Train and 202 in Test (`v2/DATA_ENV_LOCK.json` L21, L46). PhysioNet states they come from the same subject (https://physionet.org/files/mitdb/1.0.0/mitdbdir/intro.htm). `v2/common.py` L154-157 checks record IDs only. Effect on V2 metrics: not measured. `v2/PREREG_V2.md` L18 and L26 describe the protocol as inter-patient.

### D5. Integrity checks that passed, with a reproducibility note
- All short commit hashes found in `PREREG_V2.md`, `REPORT_V2.md` and `execution_log.md` exist.
- `DATA_ENV_LOCK.json` matches the cited SHA-256 `C44C96...FE8360` **only with CRLF line endings**; as checked out with LF it does not.
- `v2/results/SHA256SUMS.txt`: all 47 match, 38 only after CRLF conversion; paths use backslashes.
- `incart_raw_comments.txt` and `stage1_sig_names.txt` match the hashes in `incart_metadata_summary.json` as checked out.
- The 226 INCART file hashes agree with the publisher list kept in `v3/`.

## E. Triage

### Confirmed technical problems
1. `decision_log.md` L42 describes the matching window wrongly.
2. The guard does not block `rdsamp`, `read_record` or module-level `rdrecord`.
3. The AST flag list misses the real signal loader.
4. Status conflict and stale statements (D1).
5. Cross-platform hash verification depends on line endings.

### Needs the research owner's methodological approval
1. Window: keep 54 and write "< 54" (effective maximum 53 samples), or use 55 so that 54 is accepted. The second is a parameter change. Auditor's preference: 55, because L41 states "within +/-150 ms".
2. Source to cite for one-to-one: `compare()` code of version 7.0.0, not the class docstring.
3. Outcome rule for a negative diff1 beyond the threshold.
4. Seeds, configuration, ECE definition, alignment criterion (after checking D0.1 to D0.6).
5. How to disclose the 201/202 overlap. Recommended: disclose as a limitation and leave the locked V2 split unchanged.
6. Whether to harden the guard before any further INCART file access.

### Next steps for Claude 1
(The repository does not define the roles "Claude 1" and "Claude 3"; this assumes Claude 1 is the implementing research lead.)
1. Obtain the owner's decision on the window and on D0.1 to D0.6 recovery from local sources.
2. With approval, make a documentation-only commit: dated additions for the findings in sections D1 and D2, without rewriting earlier entries; mark missing entries as missing.
3. Propose, for approval, a guard that covers all loaders, or stop relying on it as a control.
4. Draft `PREREG_V3` with open items marked as open. Do not lock it.

### Must wait for Claude 3's independent scientific audit
- Locking and committing `PREREG_V3`, and the OSF timestamp.
- Whether H1/H2, thresholds, bootstrap design and outcome rules are adequate.
- Interpretation of NOLOOK: the window keeps 128 samples after the R-peak, so it is not causal (`decision_log.md` L16).
- Materiality of the 201/202 overlap.
- Any INCART signal processing or inference. The explicit stop rule (L63) requires the committed `PREREG_V3` and OSF timestamp before inference.
