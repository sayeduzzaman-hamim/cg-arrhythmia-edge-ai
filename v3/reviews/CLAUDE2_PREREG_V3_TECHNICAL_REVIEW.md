# CLAUDE2 PREREG_V3 Technical Review

Date: 2026-12-31. Scope: READ-ONLY verification of the attached `PREREG_V3.md` draft against the repository. Repository-এর কোনো file edit/commit করা হয়নি। INCART inference, model evaluation বা training চালানো হয়নি।

Labels: **VERIFIED** = code/file পড়ে বা test চালিয়ে নিশ্চিত। **NOT VERIFIED** = এখান থেকে যাচাই করা যায়নি। **RECOMMENDATION** = আমার পরামর্শ, decision নয়।

---

## 1. Repository HEAD and working-tree status (VERIFIED)

| Item | Value |
|---|---|
| Local HEAD | `6950c64f981a6636df1eaad5a12d3fa0f5cefd3e` (2026-12-31T07:21:19+06:00, "V3: PREREG_V3 draft and INCART evaluation code (before any INCART processing)") |
| Remote HEAD (`git ls-remote origin HEAD`) | Same |
| Working tree (`git status --porcelain`) | Clean (0 lines) |
| Branch / tag | `main` only; tag `v2-report-b48bf69` |
| Draft committed? | **Yes.** Attached file is identical to committed `v3/PREREG_V3.md` |
| `v3/OSF_REGISTRATION.txt` | Does not exist → OSF registration is not recorded in the repository (OSF site itself NOT VERIFIED) |
| `v3/results/incart_results.json` | Does not exist |

**Checks I actually executed** (on copies, outside the repo; numpy 2.6.0 / scipy 1.18.1, not the training environment):
- `v3/test_preprocess.py`: 5/5 PASS (`wfdb` faked).
- `v3/test_analysis.py`: 5/5 PASS.
- Synthetic run of `run_incart.build_sets` + `evaluate` with fake ECG-like data, stubbed torch/common: completed.
- wfdb 7.0.0 (PyPI) matching tests, including 20,000 random one-to-one trials.

**Not executed:** `check_registration`, `load_records`, `predict_all`, rehearsal mode, training, any real model or real signal.

---

## 2. Draft-to-code consistency table

| # | Draft claim | Evidence in repository | Result |
|---|---|---|---|
| 1 | Model D: ECG + RR, normalized focal, gamma 2, 5 outputs | `v2/common.py` (ControlledECGNet, NormalizedFocalLoss), `train_v3.py` cfg `use_rr=True, use_se=False, gamma=2.0` | MATCH (VERIFIED) |
| 2 | V2 training recipe | `v2/train_ablation.py`: AdamW 1e-3, wd 1e-4, cosine T_max 30, eta_min 1e-5, clip 1.0, batch 256/512, max 30 epochs, patience 7. `train_v3.py` reuses `train_one_run` | MATCH (VERIFIED) |
| 3 | FULL = 4 RR features; NoPostRR = standardised post_rr 0 | `preprocess.apply_arm` sets column 1 to 0 after standardisation; applied in train, val (`train_v3.py`) and test (`run_incart.py`) | MATCH (VERIFIED) |
| 4 | 10 seeds | `train_v3.SEEDS` and manifest | MATCH (VERIFIED) |
| 5 | 20 checkpoints | `train_manifest.json`: 20 runs, 10 per arm, 20 distinct SHA-256, 139,557 params each | MATCH for the manifest (VERIFIED). **Checkpoint files NOT VERIFIED**: they are only in gitignored `v3_artifacts/` |
| 6 | Checkpoint selection on DS1-Val | Best DS1-Val 4-class macro-F1, strict improvement | MATCH in code (VERIFIED). Draft does not state the metric |
| 7 | Temperature fitted on DS1-Val | `calibrate_and_eval.fit_temperature`: bounded NLL minimisation, (0.05, 10.0), xatol 1e-6. No value at a bound; all T < 1 | MATCH; bounds missing from draft |
| 8 | RR mean/std fixed by manifest | `common.load_dataset`: DS1-Train mean, std + 1e-8, npz SHA-256 checked | Provenance in code VERIFIED. **Numeric values NOT VERIFIED** (npz not in repo) |
| 9 | DS1-Val mean F1: 0.6289 / 0.6215 | Manifest | MATCH (VERIFIED as recorded values, not re-evaluated) |
| 10 | DS1-Val used for selection, temperature, gate | Also used by `--rehearsal` (code smoke test); accepted P6 lists it | **MISMATCH (incomplete list)** |
| 11 | Gate passed: Se 0.9965, PPV 1.0000 | `detector_gate.json`: TP 10769, FP 0, FN 38 → 0.996484 / 1.0; `gate_detector.py` committed (`6ed1026`) before result (`7ca1148`) | MATCH (VERIFIED as recorded). **Pooled** rule not stated; record 124 Se = 0.9821 |
| 12 | Training code = committed code | Manifest code fingerprint matches `5a3927d` content (mixed LF/CRLF endings); training/analysis/preprocess code unchanged since | VERIFIED |
| 13 | resample_poly 257→360, then 0.5–40 Hz order-4 filtfilt, 256 window, per-beat z-score | `run_incart.build_sets`, `preprocess.py` | MATCH (VERIFIED). Window = `[r-128, r+128)` |
| 14 | index = round(i*360/257), half-sample + in-signal stop | `scale_indices`, `check_alignment` | MATCH (VERIFIED). The check validates arithmetic only, not R-peak position |
| 15 | Label mapping + n in RR only | `preprocess.LABEL`, `RR_ONLY` | MATCH (VERIFIED) |
| 16 | local_rr = up to 10 intervals ending at current beat | `extract_beats` | MATCH (VERIFIED) |
| 17 | First/last and out-of-window beats "dropped and **counted**" | Beats are dropped; **no drop counter exists** | **MISMATCH** |
| 18 | Primary uses reference positions | `variants["annot"]` | MATCH (VERIFIED) |
| 19 | 10-seed mean paired difference; 32-patient bootstrap; B=10000; seed 20261231; 1.25/98.75; shared resamples | `analysis.py` | MATCH (VERIFIED) |
| 20 | H1 definition and 7-row table | `macro_f1_from_confusion`, `outcome_h1` | MATCH (VERIFIED) |
| 21 | H2: top-label ECE, 15 bins, float64, pooled per seed, 5-row table | `ece_stats_by_patient`, `outcome_h2` | MATCH (VERIFIED). Temperatures taken from FULL runs, per seed |
| 22 | Secondary analyses with "95% intervals" | 95% intervals exist only for NSV diff, n→N diff, detector matched diff, end-to-end diff. **None** for per-class, per-patient, NLL, Brier | **MISMATCH** |
| 23 | Detector results "reported as matched-beat and end-to-end metrics" | Output holds only FULL − NoPostRR differences with intervals; **per-arm metric values are not saved** | **MISMATCH** |
| 24 | xqrs on unfiltered 360 Hz lead II, library defaults | `xqrs_detect(raw, fs=360, learn=True, verbose=True)`, no `conf` | MATCH (VERIFIED) |
| 25 | window_width 55, one-to-one | `WINDOW = 55`; wfdb `Comparator` | MATCH (VERIFIED) |
| 26 | One official run after file + OSF record committed | `check_registration`, refusal if result exists | Mostly MATCH; gaps in E3/E4 below |

### 2.1 INCART preprocessing compatibility with training

| Aspect | Finding |
|---|---|
| Filter, window, z-score, RR formula, edge rules | Same as V2 (VERIFIED; synthetic equality test passed for the symbols it covered, which did not include B or n) |
| Resampling | INCART only; MIT training is native 360 Hz. Expected difference, not an error |
| RR sequence | MIT training data contains no `n` in the sequence (V2 filtered to AAMI symbols); INCART keeps `n` in RR. Small, disclosed rule (32 beats) |
| **Beat centering** | MIT-BIH annotations [generally sit at the R-wave peak](https://physionet.org/files/mitdb/1.0.0/mitdbdir/intro.htm); INCART annotations are [mid-QRS from 12 leads, not manually corrected](https://physionet.org/content/incartdb/1.0.0/). **Compatibility NOT VERIFIED.** A systematic offset is possible and would affect the ECG window in both arms (absolute performance, calibration; possibly the size of d). No offset was measured, because that needs INCART signal processing |
| Alignment check | Cannot detect such an offset |
| Accepted P10 "offsets to local QRS peaks are descriptive only" | **Not implemented and not mentioned in the draft** |

The draft §9 mentions mid-QRS, but not that this differs from the training centering convention.

### 2.2 WFDB matching (VERIFIED on PyPI 7.0.0 source; local/training machine install NOT VERIFIED)

- `xqrs_detect`: `wfdb/processing/qrs.py`; `compare_annotations` / `Comparator`: `wfdb/processing/evaluate.py`; both exposed via `wfdb.processing`.
- Matching is strict `<`. 55 accepts differences up to 54 and rejects 55; 54 rejects 54.
- Greedy one-to-one in sample order (0 violations in 20,000 random trials).
- `Comparator.__init__` raises `ValueError` if sample locations are not monotonically increasing. **Correction to my earlier `TECHNICAL_VERIFICATION_FOLLOWUP.md` §B3:** I wrote that no sortedness check was found. That was wrong.
- "default parameters" string detection in the runner is consistent with the wfdb message.
- 54 → 55: documented and accepted in D0.9 (ACCEPTED 2026-12-31 by user, includes P11). D0.7 §4 text still says `<= 54` with width 54; correction note C1 explains it. The repository cannot by itself prove who authored the acceptance.
- Gate reproducibility: script and per-record results are recorded; rerun NOT performed.

### 2.3 Annotation mapping and RR construction

- Draft mapping = accepted P10 (VERIFIED). D0.7 §5 has a narrower list (no L, e, a, J, E, Q-class symbols); the later D0.9 supersedes it.
- INCART recorded symbols: N, R, j, B, A, S, V, F, Q, n, `+` only (`incart_metadata_summary.json`). So L, e, a, J, E, `/`, f, `?` do not occur there.
- `+` and other non-listed symbols are removed, so RR spans across them.
- `?` is in the runner's `BEATS` set but in neither `LABEL` nor `RR_ONLY`, so it would be removed from the RR sequence (no effect on INCART).
- `preprocess.py` comment still says P10 is "not yet accepted" (stale).
- MIT locked npz mapping has no B; whether DS1 contains any B beat is NOT VERIFIED.
- Duplicate or non-increasing positions stop the run; whether real INCART annotations have any is NOT VERIFIED.
- Scientific rationale: keeping `n` in RR preserves the true beat-to-beat intervals while avoiding an unsettled class assignment; the n→N sensitivity analysis covers the alternative. This is my reading, not a recorded owner rationale.

### 2.4 Statistical implementation readiness

H1 and H2 (the confirmatory part) are implemented and match the draft tables. The gaps are in the secondary analyses and in a few definitions (section 4).

---

## 3. Confirmed technical errors (VERIFIED)

**E1 — MAJOR. Draft contradicts an accepted decision.** §7 L67 says Random Forest, CNN-only and RR-only are "Not performed in V3". D0.9 (ACCEPTED 2026-12-31) accepts **P12 as written**, which lists them as secondary; D0.7 §3 also keeps them as descriptive secondaries. No decision record removes them. The draft's "this document applies" sentence would override this silently. No code for them exists in `v3/`.

**E2 — MAJOR. Secondary-analysis statements do not match the code.** "95% intervals" (header of §7) are not produced for per-class, per-patient, NLL or Brier; per-arm matched-beat and end-to-end metrics are not saved; "dropped and counted" has no counter.

**E3 — MAJOR (reproducibility). Freeze is incomplete.** `FROZEN` omits `v3/incart_raw_comments.txt` (defines the 32 bootstrap clusters) and `v3/INCART_SHA256SUMS.txt` (defines the data). A committed change to either after registration would pass `check_registration`. The script checks only counts (75/32), not the assignment.

**E4 — MAJOR (reproducibility). Cached logits are reused.** `predict_all` skips inference if `v3_artifacts/incart/<run>.npz` exists. The cache is not tied to code, data or preprocessing. After an interrupted attempt and any change, stale predictions could enter the official result. Rehearsal clears its cache; the official mode does not.

**E5 — Accepted items not carried through.**
- P5: "Report how often a class has no true beats" (bootstrap replicates) — not in draft, not in code.
- P10: descriptive offsets to local QRS peaks — not in draft, not in code.
- D0.9 implementation details "to be restated in PREREG_V3": temperature search bounds are missing; the ECE bin boundary rule is only partly stated.
- P6: DS1-Val code smoke test is missing from the list of uses.

**E6 — Minor wording.**
- L3 says "DRAFT until committed" but the file is already committed; only OSF registration is pending.
- L7 "V2 DS2 results had been seen before the V2 lock": `v2/PREREG_V2.md` §0 says the DS2 exposure came from the earlier `v2_02` ablation. Wording should say which results.

**Claim NOT VERIFIED (needs action before lock): "Ayub and Mosleh, 2026".** The repository has only an execution-log mention (INCART N count cross-check) and the draft sentence; no title, DOI or arXiv ID. Two web searches did not find it. A similar-looking result, [arXiv 2610.35378](https://arxiv.org/pdf/2610.35378) (by Ahtisham Ayyub et al.), does not test temperature scaling/ECE. This does not show the preprint does not exist, but the claim that H2 "is a replication in direction" is currently unsupported.

---

## 4. Missing technical specifications

| # | Item | What the code does now |
|---|---|---|
| S1 | Gate rule: pooled vs per-record | Pooled |
| S2 | Level of the across-seed t-interval | 95% (t = 2.262157) |
| S3 | Per-patient macro-F1 when a patient lacks a class | Class scores 0 unless predicted correctly (effectively 0 for an absent class), which lowers the value |
| S4 | Which secondaries get intervals, and their method | Four differences only; percentile 2.5/97.5, same patient resamples |
| S5 | Top-label over 5 outputs including Q | Yes |
| S6 | Temperature bounds and optimiser | (0.05, 10), bounded scalar NLL |
| S7 | ECE bins | [k/15, (k+1)/15), 1.0 in last |
| S8 | Order: resample → filter → window; detector input unfiltered | As stated |
| S9 | Checkpoint selection metric | DS1-Val 4-class macro-F1, strict improvement |
| S10 | NLL/Brier: true-Q excluded, 5-output probabilities; NoPostRR temperature-scaled not computed | As stated |
| S11 | Matched-beat definition; matched first/last/edge beats count as missed in end-to-end | As stated |
| S12 | False-detection reporting | Per-record FP counts; no rate |
| S13 | Evaluation software environment | Recorded at run time; torch and others not pinned before registration. Manifest env: Python 3.13.7, torch 2.14.1+cu126, numpy 2.5.5, scipy 1.18.1, sklearn 1.10.0, Windows 11 |
| S14 | Rehearsal status | No record that it was run (NOT VERIFIED). It does not exercise the official INCART load path (hashes, patient parsing, channel `II`) |
| S15 | Checkpoint preservation | No backup/archival statement; loss of `v3_artifacts/` would block the official run |

Static check done: `INCART_SHA256SUMS.txt` parses to 226 entries including all 75 × (hea, dat, atr); the patient regex on the committed comments gives 75 records / 32 patients. Actual data-file hashes NOT VERIFIED.

---

## 5. Previously reported issues (AUD-01 – AUD-17)

`REMEDIATION_REGISTER.md` is dated 2026-12-30 and its statuses are stale. The original independent audit is not in the repository, so these are judged from the register's descriptions.

| ID | Topic | Current state (my assessment) |
|---|---|---|
| AUD-01 | V1 local_rr future beats | Addressed for V3 (causal local_rr; README discloses) |
| AUD-02 | Missing D0.x / PREREG / code | **Partly open**: PREREG and code now exist; D0.1–D0.6 and log entries 14, 15, 20 unrecovered |
| AUD-03 | H1/H2 rules | Addressed (P1/P2 accepted; code matches) |
| AUD-04 | ECE / Q / zero support | **Partly open** (zero-support reporting missing) |
| AUD-05 | DS1-Val role | Addressed by P6; draft list incomplete |
| AUD-06 | Matching boundary | Addressed (width 55, D0.9). Local wfdb test NOT VERIFIED |
| AUD-07 | INCART preprocessing | **Partly open** (centering compatibility, offsets) |
| AUD-08 | README | Addressed, but L9 "No `PREREG_V3` exists yet" is now stale |
| AUD-09 | F/S concentration | Partly addressed (patients_with_class output; limitation in §9) |
| AUD-10 | Novelty literature check | **Open**; DOIs unverified |
| AUD-11 | Future samples / NoPostRR name | Addressed (renamed; §9 limitation) |
| AUD-12 | 201/202 | Addressed: correctly stated in draft §3 and README; P9 accepted |
| AUD-13 | Excluded symbols distort RR | Addressed for `n`; other removed symbols remain a rule choice |
| AUD-14 | Log inconsistencies | **Partly open**: no entry 21; no entries for D0.9, V3 training, gate run, runner; `PROTOCOL_PROPOSALS.md` header still "all PROPOSED"; D0.7 internal defects only noted |
| AUD-15 | Edge benchmark | Addressed by disclosure; draft makes no latency claim |
| AUD-16 | Training mapping | Addressed by P10 revised (locked npz unchanged) |
| AUD-17 | Reproducibility (line endings, wfdb version) | **Open** |
| TECH-G | STEP-1A guard bypass | Not replaced; audit-hook only proposed. Less relevant now because the official runner loads signals by design, but no technical barrier proves INCART signals were never read earlier |

---

## 6. Exact corrections needed in the preregistration (RECOMMENDATION)

Text-only (no code change):

1. **L3** → `Status: DRAFT until registered on OSF. After registration this file is not edited; changes go into a dated deviation note.`
2. **L7** → name the exposure: `DS2 results from an earlier V2 ablation (v2_02) had been seen before the V2 lock.`
3. **L10** → add full title, authors and DOI/arXiv ID after you have checked the paper. Otherwise delete the sentence, including "H2 ... is a replication in direction".
4. **L23** → `... standardised post_rr set to 0 in training, validation and test.`
5. **L26** → `DS1-Val was used for checkpoint selection (best 4-class macro-F1), temperature fitting (scalar NLL minimisation, bounds 0.05 to 10), the detector gate and code smoke tests.`
6. **§5** add: `INCART annotation positions are mid-QRS, whereas MIT-BIH training windows were centred on MIT-BIH annotation positions, generally at the R peak. No offset correction is applied; the effect on the results is unknown.`
7. **L52** → `15 equal-width bins [k/15,(k+1)/15), 1.0 in the last bin; top-label over the five softmax outputs; ...`
8. **§6** → `An across-seed 95% t-interval (df 9) ...`
9. **L66** → `The DS1-Val detector gate (pooled over five records, sensitivity and PPV >= 0.99) passed: 0.9965 and 1.0000 (lowest record sensitivity 0.9821, record 124).`
10. **L67** → depends on decision A1.
11. **§7** → depends on decision A2. Text-only option: `Unadjusted 95% intervals are given for the FULL minus NoPostRR differences in N/S/V macro-F1, the n-to-N analysis, and detector matched-beat and end-to-end macro-F1. All other secondary quantities are point estimates.` Also define per-patient macro-F1 for absent classes, and remove "and counted" (L35) if no counter is added.

Code changes (only with your approval, before registration):

12. Add `v3/incart_raw_comments.txt` and `v3/INCART_SHA256SUMS.txt` to `FROZEN`.
13. Do not reuse cached logits in official mode (or key the cache to HEAD and input hashes).
14. If kept as promised: save per-arm matched/end-to-end metrics, drop counts, zero-support replicate counts, and descriptive annotation offsets.
15. Make these in `run_incart.py` where possible. Editing `preprocess.py` or `train_v3.py` breaks the current match with the training-time code fingerprint and would need a documented explanation.

Records: add execution-log entries for D0.9, V3 training, the gate run and the runner; update the stale README line, proposal header and register.

---

## 7. Issues requiring your approval

| ID | Decision | Options |
|---|---|---|
| A1 | RF / CNN-only / RR-only | (a) keep them, as accepted in P12: needs code before the official run; (b) drop them: record a new dated decision that amends P12 and D0.7 §3, with the reason |
| A2 | Secondary intervals and outputs | (a) extend code to match the draft; (b) narrow the draft to match the code |
| A3 | Mid-QRS vs R-peak centering | (a) disclose only; (b) also pre-specify a descriptive offset report (already accepted in P10). Any re-centering of INCART windows would be a methodology change; I do not recommend deciding it after seeing outputs |
| A4 | Fixes E3 and E4 in the runner | approve / reject |
| A5 | P5 zero-support report | implement, or amend P5 |
| A6 | Ayub and Mosleh claim | provide the citation, or remove |
| A7 | Missing log entries and stale files | approve documentation update |

I have not inferred any approval that is not in the repository.

---

## 8. Final verdict

# **Major corrections required**

- The confirmatory core (H1, H2, bootstrap, outcome tables, model arms, seeds, mapping, matching width) is **consistent with the code**.
- Not ready to register as written: E1 (conflict with an accepted decision), E2 (promises the code does not fulfil), E3/E4 (freeze and cache gaps in the one-run protocol), and an unverified literature claim.
- After A1–A6 are decided and applied, a short re-check of the diff and one rehearsal run with its outcome recorded would be appropriate before the OSF registration. The centering question will remain a stated limitation unless you decide otherwise.
