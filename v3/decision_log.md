# V3 decision log

Each decision has a status. Only the user changes a status (PROPOSED to ACCEPTED).

## D0.1 to D0.6
Locked in STEP-0 (ACCEPTED: STEP-0). Not repeated here.

## D0.7 (amends D0.2, D0.4, D0.5, D0.6)
Status: ACCEPTED on 2026-12-29 by user.

### 1. Primary contribution
Cost of next-beat RR information (post_rr) under zero-shot transfer, MIT-BIH DS1 to INCART, annotation-based beats.
Arms, same CNN waveform branch and training protocol:
- FULL: pre_rr, post_rr, local_rr, rr_ratio
- NOLOOK: pre_rr, local_rr, rr_ratio
The 256-sample window still contains 128 samples after the R-peak (about 0.36 s at 360 Hz). NOLOOK removes next-beat RR only. It is not a fully causal model. The claim is limited to next-beat RR.

### 2. Primary family: m = 2, family-wise alpha = 0.05
- H1: diff1 = macro-F1(FULL) minus macro-F1(NOLOOK), INCART, 4-class, primary mapping. Practical threshold: 0.02.
- H2: diff2 = ECE(calibrated FULL) minus ECE(uncalibrated FULL), INCART. Temperature fitted per seed on DS1-Val only. Practical threshold: -0.01.
- Interval: two-sided percentile bootstrap, B = 10000, per-hypothesis level 97.5% (alpha/m = 0.025).
- Resampling unit: INCART patient (32 clusters). The same patient resample is applied to both arms and all seeds.
- Statistic: mean over 10 seeds of the paired difference.
- Scope note: this interval reflects patient sampling only. Seed-to-seed variation is reported separately as an across-seed t-interval (10 seeds, df = 9, t = 2.262). Both are reported side by side. The primary claim uses the bootstrap interval.
- Outcome rules (pre-declared):
  (a) interval excludes 0 and diff1 >= 0.02: cost established at or above threshold.
  (b) interval excludes 0 and |diff1| < 0.02: detectable but below threshold.
  (c) interval includes 0: no detectable cost at this precision. No claim of absence is made.
- Direction: two-sided. No direction is assumed.
- H2 success: interval upper bound < 0 and mean diff2 <= -0.01.

### 3. Demoted to secondary (descriptive, not confirmatory)
- FULL vs CNN-only and FULL vs RR-only MLP (previously D0.4 H1a and H1b).
- Random Forest benchmark (D0.6 unchanged).
- Per-class Se and +P at full coverage, four AAMI classes.

### 4. Beat-source sensitivity (secondary, code C)
- Training: annotation-based DS1, unchanged.
- Test on INCART: beats located by wfdb.processing.xqrs_detect.
- Detector input rate: 360 Hz. Parameters: library defaults, fixed before any INCART run, recorded in the run manifest.
- Matching: detection within +/-150 ms of an annotation, implemented with wfdb.processing.compare_annotations.
- window_width = 54 samples at 360 Hz (150 ms). The docstring says it is the maximum absolute difference permitted, so the window is inclusive (|difference| <= 54).
- One-to-one matching rule: NOT YET CONFIRMED. Must be confirmed from the Comparator class docstring before PREREG_V3 is locked.
- Detector learning: learn=True uses only the record's own signal, no labels. For each record, log whether learning succeeded or the default configuration was used.
- RR features in code C come from detected R-peaks. The first and last detection of each record are dropped.
- Two metric sets are reported:
  (i) matched-beat metrics: only matched beats are used; missed annotations and unmatched detections are not counted.
  (ii) end-to-end metrics: missed annotations count as false negatives; unmatched detections go to a separate false-detection rate and are excluded from class metrics.
- Gate on DS1-Val (5 records) before any INCART run: sensitivity and PPV both >= 0.99 at +/-150 ms. The gate uses no INCART labels or outputs. If the gate fails, code C is not run on INCART and the failure is reported.
- Code C does not change the primary family.

### 5. Label mapping
- Primary: N = N, R, j, B; S = A, S; V = V; F = F; Q = descriptive only; excluded = +, n.
- Sensitivity: n mapped to N.
- Symbol meanings: installed wfdb 7.0.0 table.
- B mapped to N accepted on 2026-12-29 (see execution_log entry 19).

### 6. Data handling
- INCART resampled from 257 Hz to 360 Hz. Annotation sample indices scaled by 360/257 and rounded.
- A logged R-peak alignment check runs before any model.

### 7. Stop rules
- No INCART model inference before PREREG_V3 is committed and the OSF timestamp exists.
- No change to the primary analysis after INCART outputs exist.
- DS1-Val (5 records) is used only for code smoke tests and the detector gate. No power-based go/no-go decision.

## Correction note C1 (2026-12-30). A record of facts, not a decision
- D0.1 to D0.6: original text NOT RECOVERED. Remote refs and full remote history at ab0ef65 were searched; local reflog, stashes, editor history and chats were not. Their contents must not be reconstructed.
- D0.7 section 4 says the window is inclusive (|difference| <= 54). That is wrong for wfdb 7.0.0: compare() matches only |difference| < window_width, so 54 accepts at most 53 samples. Tested by the auditor on the PyPI wheel; the local environment is not yet verified. The approved parameter stays 54 until the owner changes it.
- Matching is one-to-one (greedy, in sample order; inputs must be sorted). The source for this is compare(), not the class docstring.
- Known D0.7 defects, not yet resolved: DS1-Val use in section 2 contradicts section 7; H1 has no rule for a negative result beyond the threshold; the header says D0.6 is amended while section 3 says unchanged.
- D0.8, if present above, remains PROPOSED. See PROTOCOL_PROPOSALS.md.


## D0.9 (accepted protocol items)
Status: ACCEPTED on 2026-12-31 by user.
- Accepted: P1, P2, P3, P5, P6, P8, P9, P11 (window_width = 55) and P12 as written in v3/PROTOCOL_PROPOSALS.md (commit f7bee8f).
- P4 revised: the model keeps the 5 outputs of V2 model D. Class weights and loss are unchanged. True-Q beats are not scored; a predicted Q on an N, S, V or F beat is an error.
- P7 revised (amends the D0.7 arm description): both arms use the same architecture and the V2 recipe. NoPostRR sets the standardised post_rr input to 0 (the DS1-Train mean) in training, validation and test.
- P10 revised: MIT-BIH uses the locked V2 npz unchanged. The INCART rules of P10 apply, and INCART RR features are standardised with the DS1-Train mean and std.
- Implementation details, to be restated in PREREG_V3 and changeable only before it is locked: temperature fitted as in V2 (bounded search 0.05 to 10); ECE bins are [k/15, (k+1)/15) with 1.0 in the last bin; bootstrap generator seed 20261231; percentile interval 1.25 to 98.75.


## D0.10 (after the pre-registration technical review)
Status: ACCEPTED on 2026-12-31. Basis: the owner's preferences for A1 to A7 and his written permission to implement the changes.
- A1: Random Forest, CNN-only and RR-only comparisons are removed. This amends D0.7 section 3 and D0.9 (P12). Reason: they are not needed for H1 or H2. No INCART signal had been processed.
- A2: secondary claims are narrowed to what the code produces; per-arm detector metrics are added.
- A3: the annotation-centering difference is disclosed and descriptive QRS offsets are reported (P10). Windows are not re-centred.
- A4: the patient comments and data checksum list are frozen; saved predictions are never reused.
- A5: bootstrap replicates without a class are counted (P5).
- A6: the Ayub and Mosleh reference is given with title, authors, venue and the page where it is listed.
- A7: documentation is reconciled by additions only.

## D0.11 (owner confirmation)
Status: ACCEPTED on 2026-12-31 by user, who typed ACCEPT in apply_phase5.py.
- Confirms D0.10. A1 to A7 are the item numbers of the technical review given to the owner; that review file is not stored in the repository.
- The Ayub and Mosleh reference stays in PREREG_V3 section 1.
- Registration check hardened and protocol wording clarified before registration.

## D0.12 (annotations before the signal start)
Status: ACCEPTED on 2026-12-31 by user, who typed ACCEPT in apply_d012.py.
- Finding: a preflight (headers and annotations only) showed one beat annotation at a negative sample in records I04, I17, I35, I44, I57, I72 and I74. PREREG_V3 section 5 would have stopped the official run.
- Rule: a record's first annotation may precede the signal. It is kept for RR intervals and is not scored. Any other position outside the signal still stops the run.
- Alternative not chosen: removing these annotations, which would also leave each following beat unscored.
- Decided before registration and before any INCART signal was processed.
