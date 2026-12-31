# PREREG_V3: cost of next-beat RR information under zero-shot transfer to INCART

Status: DRAFT until registered on OSF. After registration this file is not edited; changes go into a dated deviation note.
This document is self-contained. Where it differs from earlier decision records, this document applies.

## 1. What was known before registration
- V1 had beat-level leakage. DS2 results from an earlier V2 ablation (v2_02) had been seen before the V2 lock. No DS2 result is used in V3.
- INCART: files downloaded and hash-verified, headers, patient comments and annotation symbol counts read. No model or detector has processed an INCART signal. The STEP-1A download preceded its written acceptance. Preflights before registration hashed the data files and read INCART headers and annotation positions; no signal samples were decoded. In records I04, I17, I35, I44, I57, I72 and I74 one beat annotation lies before the start of the signal.
- V3 training is complete. DS1-Val mean 4-class macro-F1 over 10 seeds was seen: FULL 0.6289, NoPostRR 0.6215. These values also selected checkpoints and are not evidence for H1.
- Pipeline rehearsals on DS1-Val (before registration) printed H1 and H2 style numbers, including a small FULL advantage and a lower ECE after temperature scaling. They used no INCART data and are not evidence.
- Ayub FE, Mosleh S. "Selective Arrhythmia Classification Across ECG Recording Sources: Decomposing Cross-Source Abstention Failure into Ranking Degradation and Threshold Shift". Zenodo, 2026 https://doi.org/10.5281/zenodo.25252364 (listed under "Cited by" at https://physionet.org/content/incartdb/1.0.0/, checked 2026-12-31). The following was read from a PDF copy of the preprint; identity of that copy with the Zenodo record was not checked. It reports on INCART that temperature scaling lowered ECE, with a different model and detected beats. H2 is informed by it.
- The original text of earlier decisions D0.1 to D0.6 was not recovered.

## 2. Question
How much does INCART 4-class macro-F1 change when a model cannot use the next-beat RR interval (post_rr), with everything else equal?

## 3. Data
- Training: MIT-BIH DS1-Train (17 records) from the locked V2 npz. DS1-Val: records 114, 124, 205, 220, 223.
- Records 201 (training) and 202 (DS2) share a subject. DS2 is not used in V3.
- Test: INCART 1.0.0, 75 records, 32 patients, lead II.

## 4. Models
- V2 model D (ECG plus RR, normalized focal loss, gamma 2, five outputs N, S, V, F, Q), recipe as in v2/common.py and v2/train_ablation.py.
- Arms: FULL (pre_rr, post_rr, local_rr, rr_ratio) and NoPostRR (same architecture, standardised post_rr set to 0 in training, validation and test).
- Seeds: 42, 123, 456, 789, 2024, 7, 31, 101, 314, 999.
- The 20 checkpoints, their temperatures and the RR mean and std are fixed by v3/results/train_manifest.json.
- DS1-Val was used for checkpoint selection (best 4-class macro-F1, strict improvement), temperature fitting (scalar NLL minimisation, bounds 0.05 to 10), the detector gate and code smoke tests and rehearsals.
- Evaluation uses the training environment (numpy, scipy, torch versions in the manifest) and wfdb 7.0.0; the run stops otherwise.

## 5. INCART preprocessing
- Resample 257 to 360 Hz (scipy resample_poly), 0.5 to 40 Hz fourth-order Butterworth with filtfilt, 256-sample window centred on the beat, per-beat z-score.
- Annotation index round(i*360/257). Every index must be within half a sample of the original time and inside the signal, else the run stops before inference. One exception (D0.12): a record's first annotation may lie before the start of the signal. It is kept for the RR intervals and, like every first beat, is not scored.
- Mapping: N = N, L, R, e, j, B; S = A, a, J, S; V = V, E; F = F; Q = /, f, Q. n is kept in the RR sequence and not scored. Other symbols are removed.
- RR in seconds; local_rr is the mean of up to ten intervals ending at the current beat. First and last beat of a record and windows outside the signal are dropped; the number of reference N, S, V, F beats not scored is reported.
- INCART annotations are mid-QRS, while MIT-BIH training windows were centred on MIT-BIH annotation positions, generally at the R peak. No offset correction is applied; the effect is unknown. The offset from each INCART beat annotation to the largest absolute filtered value within 150 ms is reported descriptively.
- The primary analysis uses reference annotation positions.

## 6. Confirmatory hypotheses (m = 2, family-wise alpha 0.05)
Statistic: mean over 10 seeds of the paired difference. Interval: percentile bootstrap over the 32 patients, B = 10000, generator seed 20261231, percentiles 1.25 and 98.75, same resamples for all arms and seeds. An across-seed 95% t-interval (df 9) is reported beside it and does not decide the claim.

### H1: d = macro-F1(FULL) - macro-F1(NoPostRR), classes N, S, V, F
True-Q beats are excluded; a predicted Q on another beat is an error. F1 is 0 when its denominator is 0. Two-sided. [L, U] is the interval.

| Condition | Wording |
|---|---|
| L >= 0.02 | cost established at or above the threshold |
| 0 < L < 0.02 and d >= 0.02 | cost detected; estimate above threshold, size uncertain |
| L > 0 and d < 0.02 | cost detected; estimate below threshold |
| L <= 0 <= U | no difference detected; if U < 0.02, a cost of 0.02 or more is not supported |
| U < 0 and d > -0.02 | NoPostRR better; estimate below threshold |
| -0.02 < U < 0 and d <= -0.02 | NoPostRR better; estimate beyond threshold, size uncertain |
| U <= -0.02 | NoPostRR better by at least the threshold |

### H2: d = ECE(FULL, temperature scaled) - ECE(FULL, unscaled)
Top-label ECE over the five softmax outputs, 15 equal-width bins [k/15, (k+1)/15) with 1.0 in the last, float64, pooled beats per seed, true-Q beats excluded. Temperature per seed was fitted on DS1-Val.

| Condition | Wording |
|---|---|
| U < 0 and d <= -0.01 | success |
| U < 0 and d > -0.01 | improvement detected, below threshold |
| L <= 0 <= U | no change detected |
| L > 0 and d < 0.01 | small worsening |
| L > 0 and d >= 0.01 | worsening |

## 7. Secondary analyses (descriptive)
Unadjusted 95% intervals (same patient resamples) are given only for the FULL minus NoPostRR differences in N/S/V macro-F1, and in 4-class (N, S, V, F) macro-F1 for the n-to-N analysis (n scored as N) and for detector matched beats and end-to-end beats. All other secondary quantities are point estimates.
- N, S, V macro-F1; per-class Se, +P, F1, support and number of patients; per-patient macro-F1 (a class absent in a patient scores 0); NLL and Brier (FULL raw and scaled, NoPostRR raw).
- Number of bootstrap replicates in which each class has no true beat.
- n mapped to N.
- Detector-based beats: wfdb 7.0.0 xqrs_detect on the unfiltered 360 Hz lead II, library defaults. Matching with compare_annotations, window_width 55 (up to 54 samples, 150 ms), one-to-one. Matched beats take the reference label; other detections shape RR only. Reported per arm as matched-beat metrics and as end-to-end metrics where every unscored reference N, S, V or F beat is a false negative. A matched reference beat lost to the first/last or window rule counts as missed. False detections are reported as counts.
- The DS1-Val detector gate (pooled over five records, sensitivity and PPV >= 0.99) passed: 0.9965 and 1.0000 (lowest record sensitivity 0.9821, record 124).
- Not performed: the Random Forest, CNN-only and RR-only comparisons accepted earlier (D0.7, D0.9 P12) were removed by decision D0.10 before any INCART processing, to keep the study on one question.

## 8. Run rules
- One official run of v3/run_incart.py, after this file and the OSF record are committed. The files listed as FROZEN in v3/run_incart.py (runner, analysis, preprocessing, training script, v2/common.py, this file, training manifest, gate result, patient comments, data checksum list) are frozen. The OSF registration text states the full 40-character hash of the registered commit; v3/OSF_REGISTRATION.txt records the same hash and is committed once. Saved predictions are never reused.
- If the run stops before a result file exists, the reason is recorded and the run may be repeated with unchanged code. Any code change is a documented deviation.
- No change to the primary analysis after INCART outputs exist. New ideas are separate studies.

## 9. Limitations stated in advance
- One external dataset, 32 patients, selected for coronary disease and ectopy. S and F are rare and concentrated.
- Both arms see 128 samples after the R-peak and use a zero-phase filter. NoPostRR is not a causal or real-time model; the claim concerns the next-beat RR input only.
- Primary results use reference beat positions. INCART annotations sit mid-QRS and were not manually corrected.
- One architecture. The bootstrap reflects patient sampling; seed variation is shown separately.
- No claim about clinical use or embedded latency.
