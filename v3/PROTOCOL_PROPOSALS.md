# V3 protocol proposals (2026-12-30)

Status of every item: PROPOSED. Nothing here is in force until the owner accepts it. These replace the earlier draft D0.8 where they differ.
d = 10-seed mean difference; [L, U] = 97.5% patient bootstrap interval.

## P1. H1 outcomes (d = macro-F1 FULL minus NoPostRR; threshold 0.02)
| Condition | Wording |
|---|---|
| L >= 0.02 | Cost established at or above the threshold |
| 0 < L < 0.02 and d >= 0.02 | Cost detected; estimate above threshold, size uncertain |
| L > 0 and d < 0.02 | Cost detected; estimate below threshold |
| L <= 0 <= U | No difference detected. If U < 0.02, add: a cost of 0.02 or more is not supported |
| U < 0 and d > -0.02 | NoPostRR better; estimate below threshold |
| -0.02 < U < 0 and d <= -0.02 | NoPostRR better; estimate beyond threshold, size uncertain |
| U <= -0.02 | NoPostRR better by at least the threshold |
Change from D0.7: "established" now needs the bound, not only the mean. This is stricter.

## P2. H2 outcomes (d = ECE calibrated minus uncalibrated, FULL; threshold -0.01)
| Condition | Wording |
|---|---|
| U < 0 and d <= -0.01 | Success (unchanged from D0.7) |
| U < 0 and d > -0.01 | Improvement detected, below threshold |
| L <= 0 <= U | No change detected |
| L > 0 and d < 0.01 | Small worsening |
| L > 0 and d >= 0.01 | Worsening |

## P3. ECE
Top-label, 15 equal-width bins on [0,1], float64, empty bins weigh 0. Computed over pooled beats per seed, then averaged over seeds. Same bins for both arms.

## P4. Q class
4-output model (N, S, V, F). Q beats are not trained on or scored, but stay in the RR sequence.
Consequence: V3 model D is not identical to the 5-output V2 model D. Alternative: keep 5 outputs and define how predicted Q is scored.

## P5. Bootstrap zero support
F1 = 2TP / (2TP + FP + FN); 0 if the denominator is 0. No redraws. Report how often a class has no true beats.
Consequence: such replicates shrink the difference toward 0.

## P6. DS1-Val uses (complete list)
Checkpoint selection (same rule as v2/train_ablation.py), per-seed temperature fitting, detector gate, code smoke test. No power-based go/no-go. Double use for checkpoint and temperature is stated as a limitation.

## P7. Model
V2 config D (RR + focal loss). FULL = 4 RR features; NoPostRR = pre_rr, local_rr, rr_ratio. Hyperparameters copied exactly from v2/common.py and v2/train_ablation.py. DS2 results are not used to change the choice.

## P8. Ten seeds
42, 123, 456, 789, 2024, 7, 31, 101, 314, 999.

## P9. Record 201
Keep in training. It keeps the V2 split. Disclose. (Removing it loses 128 of 730 training S beats, per the verification report.)

## P10. Preprocessing and labels
- INCART lead II (channel index 1), scipy resample_poly(up=360, down=257), then the V2 filter and per-beat z-score.
- Annotation index = round(i * 360 / 257).
- Alignment pass rule: |i360/360 - i257/257| <= 0.5/360 s and 0 <= i360 < signal length, for every annotation. Any failure stops the run before inference. Offsets to local QRS peaks are descriptive only.
- Mapping for both datasets: N = N, L, R, e, j, B; S = A, a, J, S; V = V, E; F = F; Q = /, f, Q.
- INCART n (32 beats): not scored in the primary analysis, kept in the RR sequence. "+" removed.
- Window edges and first/last beat rules: copied exactly from V2.

## P11. Matching window
Recommended: window_width = 55. wfdb 7.0.0 uses strict "<", so 55 accepts differences up to 54 samples (150 ms), as the D0.7 wording intends. Keeping 54 means a maximum of 53 (147 ms), and the text must say so.

## P12. Metrics
Primary: 4-class macro-F1 (H1), ECE (H2).
Secondary (descriptive): N/S/V macro-F1, per-class Se, +P, F1 and support, per-patient table, NLL, Brier, across-seed t-interval, n-to-N sensitivity, code C, Random Forest, CNN-only, RR-only.


## Status update 2026-12-31
The header above is historical. These proposals were accepted, some in revised form, in decision_log.md D0.9 and amended by D0.10.
