# V2 ECG arrhythmia edge AI: pre-registered ablation, calibration and CPU proxy benchmark

Status: Ready for review. Pre-registration: `v2/PREREG_V2.md` (lock commit `141e98e`; CHANGELOG entries 1–35).

## 1. Summary

- Question. Under a strict record-wise AAMI inter-patient protocol, do four RR-interval features increase S-class (SVEB) recall (H1)? Does bias calibration tuned on DS1 validation increase 4-class macro-F1 on DS2 (H2)?
- H1 is supported by the locked rule. For both paired comparisons, DS2 S recall was higher with RR features in 5 of 5 seeds: B minus A, mean +0.583; D minus C, mean +0.447.
- H2 is not supported by the locked rule. The calibrated arm differs from the uncalibrated arm in two ways. On seeds 123, 456 and 789, calibration changed no DS2 label. On seed 42, it changed 32 labels. All 32 were uncalibrated Q predictions on true N beats, and they were re-labelled N (30), V (1) and F (1). On seed 2024, the tuned N, S and V bias (with Q bias −2) changed 3,011 labels and lowered macro-F1 by 0.025 on that seed. S predictions rose from 1,645 to 3,254, and S precision fell from 0.585 to 0.399 (CHANGELOG 35). The mean H2 difference is −0.005, positive in 1 of 5 seeds. H2 therefore does not test calibration as a method (Section 6, item 5).
- Selected configuration (margin rule applied): D_ECG_RR_Focal.
- The selected configuration (D) is not the best configuration on DS2. B_ECG_RR_CE has higher mean DS2 macro-F1 (0.6341 against 0.6234) and higher S recall (0.6316 against 0.5527). This comparison is descriptive and post hoc, and it does not change the selection (CHANGELOG 32).
- CPU proxy benchmark (AMD Ryzen 5 7535HS, model forward only): FP32 median 0.552 ms per beat at 1 thread. The Linear-only INT8 variant was slower (0.628 ms) and only 3.4% smaller on disk. INT8 accuracy was not measured.
- Every DS2 result here is a re-evaluation. DS2 was evaluated in an earlier pre-lock experiment (Section 2).

## 2. Prior exposure and timeline

**Prior exposure.** The earlier ablation notebook `v2_02` (Google Colab) evaluated all 25 runs on DS2 before the pre-registration was locked. It used a 4-class formula, `np.mean(f1[:4])` over labels 0–4, which did not remove true Q beats. The pre-registration was locked after those outputs were viewed. DS2 is therefore not a blind test for any configuration in this report. The DS2 results below use the locked formula and are labelled as re-evaluations.

**Timeline.** Each stage was run after the corresponding commit.

| Stage | Event | Commit |
|---|---|---|
| Before lock | `v2_02` ablation, including DS2 (Colab, earlier formula) | n/a |
| Lock | `v2/PREREG_V2.md` locked (file SHA-256 `1ACF8426…A066635`) | `141e98e` |
| Lock | `v2/DATA_ENV_LOCK.json` (SHA-256 `C44C96…FE8360`) | `692995a` |
| After lock | CHANGELOG 1–10 | `71546f3` |
| After lock | `common.py`, `.gitignore` | `747cc98` |
| After lock | `average=None` in `common.py`; `__pycache__/` ignored | `0775fce` |
| Before official stage 1 | CHANGELOG 11–14 | `f6c2700` |
| Official stage 1 (DS1 validation only) | `train_ablation.py` | `98cd7ea` |
| After stage-1 validation summary was viewed, before calibration | CHANGELOG 15–19 | `2853b93` |
| Before calibration run | `calibrate_and_eval.py` | `a78042e` |
| Calibration run | Freeze written, then DS2 evaluation | n/a |
| After DS2 results were viewed | CHANGELOG 20–27 (benchmark procedure) | `47e27a3` |
| Before benchmark run | `benchmark_cpu_proxy.py` | `851cdec` |
| After benchmark | `report_tables.py` | `f48815b` |
| After benchmark | Frozen summary artifacts and `report_tables.md` copied to `v2/results/` (7 files) | `74c3666` |
| After DS2 results were viewed | CHANGELOG 28–31 | `70f59f3` |
| After DS2 results were viewed | CHANGELOG 32–34 (post-DS2 disclosures and seed-42 check) | `35fef1c` |
| After benchmark | Reproducibility artifacts (39 files) and `SHA256SUMS.txt` added under `v2/results/` (46 files total) | `64db6ff` |
| After DS2 results were viewed | Read-only seed-2024 breakdown: `v2/breakdown_seed2024.py` | `8d88033` |
| After DS2 results were viewed | CHANGELOG 35 (post-freeze seed-2024 breakdown) | `f7e02af` |
| After DS2 results were viewed | Breakdown output copied to `v2/results/breakdown_seed2024/`; `SHA256SUMS.txt` updated (47 files total) | `022e48b` |
| After DS2 results were viewed | This report (`v2/REPORT_V2.md`) | this commit |

## 3. Methods (summary; full specification in the pre-registration)

- **Data.** MIT-BIH Arrhythmia Database, AAMI inter-patient split. Four paced records (102, 104, 107, 217) excluded. DS1 is split record-wise into Train (17 records, 40,180 beats) and Validation (5 records, 10,797 beats). DS2 is the test set (22 records, 49,668 beats). Beats are 256 samples, bandpass filtered (0.5–40 Hz). Four RR features are added. Record overlap between splits is zero. See Section 7 for source attribution and licence.
- **Models.** Five configurations (A–E) defined by RR features, SE block and focal loss, five seeds each (42, 123, 456, 789, 2024). Architecture `ControlledECGNet` (136,165–145,185 parameters: 136,165 for A and C; 145,185 for E). Loss `NormalizedFocalLoss` with clipped inverse-frequency class weights. AdamW, cosine schedule, gradient clipping at 1.0, up to 30 epochs, early stopping with patience 7 on DS1 validation 4-class macro-F1.
- **Selection (7.1).** Highest mean DS1 validation 4-class macro-F1 over seeds. If the top two differ by less than 0.01, the configuration with fewer components is chosen.
- **Calibration (7.2–7.3).** Per seed, a temperature T fitted by unweighted cross-entropy on DS1 validation. A bias grid of 11 × 11 × 11 values in [−1, 1] for N, S and V (step 0.2). F bias fixed at 0, Q bias fixed at −2. Hard constraints on DS1 validation: S recall ≥ 0.65 and V recall ≥ 0.85. Objective: 4-class macro-F1. Fallback if no grid point is feasible: [0, 0, 0, 0, −2]. Because `argmax(logits / T + b) = argmax(logits + T·b)`, the effective offset on raw logits is `T × b` (Appendix B; CHANGELOG 33).
- **Primary metric (Section 4).** 4-class macro-F1 over N, S, V, F. True Q beats are removed. A predicted Q for a true N, S, V or F beat counts as a false negative.
- **Benchmark (Section 8).** Single-beat forward pass timing on CPU. FP32 TorchScript and Linear-only dynamic INT8 TorchScript. Threads 1 (primary) and 6. 50 warm-up calls, then 5 repeats of 500 calls.

## 4. Results

### 4.1 Stage 1: DS1 validation (official run)

Mean and sample standard deviation (ddof = 1) of the best-checkpoint 4-class macro-F1 over five seeds.

| Configuration | Components | Mean | Std |
|---|---|---|---|
| A_ECG_CE | 0 | 0.5617 | 0.0162 |
| B_ECG_RR_CE | 1 | 0.6261 | 0.0119 |
| C_ECG_Focal | 1 | 0.5930 | 0.0086 |
| D_ECG_RR_Focal | 2 | 0.6287 | 0.0090 |
| E_SE_RR_Focal | 3 | 0.6337 | 0.0241 |

### 4.2 Selection (7.1)

The top two configurations are E (0.63370) and D (0.62873). The gap is 0.00497, which is below 0.01. The margin rule therefore selects the configuration with fewer components, D_ECG_RR_Focal. Configuration B is also within 0.01 of the top; see Section 6, item 3.

### 4.3 Calibration (7.2–7.3, frozen before DS2)

| Seed | Temperature T | Bias [N, S, V, F, Q] | Feasible grid points (of 1,331) | Fallback used |
|---|---|---|---|---|
| 42 | 0.9151 | [0, 0, 0, 0, −2] | 0 | yes |
| 123 | 0.6319 | [0, 0, 0, 0, −2] | 0 | yes |
| 456 | 0.7601 | [0, 0, 0, 0, −2] | 0 | yes |
| 789 | 0.6029 | [0, 0, 0, 0, −2] | 0 | yes |
| 2024 | 0.7410 | [−1.0, 1.0, 0.6, 0, −2] | 3 | no |

No seed reached the temperature bounds. Four of five seeds had no feasible grid point, so for those seeds no N, S or V bias was applied.

### 4.4 Hypotheses (DS2, paired by seed, uncalibrated unless stated)

| Seed | H1: S recall, B − A | H1: S recall, D − C | H2: 4F1, calibrated − uncalibrated (D) |
|---|---|---|---|
| 42 | +0.2070 | +0.3709 | +0.00003 |
| 123 | +0.6531 | +0.3115 | 0.0000 |
| 456 | +0.7086 | +0.5185 | 0.0000 |
| 789 | +0.5888 | +0.6471 | 0.0000 |
| 2024 | +0.7576 | +0.3856 | −0.0251 |
| Mean | **+0.5830** | **+0.4467** | −0.0050 |
| Positive seeds | 5/5 | 5/5 | 1/5 |
| Supported | yes | yes | no |

H1 is supported under the locked rule, which requires a positive mean and at least 4 of 5 positive seeds. This is a sign-consistency rule, not a significance test. S recall is not affected by the Q-removal rule, because that rule changes only rows whose true label is Q.

### 4.5 Exploratory: E minus D (descriptive only)

| Metric | Mean difference | Std (ddof = 1) | Per-seed values |
|---|---|---|---|
| 4-class macro-F1 | −0.0329 | 0.0519 | +0.018, −0.044, −0.048, +0.016, −0.106 |
| S recall | −0.1497 | 0.1743 | +0.087, −0.133, −0.266, −0.072, −0.363 |
| V recall | +0.0032 | 0.0445 | −0.024, −0.031, −0.001, +0.080, −0.008 |
| F recall | +0.0423 | 0.0721 | +0.072, +0.152, +0.021, −0.003, −0.031 |

The SE block did not improve DS2 macro-F1 or S recall. Its effect is not significant, and it is reported descriptively only.

### 4.6 Additional DS2 tables

#### DS2 summary (re-evaluation, PREREG Section 0)

| Configuration | 4-class macro-F1 | S recall | V recall | Acc (4-class, Q removed) | 5-class macro-F1 | Acc (5-class) | Q predicted for non-Q |
|---|---|---|---|---|---|---|---|
| A_ECG_CE | 0.4501 ± 0.0169 | 0.0486 ± 0.0126 | 0.8485 ± 0.0397 | 0.9050 ± 0.0154 | 0.3599 ± 0.0135 | 0.9049 ± 0.0154 | 2.4 ± 3.9 |
| B_ECG_RR_CE | 0.6341 ± 0.0437 | 0.6316 ± 0.2097 | 0.9213 ± 0.0508 | 0.9530 ± 0.0103 | 0.5088 ± 0.0316 | 0.9528 ± 0.0103 | 8.8 ± 19.1 |
| C_ECG_Focal | 0.4437 ± 0.0324 | 0.1060 ± 0.0360 | 0.8554 ± 0.0214 | 0.8713 ± 0.0188 | 0.3548 ± 0.0259 | 0.8712 ± 0.0188 | 4.6 ± 10.3 |
| D_ECG_RR_Focal (selected) | 0.6234 ± 0.0228 | 0.5527 ± 0.1434 | 0.9304 ± 0.0478 | 0.9455 ± 0.0131 | 0.4986 ± 0.0183 | 0.9454 ± 0.0131 | 7.8 ± 13.9 |
| E_SE_RR_Focal | 0.5905 ± 0.0613 | 0.4031 ± 0.2167 | 0.9336 ± 0.0096 | 0.9458 ± 0.0158 | 0.4723 ± 0.0490 | 0.9457 ± 0.0158 | 4.4 ± 6.3 |
| D_ECG_RR_Focal (calibrated) | 0.6184 ± 0.0254 | 0.5893 ± 0.1569 | 0.9331 ± 0.0493 | 0.9374 ± 0.0218 | 0.4946 ± 0.0203 | 0.9373 ± 0.0218 | 0.0 ± 0.0 |

The mean calibrated S recall (0.5893) is higher than the uncalibrated mean (0.5527) by 0.0366. This equals seed 2024's change (0.7070 − 0.5240 = 0.1830) divided by five. Seeds 42, 123, 456 and 789 change no S prediction, so the S-recall gain comes entirely from seed 2024. Seed 2024 also shows the S precision loss (0.5848 to 0.3989), which is not in this table (Appendix C).

#### Per-class results for the selected configuration (Q removed, DS2)

| Variant | Class | Precision | Recall | F1 |
|---|---|---|---|---|
| uncalibrated | N | 0.9760 ± 0.0044 | 0.9709 ± 0.0159 | 0.9734 ± 0.0074 |
| uncalibrated | S | 0.6527 ± 0.0671 | 0.5527 ± 0.1434 | 0.5871 ± 0.0839 |
| uncalibrated | V | 0.8905 ± 0.0998 | 0.9304 ± 0.0478 | 0.9058 ± 0.0493 |
| uncalibrated | F | 0.0545 ± 0.0742 | 0.0351 ± 0.0380 | 0.0275 ± 0.0231 |
| calibrated | N | 0.9781 ± 0.0061 | 0.9600 ± 0.0285 | 0.9687 ± 0.0126 |
| calibrated | S | 0.6156 ± 0.1331 | 0.5893 ± 0.1569 | 0.5785 ± 0.0902 |
| calibrated | V | 0.8790 ± 0.1006 | 0.9331 ± 0.0493 | 0.9009 ± 0.0478 |
| calibrated | F | 0.0505 ± 0.0734 | 0.0412 ± 0.0430 | 0.0256 ± 0.0221 |

Seeds 123, 456 and 789 change no label. The mean change in each class is therefore exactly (seed-42 change + seed-2024 change) ÷ 5. Seed-42 per-class F1 changes are N +0.000344, S 0.000000, V −0.000147 and F −0.000077 (macro-F1 +0.000030). Seed-2024 per-class F1 changes are N −0.023605, S −0.042695, V −0.024773 and F −0.009376 (macro-F1 −0.025112).

#### Confusion matrices for the selected configuration

The matrices include Q. Row totals are 44,218 / 1,836 / 3,219 / 388 / 7. The primary metric excludes the Q row.

**uncalibrated** (mean count per seed, DS2)

| true \ predicted | N | S | V | F | Q |
|---|---|---|---|---|---|
| N | 42930.4 | 492.8 | 162.6 | 624.4 | 7.8 |
| S | 592.8 | 1014.8 | 214.6 | 13.8 | 0.0 |
| V | 129.4 | 68.4 | 2995.0 | 26.2 | 0.0 |
| F | 333.4 | 0.4 | 40.6 | 13.6 | 0.0 |
| Q | 2.8 | 0.0 | 4.2 | 0.0 | 0.0 |

**calibrated** (mean count per seed, DS2)

| true \ predicted | N | S | V | F | Q |
|---|---|---|---|---|---|
| N | 42449.8 | 739.8 | 194.0 | 834.4 | 0.0 |
| S | 515.2 | 1082.0 | 223.2 | 15.6 | 0.0 |
| V | 118.2 | 75.4 | 3003.6 | 21.8 | 0.0 |
| F | 323.6 | 1.0 | 47.4 | 16.0 | 0.0 |
| Q | 2.4 | 0.0 | 4.6 | 0.0 | 0.0 |

#### PR-AUC against chance (secondary, PREREG Section 5)

| Class | Chance PR-AUC (DS2 prevalence) | PR-AUC (uncalibrated, T = 1) |
|---|---|---|
| N | 0.89027 | 0.9923 ± 0.0021 |
| S | 0.03697 | 0.5571 ± 0.1084 |
| V | 0.06481 | 0.9713 ± 0.0074 |
| F | 0.00781 | 0.0195 ± 0.0066 |
| Q | 0.00014 | 0.0108 ± 0.0117 |

PR-AUC is computed from `softmax(logits / T)` and never includes the bias. The "calibrated" PR-AUC in the JSON therefore depends only on temperature. It is not reported as a calibration result.

### 4.7 CPU proxy benchmark (Section 8)

Setup: AMD Ryzen 5 7535HS (12 logical cores), Windows 11, PyTorch 2.14.1+cu126. Power plugged in, high-performance power plan, browser and background applications closed.

| Precision | Threads (intra-op) | Median (ms) | Std (ms, ddof = 1) | p95, pooled (ms) |
|---|---|---|---|---|
| FP32 | 1 | 0.5521 | 0.0593 | 0.8786 |
| FP32 | 6 | 0.4680 | 0.0229 | 0.6283 |
| INT8 | 1 | 0.6283 | 0.0121 | 0.7256 |
| INT8 | 6 | 0.6342 | 0.0584 | 0.8547 |

INT8 divided by FP32 median: 1.14 at 1 thread, 1.36 at 6 threads.

Repeat medians for FP32 at 1 thread were 0.540, 0.540, 0.680, 0.570 and 0.552 ms. The third repeat is an outlier and accounts for most of the spread.

| Item | Value |
|---|---|
| Total parameters (D) | 139,557 |
| Parameters in `nn.Linear` (quantized) | 11,845 (8.49%), in 4 modules |
| Other parameters (stay FP32) | 127,712 |
| TorchScript size, FP32 / INT8 | 646,296 / 624,092 bytes (−3.44%) |

Parity checks (500 inputs, no labels used):
- Eager against TorchScript, maximum absolute logit difference: 0.0 for FP32 and for INT8.
- INT8 against FP32, top-1 agreement: 1.00.
- Predicted class counts [N, S, V, F, Q]: [495, 5, 0, 0, 0] for both precisions.

## 5. Post-freeze read-only diagnostics

After the DS2 results were viewed, three read-only, descriptive diagnostics were run (Appendices A and C; CHANGELOG 30, 34 and 35). They changed no frozen value. The first reports, for each seed, the number of DS2 labels changed by calibration and the best value of each DS1 validation constraint metric among grid points that satisfy the other constraint. The second inspects the 32 changed DS2 beats on seed 42. The third decomposes the 3,011 changed DS2 beats on seed 2024.

| Seed | DS2 labels changed by calibration | DS1 val, uncalibrated S / V recall | Best S recall with V ≥ 0.85 (bias) | Best V recall with S ≥ 0.65 (bias) |
|---|---|---|---|---|
| 42 | 32 | 0.441 / 0.856 | 0.545 at [−1, 1, −1, 0, −2] | none |
| 123 | 0 | 0.460 / 0.888 | 0.629 at [−1, 1, −1, 0, −2] | none |
| 456 | 0 | 0.498 / 0.792 | 0.610 at [−1, 1, 0, 0, −2] | none |
| 789 | 0 | 0.563 / 0.680 | none | 0.770 at [−1, 0.6, 1, 0, −2] |
| 2024 | 3011 | 0.568 / 0.778 | 0.653 at [−1, 1, 0.2, 0, −2] | 0.897 at [−1, 1, 0.6, 0, −2] |

Interpretation:
- On seeds 123, 456 and 789, calibrated and uncalibrated predictions are identical on DS2.
- On seed 42, the 32 changed labels were all uncalibrated Q predictions on true N beats (re-labelled N 30, V 1, F 1). They come from the Q bias alone, because seed 42 has the fallback bias.
- On seed 2024, 3,011 labels changed. The full descriptive, post-hoc breakdown is in Appendix C and CHANGELOG 35.
- Constraint feasibility across the frozen grid: on seeds 42, 123 and 456, S recall ≥ 0.65 was not reached at any grid point; on seed 789, V recall ≥ 0.85 was not reached at any grid point; on seed 2024, both constraints were reached separately and jointly at 3 of 1,331 points. On all five seeds, at least one of the best grid points lies on the edge of the frozen grid (`b_n = −1`, `b_s = +1`, or `b_v = ±1`). Because uncalibrated validation S recall was 0.44–0.57, reaching 0.65 pushed against or beyond the `b_s = +1` bound. Changing the grid now would be post hoc and is not done here.

## 6. Limitations

1. **DS2 prior exposure.** DS2 was evaluated in the pre-lock experiment with a different formula. All DS2 results are re-evaluations and must not be presented as confirmatory evidence.
2. **Validation split.** The DS1 validation split was chosen by an exhaustive search over record combinations, using label proportions in DS1. Model performance was not used, but labels were.
3. **Selection margin.** The locked margin rule compares only the top two configurations. Configuration B (one component) lies 0.00765 below the top configuration E, and within 0.01 of it. Under an alternative reading that considers every configuration within the margin, B would be selected. The locked rule was applied. This is recorded in CHANGELOG 29. After DS2 results were viewed, B_ECG_RR_CE showed higher DS2 macro-F1 (0.6341 ± 0.0437 vs. 0.6234 ± 0.0228) and S recall (0.6316 vs. 0.5527) than the selected D. This comparison is descriptive and post hoc. It does not change the selection (CHANGELOG 32).
4. **Infeasible constraints.** On four of five seeds, no grid point met both validation constraints: seeds 42, 123 and 456 never reached S recall ≥ 0.65 anywhere in the frozen grid, and seed 789 never reached V recall ≥ 0.85. Only seed 2024 satisfied both constraints jointly (3 of 1,331 points). The frozen grid boundary (`b_s = +1`, `b_n = −1`, `b_v = ±1`) was an active constraint on all five seeds; because uncalibrated validation S recall ranged from 0.44 to 0.57, reaching 0.65 generally required moving outside the grid. Whether a wider grid would have been feasible is unknown.
5. **H2 is confounded, and the seed-2024 result is descriptive.** On seeds 123, 456 and 789, the calibrated arm changes no label. On seed 42, it changes 32 labels through the Q bias alone. On seed 2024, the tuned bias also applies (N −1, S +1, V +0.6, Q −2) and changes 3,011 labels. The one-at-a-time check (Appendix C) shows that no single component explains the joint effect. The N and S components each add predicted S beats (654 and 780). Together they add 1,609, which is more than their sum. The single-component macro-F1 changes sum to −0.0058, against a joint change of −0.0251. This interaction is descriptive. It does not isolate calibration as a method, and "H2 not supported" must not be read as "calibration does not help."
6. **The tuned-calibration effect rests on one seed.** Only seed 2024 had a feasible grid point (3 of 1,331). On that seed, the tuned bias raised DS2 S recall from 0.524 to 0.707, but lowered S precision from 0.585 to 0.399 and macro-F1 by 0.025. Of the 1,609 new S predictions, 336 are correct (precision 0.209). On seed 2024, 5-class accuracy fell by 4.11 percentage points.
7. **Temperature.** Fitted temperatures ranged from 0.60 to 0.92. PR-AUC is computed from `softmax(logits / T)` without bias, so calibrated and uncalibrated PR-AUC are not directly comparable (CHANGELOG 28).
8. **Rare classes.** Q has 8 training beats, 0 validation beats and 7 test beats. F has 34 validation beats and 388 test beats. Q metrics are descriptive only. F-related results are unstable. A Q class weight of 15 on 8 beats may cause overfitting.
9. **Single dataset.** Results come from MIT-BIH only. External validation on INCART or SVDB, as planned in Phase 2, has not been run.
10. **Cross-environment variation.** The local run is the official run. It differs from `v2_02`, which ran on Colab with different hardware and library versions. For seed 42, the B − A S-recall difference was 0.297 in the legacy run and 0.207 locally. Deterministic cuDNN settings do not guarantee identical results across environments. The dataset file was generated in Colab, and the exact Colab runtime versions were not logged.
11. **Benchmark scope.** The benchmark is a CPU proxy on a laptop CPU. It is not a microcontroller or ESP32 measurement. It measures model forward time only. It excludes the wait for the next beat required by `post_rr`, which is about one RR interval. It also excludes device I/O.
12. **Benchmark inputs.** All 500 inputs come from record 100. The model predicted only N and S on them, so the parity check says nothing about V or F predictions. This affects no accuracy claim, because the benchmark makes none.
13. **INT8.** Only the four `nn.Linear` modules are quantized, which is 8.49% of parameters. The file size changed by −3.4%. Latency was higher than FP32 at both thread settings, and the cause was not investigated. INT8 accuracy on DS2 was not measured under the pre-registration. INT8 is therefore not a deployment candidate on the present evidence.
14. **Threads.** Single-thread results set intra-op threads to 1. The inter-op thread count stayed at its default of 6.
15. **Measurement noise.** Five repeats per condition. Thermal and background effects are possible, and one FP32 repeat is an outlier.
16. **Pre-registration amendments and timing.** Entries 28–35 were written after DS2 results were viewed. Entries 32–35 are post hoc and descriptive. Entries 15–19 were written after the DS1 validation summary was viewed. Each entry states its timing.

## 7. Reproducibility, artifacts and data attribution

- `v2/results/` contains the stage-1 manifest and run records (`run_manifest.json`, `runs/`), validation summary (`validation_summary.json`), calibration freeze files (`calibration.json`, `calibration.sha256`), DS2 results (`ds2_results.json`), report tables (`report_tables.md`), benchmark summary (`benchmark_summary.json`), the bias-grid files (`bias_grid/`), the DS2 logits for the selected configuration (`ds2_logits/` for D), the benchmark inputs (`bench_inputs_ds2_first500.npz`) and both TorchScript artifacts (`fp32_ts.pt`, `int8_ts.pt`).
- `v2/results/breakdown_seed2024/seed2024_breakdown.json`, the output of `v2/breakdown_seed2024.py` (commit `8d88033`), is added to `SHA256SUMS.txt` (commit `022e48b`). CHANGELOG 35 is at commit `f7e02af`.
- Checkpoints are not included except the seed-42 checkpoint of D (`D_ECG_RR_Focal_seed42.pt`), which is the benchmark source.
- `v2/results/SHA256SUMS.txt` lists the SHA-256 of every copied file (47 files).
- Code commits are listed in Section 2.

**Data source and licence.** The ECG recordings come from the MIT-BIH Arrhythmia Database, version 1.0.0 (Moody G, Mark R. MIT-BIH Arrhythmia Database, version 1.0.0. PhysioNet, 2005; RRID:SCR_007345; https://doi.org/10.13026/C2F305; original publication: Moody GB, Mark RG. The impact of the MIT-BIH Arrhythmia Database. *IEEE Engineering in Medicine and Biology Magazine*, 2001;20(3):45–50; https://doi.org/10.1109/51.932724). They are distributed through PhysioNet (Pollard T, Moody BE, Lehman L, Gow B, Fernandes C, Xie C, Johnson A, Mark RG, Heldt T. PhysioNet as a global platform for biomedical research. *Nature Health*, 2026; https://doi.org/10.1038/s44360-026-00096-z; originally Goldberger AL, et al. PhysioBank, PhysioToolkit, and PhysioNet. *Circulation*, 2000;101(23):e215–e220). The inter-patient split follows de Chazal P, O'Dwyer M, Reilly RB (*IEEE Transactions on Biomedical Engineering*, 2004;51(7):1196–1206). The AAMI beat grouping follows ANSI/AAMI EC57. PhysioNet distributes the database under the Open Data Commons Attribution License v1.0.

**Derived files in this repository.** `v2/results/bench_inputs_ds2_first500.npz` contains 500 preprocessed beat windows (256 samples, bandpass-filtered and z-scored) and 500 sets of four derived RR features. All come from the first 500 beats of record 100 in the DS2 test split, in file order. The file contains no labels and no unprocessed signal. `v2/results/ds2_logits/` contains model outputs together with the AAMI labels of the same DS2 beats. Both are derived from the database. They are redistributed here under the same licence and with this attribution. The repository does not redistribute the full dataset (confirmed: `git ls-files data` returns no tracked files).

**Use notice.** This is research code and output. It is not a medical device and has not been validated for clinical use.

## 8. Conclusion

Under the locked protocol, RR-interval features consistently increased S-class recall on DS2 in all five seeds, for both paired comparisons. The margin rule selected the configuration with two components, D. Calibration, as implemented, could not be evaluated as a method: the constraints were infeasible on four seeds, and the calibrated arm reduced to Q-suppression on seed 42 (32 beats), no change on seeds 123, 456 and 789, and a tuned-bias shift on seed 2024 that raised S recall at the cost of S precision and macro-F1. The benchmark shows no speed or size benefit from Linear-only INT8 for this model. The results are a re-evaluation on a dataset already seen before the lock. The next evidence should come from an independent dataset.

---

## Appendix A: post-freeze diagnostic scripts (as run, read-only)

*Note: The scripts below were run against `v2_artifacts/calibrate_and_eval`. When reproducing from the repository copy, replace `root` with `Path("v2/results")`.*

**1. Per-seed label changes and constraint-boundary check (CHANGELOG 30):**

```python
import json, numpy as np
from pathlib import Path

root = Path("v2_artifacts/calibrate_and_eval")
cal = json.loads((root / "calibration.json").read_text(encoding="utf-8"))

for p in cal["per_seed"]:
    seed = p["seed"]
    name = f"{cal['selected_configuration']}_seed{seed}"

    logits = np.load(root / "ds2_logits" / f"{name}.npz")["logits"]
    plain = logits.argmax(axis=1)
    calib = (logits / p["T"] + np.array(p["bias"], dtype=np.float32)).argmax(axis=1)
    print(f"seed {seed}: DS2 labels changed by calibration = {int((plain != calib).sum())}")

    v = p["val_uncalibrated"]
    print(f"  val uncalibrated: S={v['S_recall']:.3f}, V={v['V_recall']:.3f}")
    rows = json.loads((root / "bias_grid" / f"seed{seed}.json").read_text(encoding="utf-8"))
    s_ok = [r for r in rows if r["V_recall"] >= 0.85]
    v_ok = [r for r in rows if r["S_recall"] >= 0.65]
    if s_ok:
        b = max(s_ok, key=lambda r: r["S_recall"])
        print(f"  best S with V>=0.85: S={b['S_recall']:.3f} at bias {b['bias']}")
    if v_ok:
        b = max(v_ok, key=lambda r: r["V_recall"])
        print(f"  best V with S>=0.65: V={b['V_recall']:.3f} at bias {b['bias']}")
```

**2. Seed-42 changed-beats breakdown (CHANGELOG 34):**

```python
import json, numpy as np
from pathlib import Path

root = Path("v2_artifacts/calibrate_and_eval")
cal = json.loads((root / "calibration.json").read_text(encoding="utf-8"))
p = next(x for x in cal["per_seed"] if x["seed"] == 42)
d = np.load(root / "ds2_logits" / f"{cal['selected_configuration']}_seed42.npz")
logits, y = d["logits"], d["y"]

plain = logits.argmax(axis=1)
calib = (logits / p["T"] + np.array(p["bias"], dtype=np.float32)).argmax(axis=1)
ch = plain != calib
print("changed:", int(ch.sum()))
print("uncal pred:", np.unique(plain[ch], return_counts=True))
print("calib pred:", np.unique(calib[ch], return_counts=True))
print("true class:", np.unique(y[ch], return_counts=True))
```

## Appendix B: effective bias offsets on raw logits (CHANGELOG 33)

Because `argmax(logits / T + b) = argmax(logits + T·b)`, the table below reports the effective offset `T × b` applied to raw logits for each seed of the selected configuration `D_ECG_RR_Focal`.

| Seed | Temperature T | Bias [N, S, V, F, Q] | Effective offset on raw logits (`T × b`) [N, S, V, F, Q] |
|---|---|---|---|
| 42 | 0.9151 | [0, 0, 0, 0, −2] | [0, 0, 0, 0, −1.830] |
| 123 | 0.6319 | [0, 0, 0, 0, −2] | [0, 0, 0, 0, −1.264] |
| 456 | 0.7601 | [0, 0, 0, 0, −2] | [0, 0, 0, 0, −1.520] |
| 789 | 0.6029 | [0, 0, 0, 0, −2] | [0, 0, 0, 0, −1.206] |
| 2024 | 0.7410 | [−1, 1, 0.6, 0, −2] | [−0.741, 0.741, 0.445, 0, −1.482] |

## Appendix C: post-freeze, descriptive breakdown of seed 2024 (CHANGELOG 35)

Produced by `v2/breakdown_seed2024.py` (commit `8d88033`); output archived at `v2/results/breakdown_seed2024/seed2024_breakdown.json` (SHA-256 `4F3E4C3A03A5230822A98DCED106DD408DCFDD72CAA94510A42CE748A445DFA3`).

### C.1 Transition matrix, seed 2024, D (changed beats only; rows uncalibrated, columns calibrated)

| From \ To | N | S | V | F | Q |
|---|---|---|---|---|---|
| N | 0 | 1,560 | 280 | 1,089 | 0 |
| S | 0 | 0 | 0 | 0 | 0 |
| V | 0 | 31 | 0 | 0 | 0 |
| F | 0 | 18 | 26 | 0 | 0 |
| Q | 1 | 0 | 3 | 3 | 0 |

### C.2 One-at-a-time check (each bias component alone, same T)

| Component | Bias | Changed labels | Macro-F1 change | Predicted S | S precision | S recall |
|---|---|---|---|---|---|---|
| N | −1.00 | 1,983 | −0.004622 | 2,299 | 0.5098 | 0.6383 |
| S | +1.00 | 780 | +0.009453 | 2,425 | 0.5142 | 0.6792 |
| V | +0.60 | 186 | −0.010648 | 1,599 | 0.5766 | 0.5022 |
| F (control; fixed at 0) | 0.00 | 0 | 0.000000 | 1,645 | 0.5848 | 0.5240 |
| Q | −2.00 | 7 | +0.000007 | 1,645 | 0.5848 | 0.5240 |

The sum of the five single-component macro-F1 changes is −0.005810 against a joint change of −0.025112 (interaction residual −0.019302). Alone, the N and S components add 654 and 780 predicted S beats; together they add 1,609 (more than their sum of 1,434).

### C.3 Reproduction check

The script below reads `v2/results/ds2_results.json` and verifies the mean per-class F1 values for D and the seed-2024 changes divided by five:

```python
import json
import numpy as np

d = json.load(open("v2/results/ds2_results.json", encoding="utf-8"))
seeds = [42, 123, 456, 789, 2024]
run = lambda s, arm: d["per_run"][f"D_ECG_RR_Focal_seed{s}"][arm]

for arm in ["uncalibrated", "calibrated"]:
    F1 = np.array([run(s, arm)["f1_4"] for s in seeds])
    print(f"{arm}: mean F1 (N,S,V,F) =", np.round(F1.mean(0), 4),
          "| macro-F1 mean =", round(float(F1.mean(1).mean()), 4))

dF1 = np.array(run(2024, "calibrated")["f1_4"]) - np.array(run(2024, "uncalibrated")["f1_4"])
print("seed 2024 F1 change (N,S,V,F):", np.round(dF1, 6))
print("seed 2024 F1 change / 5:      ", np.round(dF1 / 5, 6))

rU = np.mean([run(s, "uncalibrated")["recall_4"][1] for s in seeds])
rC = np.mean([run(s, "calibrated")["recall_4"][1] for s in seeds])
print("S recall mean uncal, cal, diff:", round(rU, 4), round(rC, 4), round(rC - rU, 6))
print("seed 2024 S recall change / 5:  ",
      round((run(2024, "calibrated")["recall_4"][1] - run(2024, "uncalibrated")["recall_4"][1]) / 5, 6))
```

Verified output: `uncalibrated` mean F1 `[0.9734, 0.5871, 0.9058, 0.0275]`, macro `0.6234`; `calibrated` mean F1 `[0.9687, 0.5785, 0.9009, 0.0256]`, macro `0.6184`; seed 2024 F1 change / 5 `[-0.004721, -0.008539, -0.004955, -0.001875]`; S recall diff `0.036601` (equal to seed 2024 S recall change / 5).
