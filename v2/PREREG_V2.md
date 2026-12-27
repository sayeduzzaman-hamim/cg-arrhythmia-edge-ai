# PREREG_V2: Pre-registration for V2 ECG Arrhythmia Experiments

Status: LOCKED upon the Git commit adding this file to `v2/`. The locking commit message records the SHA-256 of `v2/DATA_ENV_LOCK.json`.

## 0. Prior exposure disclosure (read first)

Before this document was written, the `v2_02_isolated_ablation_multiseed.ipynb` notebook (isolated ablation, 5 experiments x 5 seeds) was run and saved. Its outputs include DS2 test metrics for every run and a final 5-seed summary on DS2. Those DS2 metrics were computed with an earlier 4-class formula (`np.mean(f1[:4])` over labels `0-4`), which did not remove true Q beats.

Consequences:
- DS2 is not a blind test for any configuration in this document.
- DS2 results reported under the locked formula in Section 4 are re-evaluations with disclosed prior exposure. They are not confirmatory evidence.
- The DS1 validation split (Section 2) was chosen by searching over label distributions in DS1, not by model performance.
- The model selection margin rule (Section 7.1) was written after the earlier validation summaries were viewed.
- Confirmatory testing will use an independent dataset (INCART or SVDB, as in the Phase 2 plan). That test has not been run.

## 1. Objective and hypotheses

Objective: check whether the V1 findings hold under a strict record-wise AAMI inter-patient protocol, report results across multiple seeds, and measure CPU inference latency in a reproducible way.

- H1 (RR features and S recall): Under identical architecture and loss, adding the four RR features increases S-class recall on DS2. Two paired comparisons are tested: `B vs A` (`gamma = 0`) and `D vs C` (`gamma = 2`). H1 is supported if, for both pairs, the mean paired difference in S recall across the 5 seeds is positive and the difference is positive in at least 4 of 5 seeds.
- H2 (calibration): For the selected configuration (Section 7.1), calibrated predictions (bias tuned on DS1 validation, Section 7.3) give a higher DS2 4-class macro-F1 than uncalibrated predictions (`bias = [0, 0, 0, 0, 0]`). H2 is supported if the mean paired difference across seeds is positive and the difference is positive in at least 4 of 5 seeds.
- Exploratory (reported descriptively, not confirmatory): the effect of the SE block (`E vs D`) on all per-class metrics.

## 2. Data and split

- Source: MIT-BIH Arrhythmia Database with the AAMI inter-patient split (de Chazal et al., 2004). Four paced records (102, 104, 107, 217) are excluded, leaving 44 records: 22 in DS1 and 22 in DS2.
- DS1 is split record-wise into Train (17 records) and Validation (5 records). Validation records: `114, 124, 205, 220, 223`. The split was chosen by an exhaustive search over all 5-record combinations of DS1 (26,334 combinations). The chosen combination has N, S, V and F validation fractions closest to 20% (sum of squared differences).
- DS2 is the AAMI test set (22 records), unchanged.
- Record overlap between Train, Validation and Test: `0, 0, 0` (checked by assertion in code).
- Beat counts after dropping the first and last beat of each record (needed for RR features; 44 beats dropped from DS2):

| Split | N | S | V | F | Q | Total |
|---|---|---|---|---|---|---|
| Train | 35908 | 730 | 3154 | 380 | 8 | 40180 |
| Validation | 9916 | 213 | 634 | 34 | 0 | 10797 |
| Test | 44218 | 1836 | 3219 | 388 | 7 | 49668 |

- Signal processing: Butterworth bandpass, 0.5-40 Hz, order 4, zero-phase (`filtfilt`), sampling rate 360 Hz.
- Windows: 256 samples centred on the R-peak.
- Per-beat normalisation: each 256-sample window is z-scored (mean 0, standard deviation 1).
- RR features (4 values per beat):
  - `pre_rr`: interval from the previous beat to this beat.
  - `post_rr`: interval from this beat to the next beat. This uses one beat of lookahead, so it is not causal.
  - `local_rr`: mean of the last up to 10 RR intervals ending at this beat's `pre_rr`. This is causal.
  - `rr_ratio`: `pre_rr / (local_rr + 1e-6)`.
- The RR features are standardised with a scaler fit on DS1 Train only.
- Dataset file SHA-256: `3D97B3ECD0603DE03E53F78AAC28374E74E0E812663D5BA73B30A3DAAA79457E`.
- V1 differences (legacy, not comparable): V1 used a beat-level stratified validation split, so records overlapped between Train and Validation. V1 DS2 contained 49,691 beats.

## 3. Class mapping

AAMI EC57 grouping, as in `v2/v2_01_dataset_recordwise_split.ipynb`:
- N: `N, L, R, e, j`
- S: `A, a, J, S`
- V: `V, E`
- F: `F`
- Q: `/, f, Q` (paced and unknown beats)

Class indices: `N = 0, S = 1, V = 2, F = 3, Q = 4`. Training uses all 5 classes.

## 4. Primary metric

4-class macro-F1 over `N, S, V, F`, computed as follows:
1. Remove every sample whose true label is `Q` (`y_true != 4`).
2. A prediction of `Q` for a true `N, S, V` or `F` beat counts as a false negative for the true class.
3. Compute per-class F1 with `labels = [0, 1, 2, 3]` and average the four values.

This same definition is used for model selection on DS1 validation (Section 7.1).

Reporting: mean and standard deviation across the 5 seeds, on DS2, with the prior exposure label from Section 0.

## 5. Secondary metrics (reported, never used for decisions)

- 5-class macro-F1 (includes Q; Q has 0 validation beats and 7 test beats, so Q metrics are descriptive only).
- Per-class precision, recall and F1 for N, S, V, F and Q.
- Accuracy.
- Per-class PR-AUC, with chance baselines (class prevalence).
- 5x5 confusion matrix, per seed and aggregated.
- Raw Q beat counts.

## 6. Training protocol

- Architecture: `ControlledECGNet` (verified against `v2_02_isolated_ablation_multiseed.ipynb`):
  - Stem: `Conv1d(1 -> 32, kernel=7, padding=3, bias=False)` + `BatchNorm1d` + `ReLU`.
  - Three `ResBlock1D` stages: `32 -> 32` (kernel 5, stride 2), `32 -> 64` (kernel 5, stride 2), `64 -> 128` (kernel 3, stride 2). When `use_se=True`, an `SEBlock1D` (reduction 8, min width 4) is applied inside each residual block after the second `BatchNorm1d` and before residual addition.
  - Global pooling: `AdaptiveAvgPool1d(1)`.
  - Optional RR branch (`use_rr=True`): `Linear(4 -> 32)` + `BatchNorm1d` + `ReLU` + `Dropout(0.2)` + `Linear(32 -> 32)` + `BatchNorm1d` + `ReLU`, concatenated with ECG features (`128 + 32 = 160`).
  - Classification head: `Dropout(0.3)` + `Linear(feat_dim -> 64)` + `ReLU` + `Dropout(0.2)` + `Linear(64 -> 5)`.
- Configurations:

| Name | use_rr | use_se | gamma |
|---|---|---|---|
| A_ECG_CE | no | no | 0 |
| B_ECG_RR_CE | yes | no | 0 |
| C_ECG_Focal | no | no | 2 |
| D_ECG_RR_Focal | yes | no | 2 |
| E_SE_RR_Focal | yes | yes | 2 |

- Loss: `NormalizedFocalLoss`. Class weights are `clip(N_train / (5 * n_c), 1, 15)`, computed on DS1 Train counts. The weights are approximately `[1.000, 11.008, 2.548, 15.000, 15.000]` for `[N, S, V, F, Q]`. The loss is `sum(alpha_t * (1 - p_t)^gamma * CE) / (sum(alpha_t) + 1e-8)`. The focal factor is applied only when `gamma > 0`.
- Gradient clipping: global norm `1.0`.
- Optimiser: `AdamW`, learning rate `1e-3`, weight decay `1e-4`.
- Scheduler: cosine annealing, `T_max = 30`, `eta_min = 1e-5`.
- Batch size: `256` for training, `512` for validation and test.
- Maximum epochs: `30`. Early stopping with patience `7` on DS1 validation 4-class macro-F1 (Section 4). The best checkpoint is kept.
- Seeds: `[42, 123, 456, 789, 2024]`. Each seed is a full, independent run. The seed is set for Python `random`, NumPy, PyTorch and CUDA, and for the `DataLoader` generator.

## 7. Model selection, temperature and bias

### 7.1 Configuration selection (DS1 validation only)

1. For each configuration A to E, compute the mean over 5 seeds of the DS1 validation 4-class macro-F1 (Section 4), using each seed's best checkpoint.
2. Select the configuration with the highest mean.
3. Margin rule: if the top two means differ by less than `0.01`, select the one with fewer components. Components are RR features, SE block and focal loss (`A = 0, B = 1, C = 1, D = 2, E = 3`). If the two have equal complexity, select the one with the higher mean.

The selected configuration is used for H2 and for the edge benchmark. H1 uses configurations A, B, C, and D (`E vs D` is exploratory).

### 7.2 Temperature

A single temperature `T > 0` is fit per seed by minimising the negative log-likelihood on DS1 validation only.

### 7.3 Bias

- Bias vector: `b = [b_n, b_s, b_v, b_f, b_q]`. `b_f = 0.0` and `b_q = -2.0` are fixed and not tuned.
- Calibrated prediction rule: `y_hat = argmax((logits / T) + b)`, where `T` is the per-seed temperature from Section 7.2. Because `T > 0`, uncalibrated predictions (`b = [0, 0, 0, 0, 0]`) satisfy `argmax(logits / T) = argmax(logits)`.
- Grid: `b_n`, `b_s` and `b_v` each take the values `-1.0, -0.8, ..., +1.0` (11 values each, 1,331 combinations).
- Objective: maximise DS1 validation 4-class macro-F1 (Section 4), subject to the hard constraints:
  - validation S recall >= 0.65
  - validation V recall >= 0.85
- Tie-break: among grid points with equal objective, choose the one with the smallest `|b_n| + |b_s| + |b_v|`. If still tied, choose the first point in grid order.
- If no grid point satisfies the constraints: `b = [0, 0, 0, 0, -2.0]` and the log records `"constraint_not_met": true`.
- The bias search runs separately for each seed.
- DS2 is evaluated once per seed, after the bias is fixed. DS2 is never used to make any choice in this document, although see Section 0 for prior exposure.

## 8. Edge benchmark protocol

- Hardware: AMD Ryzen 5 7535HS (6 cores, 12 threads), Windows 11, CPU only, PyTorch CPU inference.
- This is a CPU proxy. It is not a microcontroller measurement, and no ESP32 or MCU result is claimed.
- Model: FP32 TorchScript export and dynamic INT8 quantised export of the seed-42 checkpoint of the configuration selected in Section 7.1.
- Input: the first 500 beats of DS2 test, in file order. Labels are not used.
- Batch size: `1`. Mode: `eval`, `torch.no_grad()`.
- Threads: primary run with `torch.set_num_threads(1)`. Secondary run with `6` threads.
- Warm-up: `50` calls. Measurement: `500` calls per repeat, `5` repeats.
- Reported: median and standard deviation across repeats, `p95` per beat, parameter count and model file size.
- Scope: the benchmark measures model inference time only. A real device using `post_rr` would also wait for the next beat (one RR interval, typically 600 to 1000 ms) before classifying. That waiting time is not included in the benchmark and must be stated wherever latency is reported.
- V1 benchmark numbers (`1.846 ms` FP32, `2.287 ms` INT8) used random input and an unspecified thread count. They are legacy and not comparable.

## 9. Environment lock

- Dataset generation: Google Colab, notebook `v2/v2_01_dataset_recordwise_split.ipynb`. Exact Colab runtime versions were not logged at generation time. The SHA-256 of the dataset file was verified locally.
- Training and benchmark (local PC): Windows 11 (`Windows-11-10.0.26300-SP0`), Python `3.13.7`, `torch 2.14.1+cu126` (CUDA available), NumPy `2.5.5`, SciPy `1.18.1`, scikit-learn `1.10.0`, GPU NVIDIA GeForce RTX 2050, CPU AMD Ryzen 5 7535HS (6 cores, 12 threads).
- Lock file: `v2/DATA_ENV_LOCK.json` at commit `692995a`. SHA-256 of that file: `C44C96AC316D6BD1BBC12123E33084C26E39952C24CF700036195401B3FE8360`.
- Code: the locked analysis script implementing Sections 4, 6, 7 and 8 will be committed to `v2/` before execution. Its commit hash will be recorded in the run manifest and appended to the CHANGELOG in Section 10.

## 10. Deviations, change log and limitations

- Any change after the lock is recorded in a `CHANGELOG` section, with the date, the reason and the affected section. Original text is never deleted.
- Exploratory analyses are labelled as exploratory and do not change the primary conclusions.
- Negative results are reported in full.
- Known limitations:
  - DS2 prior exposure (Section 0).
  - DS1 validation split chosen by label-distribution search (Section 2).
  - `post_rr` uses one beat of lookahead (Section 2 and Section 8).
  - Q has 8 training beats, 0 validation beats and 7 test beats. Q metrics are descriptive only.
  - Q and F both receive the maximum class weight of 15, and Q has only 8 training beats. The Q weight may cause overfitting.
  - F has 34 validation beats, so F-related choices are not tuned.
  - V1 test S recall was 64.56%, below the 0.65 constraint used on validation. The gap between validation and test should be reported as is.
  - The benchmark is a CPU proxy and excludes the beat-waiting time described in Section 8.
  - Colab runtime versions were not logged.
  - Only one dataset is used for the reported results. Cross-dataset confirmation is pending.

### CHANGELOG

- (None yet — initial lock commit.)
Entries below were added after the lock at commit `141e98e`. They do not alter the locked sections above. Each entry is labelled **Clarification** (the locked text already implies it) or **Specification added** (a detail the locked text left open).

#### 2026-12-27

1. **Clarification, architecture (Section 6).** Stem: `Conv1d(1 -> 32, kernel=7, padding=3, no bias)`, `BatchNorm1d`, `ReLU`. Three `ResBlock1D` stages: `32 -> 32` (kernel 5, stride 2), `32 -> 64` (kernel 5, stride 2), `64 -> 128` (kernel 3, stride 2). Each block is conv, BN, ReLU, conv, BN, then an optional SE block, then the residual addition with ReLU. A `1x1` conv plus BN shortcut is used when the shape changes. Then `AdaptiveAvgPool1d(1)`. If RR is enabled: `Linear(4, 32)`, BN, ReLU, `Dropout(0.2)`, `Linear(32, 32)`, BN, ReLU. Head: `Dropout(0.3)`, `Linear(feat, 64)`, ReLU, `Dropout(0.2)`, `Linear(64, 5)`. SE block: channel mean, `Linear(C, max(C // 8, 4))`, ReLU, `Linear(back to C)`, sigmoid, then channel-wise scaling.
2. **Clarification, RR scaler (Section 2).** The scaler is computed as mean and standard deviation on DS1 Train, with `1e-8` added to the standard deviation. This is not `sklearn`'s `StandardScaler`. The statistics are saved with the run artifacts.
3. **Clarification, calibrated prediction (Section 7.3).** `Label = argmax(logits / T + b)`. The uncalibrated baseline uses `b = [0, 0, 0, 0, 0]`, so its label is `argmax(logits)`.
4. **Clarification, temperature (Section 7.2).** `T` is fit by minimising the unweighted mean cross-entropy on DS1 Validation, with `scipy.optimize.minimize_scalar` (`method='bounded'`, bounds `0.05` to `10.0`). A warning is logged if `T` lands on a bound.
5. **Specification added, calibration constraints (Section 7.3).** The validation S recall and V recall use the same rule as the primary metric (Section 4): samples whose true label is Q are removed, and predicted Q for a true N/S/V/F beat counts as a false negative.
6. **Specification added, bias grid (Section 7.3).** Values are `k * 0.2` for integer `k` from `-5` to `5`. Loop order is `b_n` (outer), `b_s`, `b_v` (inner). The tie-break key is `(objective rounded to 10 decimals, descending)`, then sum of `|b|` ascending, then grid index ascending.
7. **Specification added, secondary metrics (Section 5).** Accuracy is reported twice: 4-class on the Q-removed subset, and 5-class on all samples. PR-AUC uses `softmax(logits / T)` with no bias, on all samples including Q. A class with no positive samples reports `null` rather than `0`.
8. **Clarification, INT8 (Section 8).** "Dynamic INT8" means `torch.ao.quantization.quantize_dynamic` applied to `nn.Linear` layers only, with dtype `torch.qint8`, on the `onednn` quantized engine. Convolution layers stay FP32.
9. **Clarification, determinism (Section 9).** `set_seed` sets `torch.backends.cudnn.deterministic = True` and `torch.backends.cudnn.benchmark = False`.
10. **Clarification, which numbers are official (Sections 0 and 9).** The official V2 results come from the local run (Windows 11, RTX 2050, `torch 2.14.1+cu126`). The `v2_02` Colab numbers are legacy: they used the earlier 4-class formula and may not match the local run bit for bit.
11. **Specification added, standard deviation (Sections 4 and 8).** Every standard deviation in this document, for seeds and for benchmark repeats, is the sample standard deviation (`numpy` `std` with `ddof = 1`). Mean and standard deviation are always reported together, as mean ± std.
12. **Specification added, training loop (Section 6).**
    (a) The best checkpoint is replaced only on strict improvement of DS1 validation 4-class macro-F1. A tie keeps the earlier checkpoint.
    (b) Patience counts consecutive epochs without strict improvement. Training stops when this count reaches 7.
    (c) The learning-rate scheduler steps once per epoch, after the training pass and before validation.
    (d) All later steps use the best checkpoint, reloaded from memory. Its validation score is recomputed and must match the tracked score exactly, otherwise the run fails.
    (e) Training loss is logged per epoch. It does not affect training.
13. **Specification added, run procedure (Section 9).** An official run starts only from a clean tree of tracked files. Each run folder's manifest records the environment, the data SHA-256 and the SHA-256 of the stage-1 code files. A resumed run must use the same code, the same epochs and the same seeds. Stage 1 (`train_ablation.py`) produces no DS2 model outputs; DS2 is first used in `calibrate_and_eval.py` after the configuration and bias are fixed. Smoke runs (2 epochs, seed 42, 3000 DS1 training beats) are pipeline tests only and are excluded from all reported results.
14. **Clarification, implementation (Section 4).** The precision, recall and F1 calls pass `average=None` explicitly. This changes no computed value. It removes dependence on the library's default averaging.
15. **Specification added, selection arithmetic (Section 7.1).** Means are computed from unrounded per-seed values. The top-two gap is compared with `0.01` without rounding.
16. **Specification added, H1 measurement (Section 1).** H1 uses uncalibrated DS2 predictions (`argmax` of the saved logits, with no temperature or bias) for configurations A, B, C and D. S recall is the masked recall of Section 4: true Q samples are removed, and a predicted Q for a true S beat counts as a miss. Differences are matched by seed and taken as (configuration with RR) minus (configuration without RR): B minus A, and D minus C.
17. **Specification added, H2 measurement (Section 1).** H2 compares the 4-class macro-F1 on DS2 of the selected configuration, calibrated (per-seed `T` from Section 7.2 and bias from Section 7.3) against uncalibrated predictions (`argmax`). Differences are matched by seed and taken as calibrated minus uncalibrated.
18. **Specification added, order and freeze (Sections 0 and 7).** The calibration results (`T`, bias, bias-grid files) are written and hashed before any DS2 logit is computed. DS2 outputs are computed from frozen values and are never fed back into any choice. The exploratory comparison E minus D is descriptive only.
19. **Specification added, PR-AUC chance baseline (Section 5).** The chance baseline for each class is its prevalence in DS2, read from the label counts recorded in the stage-1 manifest. It uses no model output.
20. **Clarification, benchmark inputs (Section 8).** The 500 inputs are the first 500 DS2 test beats in file order, with RR features scaled using DS1-Train statistics as in Section 2. The benchmark reads no labels. The inputs are saved and hashed before any timing.
21. **Specification added, measured object (Section 8).** The timed object is the TorchScript module produced by `torch.jit.trace` from the eval-mode model, with the first benchmark beat as the example input. Each timed call is one single-beat forward pass under `torch.no_grad()`, timed with `time.perf_counter_ns()`. Input tensors are created before timing and are excluded from it.
22. **Specification added, call order and repeats (Section 8).** Each repeat times all 500 beats once, in file order. Before the repeats, 50 untimed warm-up calls are made on beats 0 to 49. Repeats run back to back. Configurations run in the fixed order FP32 at 1 thread, FP32 at 6 threads, INT8 at 1 thread, INT8 at 6 threads. Each configuration runs in a fresh Python process.
23. **Specification added, statistics (Section 8).** For each repeat, the median and the 95th percentile of its 500 call times are computed. The reported "median ± std" uses the median of the five per-repeat medians as the centre, and the sample standard deviation (ddof = 1) of those five values as the spread. The reported p95 is pooled over all 2,500 timed calls, using NumPy's default linear interpolation. Per-repeat p95 values are also reported.
24. **Clarification, INT8 engine (see item 8).** The INT8 worker sets `torch.backends.quantized.engine` to `onednn` explicitly before loading the artifact. The benchmark stops if `onednn` is not available.
25. **Specification added, parameter and quantization accounting (Section 8).** Reported are the total parameter count of the FP32 model, the number of weights and biases in `nn.Linear` layers (the layers quantized to INT8), their share of the total, and the number of modules converted to dynamic INT8 Linear.
26. **Specification added, sanity checks (Section 8).** Before timing, the benchmark records: the maximum absolute logit difference between eager and TorchScript FP32; the same for INT8; the top-1 agreement between INT8 and FP32 on the 500 benchmark inputs; and the predicted class counts on those inputs. These checks use no labels. They confirm that the benchmark measures the intended models. They are not performance claims. INT8 accuracy on DS2 is not evaluated under this PREREG.
27. **Specification added, run conditions (Section 8).** An official run requires a clean tree of tracked files and a written note of power and background conditions (passed with `--notes`), which is recorded in the summary. The summary also records the CPU name, the logical core count, the artifact hashes and the code fingerprint. Smoke runs are pipeline tests only and are excluded from all reported results.
28. **Clarification, PR-AUC temperature (Section 5; extends item 7).** Uncalibrated PR-AUC values use T = 1. Calibrated PR-AUC values use the temperature fitted for that seed (Section 7.2). Calibrated and uncalibrated PR-AUC are therefore not directly comparable. This entry was written after DS2 results were viewed. It changes no hypothesis result, because PR-AUC is a secondary metric.
29. **Post-hoc observation, not applied (Section 7.1).** The margin rule compares the top two configurations only. The applied result is D_ECG_RR_Focal, chosen over E_SE_RR_Focal. Configuration B_ECG_RR_CE (one component) lies 0.00765 below E, and so within 0.01 of the top. Under an alternative reading that considers every configuration within 0.01 of the top and prefers fewer components, B would have been chosen. The locked rule was applied. The alternative is recorded for transparency only. This entry was written after the selection was made and after DS2 results were viewed.
30. **Post-freeze read-only diagnostic (Sections 0 and 7.3).** After DS2 results were viewed, a read-only diagnostic was run. It reported, for each seed: the number of DS2 labels changed by calibration; the best value of each DS1-validation constraint metric among grid points that satisfy the other constraint; and the bias values at which those values occur. No frozen value (configuration, temperature, bias, grid, constraints, fallback) was changed. The diagnostic is reproduced verbatim in Appendix A of the report. Its results are descriptive only.
31. **Timing disclosure.** Entries 15–19 were written after the DS1 validation summary of stage 1 was viewed and before the calibration run. Entries 20–27 were written after DS2 results of calibrate_and_eval.py were viewed. Entries 20–27 specify the benchmark procedure only. They reference no DS2 accuracy or hypothesis result.
32. **Disclosure, descriptive comparison with the margin alternative (Section 7.1; extends item 29).** After DS2 results were viewed, the DS2 values of B_ECG_RR_CE were compared with those of the selected D_ECG_RR_Focal. Mean 4-class macro-F1: B 0.6341 ± 0.0437, D 0.6234 ± 0.0228. Mean DS2 S recall: B 0.6316, D 0.5527. This comparison is descriptive. It does not change the selection, which was fixed under the margin rule using DS1 validation only. B's DS2 values are used only in H1 (B minus A), as specified.
33. **Clarification, effective bias on raw logits (Section 7.3).** The calibrated prediction argmax(logits / T + b) equals argmax(logits + T·b). The effective offset on raw logits is therefore T times the bias. The per-seed effective offsets are reported in Appendix B of REPORT_V2.md. The locked formula is unchanged.
34. **Post-freeze read-only check (Sections 0 and 7.3).** After DS2 results were viewed, a second read-only check was run on the seed-42 calibrated predictions. It compared the uncalibrated and calibrated predicted classes for each DS2 beat whose label changed (n = 32). All 32 changed beats had uncalibrated predicted class Q (class 4) and true class N (class 0); after calibration, their predicted classes were N (30), V (1), and F (1). No frozen value was changed. The check is reproduced in Appendix A of the report. Its results are descriptive only.
35. **Post-freeze, read-only, descriptive breakdown of the seed-2024 calibration (extends items 30, 33 and 34; Sections 1, 5, 6 and 7.3).** After DS2 results were viewed, `v2/breakdown_seed2024.py` (commit `8d88033`) was run twice on the frozen seed-2024 calibration of D_ECG_RR_Focal and its saved DS2 logits. Both runs produced the same output file, with SHA-256 `4F3E4C3A03A5230822A98DCED106DD408DCFDD72CAA94510A42CE748A445DFA3`. Seed 2024 was chosen because it is the only seed whose frozen calibration contains a tuned bias. Before analysis, the script checked the calibration hash and the logits hash, and checked that its recomputation reproduces the stored DS2 values for that seed (reconciliation passed). No frozen value was changed. No hypothesis was re-tested, and nothing was selected or refitted.

    (a) Changed labels: 3,011, of which 2 have true label Q. Transitions from uncalibrated to calibrated predicted class: N→S 1,560; N→V 280; N→F 1,089; V→S 31; F→S 18; F→V 26; Q→N 1; Q→V 3; Q→F 3. No uncalibrated S prediction changed, and no beat was moved to Q. True classes of the changed beats: N 2,451; S 415; V 87; F 56; Q 2.

    (b) Correctness of changed beats, 5-class, over all 49,668 DS2 beats: wrong→right 403; right→wrong 2,445; wrong→wrong 163. The right→right count is zero by construction, because a changed beat cannot be correct under both predictions. The net change in correct predictions is 403 − 2,445 = −2,042, which is −4.11 percentage points of 5-class accuracy.

    (c) S class, Q removed (Section 4):

    | Arm | Predicted S | TP | FP | FN | Precision | Recall | F1 |
    |---|---|---|---|---|---|---|---|
    | Uncalibrated | 1,645 | 962 | 683 | 874 | 0.5848 | 0.5240 | 0.5527 |
    | Calibrated | 3,254 | 1,298 | 1,956 | 538 | 0.3989 | 0.7070 | 0.5100 |

    S predictions gained: 1,609 (true N 1,235; true S 336; true V 35; true F 3; true Q 0). S predictions lost: 0. The 1,609 new S predictions are correct in 336 cases (precision 0.209).

    (d) Per-class F1 change, calibrated minus uncalibrated: N −0.0236; S −0.0427; V −0.0248; F −0.0094. Their mean, −0.0251, equals the seed-2024 H2 difference.

    (e) One-at-a-time check. Each bias component is applied alone with the same T, and the other components are zero.

    | Component | Bias | Changed labels | Macro-F1 change | Predicted S | S precision | S recall |
    |---|---|---|---|---|---|---|
    | N | −1.00 | 1,983 | −0.004622 | 2,299 | 0.5098 | 0.6383 |
    | S | +1.00 | 780 | +0.009453 | 2,425 | 0.5142 | 0.6792 |
    | V | +0.60 | 186 | −0.010648 | 1,599 | 0.5766 | 0.5022 |
    | F | 0.00 | 0 | 0.000000 | 1,645 | 0.5848 | 0.5240 |
    | Q | −2.00 | 7 | +0.000007 | 1,645 | 0.5848 | 0.5240 |

    The sum of the five single-component macro-F1 changes is −0.005810. The joint change is −0.025112. The residual, −0.019302, is an interaction effect, which this check does not decompose. Alone, the N and S components add 654 and 780 predicted S beats. Together they add 1,609, which is more than their sum (1,434).

    (f) Limits. The analysis is descriptive and post hoc. It covers one seed. It does not test calibration as a method.