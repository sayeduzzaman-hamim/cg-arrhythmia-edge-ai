# V2 report tables (generated, read-only)

## 1. Stage 1 training run

| Item | Value |
|---|---|
| Status / mode | complete / official |
| Started (UTC) | 2026-12-27T05:38:29+00:00 |
| Finished (UTC) | 2026-12-27T05:59:46+00:00 |
| Python / torch | 3.13.7 / 2.14.1+cu126 |
| CUDA / GPU | True / NVIDIA GeForce RTX 2050 |
| NumPy / SciPy / sklearn | 2.5.5 / 1.18.1 / 1.10.0 |
| Git commit at start | 98cd7ea518ab7f8d1102a8ce323fda9fe0c0cd43 |
| Dataset SHA-256 | 3D97B3ECD0603DE03E53F78AAC28374E74E0E812663D5BA73B30A3DAAA79457E |
| Max epochs / patience | 30 / 7 |

## 2. Selection (PREREG 7.1, DS1 validation only)

| Rank | Configuration | Mean DS1 val 4F1 | Components |  |
|---|---|---|---|---|
| 1 | E_SE_RR_Focal | 0.63370 | 3 |  |
| 2 | D_ECG_RR_Focal | 0.62873 | 2 | selected |
| 3 | B_ECG_RR_CE | 0.62605 | 1 |  |
| 4 | C_ECG_Focal | 0.59299 | 1 |  |
| 5 | A_ECG_CE | 0.56166 | 0 |  |

Top-two gap: 0.00497. Rule applied: margin rule: top two within 0.01; fewer components preferred; tie -> higher mean.

## 3. Calibration per seed (PREREG 7.2-7.3, DS1 validation only)

| Seed | T | T at bound | Bias [N,S,V,F,Q] | Feasible | Fallback used | Val S recall (uncal -> cal) | Val V recall (uncal -> cal) | Val 4F1 (uncal -> cal) |
|---|---|---|---|---|---|---|---|---|
| 42 | 0.9151 | False | [0.0, 0.0, 0.0, 0.0, -2.0] | 0 / 1331 | True | 0.441 -> 0.441 | 0.856 -> 0.856 | 0.6261 -> 0.6261 |
| 123 | 0.6319 | False | [0.0, 0.0, 0.0, 0.0, -2.0] | 0 / 1331 | True | 0.460 -> 0.460 | 0.888 -> 0.888 | 0.6296 -> 0.6296 |
| 456 | 0.7601 | False | [0.0, 0.0, 0.0, 0.0, -2.0] | 0 / 1331 | True | 0.498 -> 0.498 | 0.792 -> 0.792 | 0.6296 -> 0.6296 |
| 789 | 0.6029 | False | [0.0, 0.0, 0.0, 0.0, -2.0] | 0 / 1331 | True | 0.563 -> 0.563 | 0.680 -> 0.680 | 0.6166 -> 0.6166 |
| 2024 | 0.7410 | False | [-1.0, 1.0, 0.6, 0.0, -2.0] | 3 / 1331 | False | 0.568 -> 0.653 | 0.778 -> 0.897 | 0.6417 -> 0.6444 |

## 4. DS2 summary (re-evaluation, PREREG Section 0)

| Configuration | 4-class macro-F1 | S recall | V recall | Acc (4-class, Q removed) | 5-class macro-F1 | Acc (5-class) | Q predicted for non-Q |
|---|---|---|---|---|---|---|---|
| A_ECG_CE | 0.4501 ± 0.0169 | 0.0486 ± 0.0126 | 0.8485 ± 0.0397 | 0.9050 ± 0.0154 | 0.3599 ± 0.0135 | 0.9049 ± 0.0154 | 2.4 ± 3.9 |
| B_ECG_RR_CE | 0.6341 ± 0.0437 | 0.6316 ± 0.2097 | 0.9213 ± 0.0508 | 0.9530 ± 0.0103 | 0.5088 ± 0.0316 | 0.9528 ± 0.0103 | 8.8 ± 19.1 |
| C_ECG_Focal | 0.4437 ± 0.0324 | 0.1060 ± 0.0360 | 0.8554 ± 0.0214 | 0.8713 ± 0.0188 | 0.3548 ± 0.0259 | 0.8712 ± 0.0188 | 4.6 ± 10.3 |
| D_ECG_RR_Focal (selected) | 0.6234 ± 0.0228 | 0.5527 ± 0.1434 | 0.9304 ± 0.0478 | 0.9455 ± 0.0131 | 0.4986 ± 0.0183 | 0.9454 ± 0.0131 | 7.8 ± 13.9 |
| E_SE_RR_Focal | 0.5905 ± 0.0613 | 0.4031 ± 0.2167 | 0.9336 ± 0.0096 | 0.9458 ± 0.0158 | 0.4723 ± 0.0490 | 0.9457 ± 0.0158 | 4.4 ± 6.3 |
| D_ECG_RR_Focal (calibrated) | 0.6184 ± 0.0254 | 0.5893 ± 0.1569 | 0.9331 ± 0.0493 | 0.9374 ± 0.0218 | 0.4946 ± 0.0203 | 0.9373 ± 0.0218 | 0.0 ± 0.0 |

## 5. Hypotheses (paired by seed)

| Seed | H1: S recall, B - A | H1: S recall, D - C | H2: 4F1, calibrated - uncalibrated (D) |
|---|---|---|---|
| 42 | +0.2070 | +0.3709 | +0.0000 |
| 123 | +0.6531 | +0.3115 | +0.0000 |
| 456 | +0.7086 | +0.5185 | +0.0000 |
| 789 | +0.5888 | +0.6471 | +0.0000 |
| 2024 | +0.7576 | +0.3856 | -0.0251 |
| Mean | +0.5830 | +0.4467 | -0.0050 |
| Positive seeds | 5/5 | 5/5 | 1/5 |
| Supported | True | True | False |

## 6. Per-class results for the selected configuration (Q removed, DS2)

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

## 7. Confusion matrices for the selected configuration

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

## 8. PR-AUC against chance (secondary, PREREG Section 5)

| Class | Chance PR-AUC (DS2 prevalence) | PR-AUC (uncalibrated, T = 1) |
|---|---|---|
| N | 0.89027 | 0.9923 ± 0.0021 |
| S | 0.03697 | 0.5571 ± 0.1084 |
| V | 0.06481 | 0.9713 ± 0.0074 |
| F | 0.00781 | 0.0195 ± 0.0066 |
| Q | 0.00014 | 0.0108 ± 0.0117 |

The calibrated row is not shown here. Its PR-AUC depends on the fitted temperature, so it is not directly comparable with the T = 1 values.

## 9. CPU proxy benchmark (PREREG Section 8)

### Setup

| Item | Value |
|---|---|
| CPU | AMD Ryzen 5 7535HS with Radeon Graphics |
| Logical cores | 12 |
| Platform | Windows-11-10.0.26300-SP0 |
| Torch / quantized engine | 2.14.1+cu126 / onednn |
| Run notes | plugged in; high-performance plan; browser and background apps closed |
| Input file SHA-256 | BBFE9F33EF506CA850C1BA2AA67492025E2BA069A896912FE8D18A3A3B192964 |
| Scope | CPU proxy. Model forward time per beat. Excludes the wait for the next beat required by post_rr, and any device I/O. Not a microcontroller measurement. |

### Latency (model forward per beat)

| Precision | Threads (intra-op) | Median ms | Std ms (ddof=1) | p95 ms (pooled) | Calls |
|---|---|---|---|---|---|
| FP32 | 1 | 0.5521 | 0.0593 | 0.8786 | 2500 |
| FP32 | 6 | 0.4679 | 0.0229 | 0.6283 | 2500 |
| INT8 | 1 | 0.6282 | 0.0121 | 0.7256 | 2500 |
| INT8 | 6 | 0.6341 | 0.0584 | 0.8547 | 2500 |

### INT8 / FP32 ratio

| Threads | INT8 / FP32 median |
|---|---|
| 1 | 1.138 |
| 6 | 1.355 |

### Repeat medians

| Precision | Threads | Repeat medians (ms) |
|---|---|---|
| FP32 | 1 | 0.5400, 0.5398, 0.6802, 0.5701, 0.5521 |
| FP32 | 6 | 0.5105, 0.4691, 0.4679, 0.4495, 0.4628 |
| INT8 | 1 | 0.6551, 0.6271, 0.6282, 0.6276, 0.6292 |
| INT8 | 6 | 0.7317, 0.6341, 0.6980, 0.6288, 0.5857 |

### Parameters and artifacts

| Item | Value |
|---|---|
| Total parameters (FP32 model) | 139,557 |
| Parameters in nn.Linear (quantized) | 11,845 (8.49%) |
| Other parameters (stay FP32) | 127,712 |
| INT8 Linear modules | 4 |
| FP32 TorchScript size (bytes) | 646,296 |
| INT8 TorchScript size (bytes) | 624,092 |
| INT8 size change | -3.44% |

### Parity checks (no labels used)

| Check | Value |
|---|---|
| Inputs (n) | 500 |
| FP32 eager vs TorchScript, max |logit diff| | 0.0 |
| INT8 eager vs TorchScript, max |logit diff| | 0.0 |
| INT8 vs FP32 top-1 agreement | 1.0 |
| Predicted class counts (FP32) | [495, 5, 0, 0, 0] |
| Predicted class counts (INT8) | [495, 5, 0, 0, 0] |
