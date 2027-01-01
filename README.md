# ECG Arrhythmia Classification Research (MIT-BIH and INCART)

This repository holds three generations of work. Their numbers are not comparable, and only V2 and V3 follow a written protocol.

| Generation | Status | Where |
|---|---|---|
| V1 | Legacy exploratory notebooks. Not valid as headline results. | `01` to `09` notebooks |
| V2 | Completed MIT-BIH study with a locked plan. DS2 had been viewed before the lock. | `v2/` |
| V3 | External evaluation on INCART, in preparation. Registered at https://osf.io/efmt3/ and run once on INCART. Results: `v3/results/incart_results.json`. | `v3/` |

## V2 summary (see `v2/REPORT_V2.md`)

- Splits are record-wise disjoint. They are not fully patient-wise: records 201 (training) and 202 (DS2 test) come from the same subject. The effect on results has not been measured.
- DS2 is a re-evaluation on previously viewed data, not a blind test.
- Selected model D, uncalibrated, 5 seeds: DS2 4-class macro-F1 0.6234 +/- 0.0228. Per-class F1: N 0.9734, S 0.5871, V 0.9058, F 0.0275.
- H1 was supported under a sign-consistency rule, which is not a significance test. H2 was not supported.
- The calibrated arm was infeasible for 4 of 5 seeds, so calibration was not fairly tested.
- CPU benchmark is a laptop proxy, forward pass only (FP32 median 0.552 ms; dynamic INT8 was slower). It is not a microcontroller or end-to-end latency figure.
- The RR feature `post_rr` needs the next beat.

## V1 legacy results (do not cite)

Known problems:

- Training and validation were split by beat, so the same records appear on both sides.
- DS2 results influenced model selection, so DS2 was not unseen.
- `local_rr` (and therefore `rr_ratio`) averages a window that includes up to five future RR intervals, and `post_rr` uses the next beat. These results are not real-time and not next-beat-only.
- The 0.4354 macro-F1 is a 5-class average that includes Q with F1 = 0. The other macro-F1 values were not re-checked.
- The fitted temperature was 1.0000, so temperature scaling changed nothing. The calibration effect came from class biases.
- Latency was measured on random input, forward pass only. No real-time claim is supported.

| Stage / Model | Accuracy | S Recall | S F1 | V Recall | V F1 | F Recall | Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Step 3: 1D-CNN, morphology only | 86.38% | 3.97% | 0.0420 | 92.20% | 0.7123 | - | 0.3367 |
| Step 4: ResNet + RR + focal | 83.48% | 73.82% | 0.3893 | 93.07% | 0.7297 | 3.09% | 0.4070 |
| Step 5: SE-ResNet + augmentation (discarded) | 91.62% | 0.05% | 0.0011 | 41.68% | 0.5742 | 0.00% | 0.3062 |
| Step 6: Step 4 + constrained bias | 88.50% | 64.56% | 0.4742 | 93.26% | 0.7523 | 2.58% | 0.4354 |
| Step 8: 1D + 2D STFT + RR | 84.31% | 37.45% | 0.3411 | 96.49% | 0.7291 | 13.92% | 0.4030 |

Step 6 export (139,493 parameters): FP32 0.556 MB, 1.846 ms; dynamic INT8 0.525 MB, 2.287 ms.
