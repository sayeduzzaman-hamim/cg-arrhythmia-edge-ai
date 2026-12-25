# ECG Arrhythmia Edge AI (AAMI Inter-Patient Protocol)

Reproducible end-to-end deep learning framework for MIT-BIH Arrhythmia classification under the strict **AAMI Inter-Patient Split** (DS1 for training/validation, DS2 for unseen patient evaluation), combining rhythm-aware modeling, explainability (Grad-CAM), spectral ablation, and CPU edge-deployment benchmarking.

## Pipeline & Notebooks
- `01_signal_preprocessing.ipynb`: Zero-phase Butterworth bandpass filtering (0.5–40 Hz) and normalization.
- `02_aami_dataset_creation.ipynb`: DS1/DS2 segmentation (256-sample windows) and compressed `.npz` export to Google Drive.
- `03_baseline_1d_cnn.ipynb`: Morphology-only 1D-CNN baseline with clipped class weights.
- `04_dual_branch_resnet_rr.ipynb`: Dual-branch 1D-ResNet + RR-interval rhythm fusion (`Pre-RR`, `Post-RR`, `Local-RR`, `RR-Ratio`) with Focal Loss.
- `05_improved_dual_branch_calibration.ipynb`: Negative ablation run (SE-ResNet + augmentation + unconstrained calibration) — discarded due to DS2 minority-class regression.
- `06_step4_calibration_and_xai.ipynb`: Frozen Step 4 temperature/bias calibration under recall constraints + 1D Grad-CAM explainability.
- `07_repo_readme_and_audit.ipynb`: Google Drive artifact audit for `data/`, `models/`, `figures/`, and `results/`.
- `08_hybrid_1d_2d_stft_rr_teacher.ipynb`: Tri-Branch ablation adding on-the-fly 2D STFT Spectrogram CNN (`174.5K` params) to test spectral impact on `V` and `F` beats.
- `09_edge_ai_benchmark_and_quantization.ipynb`: Single-beat CPU latency benchmark, Dynamic INT8 quantization, and TorchScript (`.pt`) export of the best balanced model (Step 6).

## Verified Ablation Results (Unseen AAMI DS2)

| Stage / Model | Accuracy | S Recall | S F1 | V Recall | V F1 | F Recall | Macro F1 | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Step 3: Baseline 1D-CNN (Morphology Only) | 86.38% | 3.97% | 0.0420 | 92.20% | 0.7123 | — | 0.3367 | Baseline |
| Step 4: Dual-Branch ResNet + RR + Focal | 83.48% | **73.82%** | 0.3893 | 93.07% | 0.7297 | 3.09% | 0.4070 | Strong Recall |
| Step 5: SE-ResNet + Aug + Unconstrained Calib. | 91.62% | 0.05% | 0.0011 | 41.68% | 0.5742 | 0.00% | 0.3062 | Discarded (Negative) |
| **Step 6: Step 4 + Constrained Calibration** | **88.50%** | 64.56% | **0.4742** | 93.26% | **0.7523** | 2.58% | **0.4354** | **Best Balanced (Primary)** |
| Step 8: Tri-Branch (1D + 2D STFT + RR) | 84.31% | 37.45% | 0.3411 | **96.49%** | 0.7291 | **13.92%** | 0.4030 | Spectral Ablation (`V`/`F` gain) |

## Edge AI Deployment Benchmark (Step 6 Primary Model — CPU Single-Beat)

| Variant | Parameters | Model Size | CPU Latency / Beat | DS2 Accuracy | DS2 Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **FP32 (TorchScript Export)** | **139,493 (~0.14M)** | **0.556 MB** | **1.846 ms** | 88.50% | 0.4354 |
| INT8 (Dynamic Linear Quant.) | 139,493 (~0.14M) | 0.525 MB | 2.287 ms | **88.54%** | **0.4356** |

## Key Research Takeaways
- **Rhythm Fusion Breakthrough:** Adding 4 RR-interval features resolved the morphology-only blind spot on `S (SVEB)` beats (recall jumped from `3.97%` to `73.82%`).
- **Constrained Calibration & XAI:** Freezing Step 4 and applying recall-constrained bias tuning achieved the best overall balance (`Macro F1: 0.4354`), while 1D Grad-CAM verified physiological focus on QRS and T-wave regions.
- **Time-Frequency Trade-off:** On-the-fly 2D STFT features boosted `V` recall to `96.49%` and increased `F (Fusion)` recall by >5× (`2.58%` → `13.92%`), though at the cost of `S` recall.
- **Real-Time Edge Readiness:** At **0.56 MB** and **1.85 ms/beat** on standard CPU, the primary model runs >300× faster than real-time cardiac intervals (600–1000 ms/beat).
