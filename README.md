# ECG Arrhythmia Edge AI (AAMI Inter-Patient Protocol)

Reproducible Colab framework for MIT-BIH Arrhythmia classification under the **AAMI Inter-Patient Split** (DS1 for training/validation, DS2 for unseen patient evaluation), built as a verified foundation before heavier multi-modal/teacher experiments.

## Pipeline & Notebooks
- `01_signal_preprocessing.ipynb`: Zero-phase Butterworth bandpass filtering (0.5–40 Hz) and normalization.
- `02_aami_dataset_creation.ipynb`: DS1/DS2 segmentation (256-sample windows) and compressed `.npz` export to Google Drive.
- `03_baseline_1d_cnn.ipynb`: Morphology-only 1D-CNN baseline with clipped class weights.
- `04_dual_branch_resnet_rr.ipynb`: Dual-branch 1D-ResNet + RR-interval rhythm fusion (`Pre-RR`, `Post-RR`, `Local-RR`, `RR-Ratio`) with Focal Loss.
- `05_improved_dual_branch_calibration.ipynb`: Negative/ablation run (SE-ResNet + augmentation + unconstrained calibration) — discarded as primary model due to DS2 regression.
- `06_step4_calibration_and_xai.ipynb`: Frozen Step 4 temperature/bias calibration under recall constraints + 1D Grad-CAM explainability.
- `07_repo_readme_and_audit.ipynb`: Drive artifact verification for `data/`, `models/`, `figures/`, and `results/`.

## Verified Ablation Results (Unseen AAMI DS2)

| Stage / Model | Accuracy | S Recall | S Precision | S F1 | V Recall | V F1 | Macro F1 | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Step 3: Baseline 1D-CNN | 86.38% | 3.97% | 4.45% | 0.0420 | 92.20% | 0.7123 | 0.3367 | Baseline |
| Step 4: Dual-Branch ResNet + RR | 83.48% | 73.82% | 26.43% | 0.3893 | 93.07% | 0.7297 | 0.4070 | Strong Recall |
| Step 5: SE-ResNet + Calibrated | 91.62% | 0.05% | 20.00% | 0.0011 | 41.68% | 0.5742 | 0.3062 | Discarded (Negative) |
| Step 6: Step 4 + Constrained Calib. | 88.50% | 64.56% | 37.47% | 0.4742 | 93.26% | 0.7523 | 0.4354 | Best Balanced |

## Key Takeaways & Current Gap
- Adding RR-interval rhythm features resolved the morphology-only blind spot on `S (SVEB)` beats.
- Over-aggressive augmentation/unconstrained calibration in Step 5 degraded minority-class generalization on unseen patients.
- `F (Fusion)` remains the main open gap (`2.58%` recall in Step 6), motivating future 2D time-frequency/teacher exploration.
