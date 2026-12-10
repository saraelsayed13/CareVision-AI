# CNN Pipeline & Architecture Guide (CareVision AI)

A concise walkthrough of the RSNA Head CT Intracranial Hemorrhage pipeline (`notebooks/rsna_hemorrhage_densenet121.ipynb`).

---

## Pipeline Overview

1. **Setup & Config (`Steps 1-3`):** Fixed random seeds (`42`), centralized `CONFIG`, automatic RSNA CSV and DICOM folder discovery (`752,803` `.dcm` files).
2. **Label Cleaning (`Step 4`):** Drops corrupted slice `ID_6431af929`, removes 24 duplicate rows and conflicting IDs, pivots 6 rows/slice into 1 clean row (`752,802` slices), and verifies `any == max(5 subtypes)`.
3. **EDA (`Step 5`):** Confirms severe class imbalance (`any = 14.34%`, `epidural = 0.42%`) and **`29.7%` multi-label co-occurrence** across hemorrhage subtypes, justifying Sigmoid (`BCEWithLogitsLoss`) over Softmax.
4. **Zero-Leakage Patient Split (`Steps 6-7`):** Parses DICOM headers (`stop_before_pixels=True`, cached to Parquet), groups all slices sharing any `PatientID`, `StudyInstanceUID`, or `SeriesInstanceUID` via **Union-Find**, and stratifies patients `70 / 15 / 15` by rarest subtype with automated zero-overlap assertions.
   - **Train:** Balanced `1:1` (`50%` hard negatives from hemorrhage patients + `50%` clean negatives) with damped positive weights `sqrt(N_neg / N_pos)`.
   - **Val / Test:** Natural hospital prevalence (`~14.3%` positive, `25,647` unseen Test slices).
5. **CT Preprocessing (`Step 8`):** Fixes RSNA 12-bit unsigned wrap-around, converts raw pixels to calibrated **Hounsfield Units (HU)**, corrects `MONOCHROME1` inversion, and stacks three clinical windows into RGB:
   - **R:** Brain (`40 / 80`), **G:** Subdural (`80 / 200`), **B:** Bone (`600 / 2800`), followed by square padding and `cv2.INTER_AREA` resizing.
6. **Augmentations & Loading (`Step 9`):** On-the-fly DICOM decoding with anatomically valid transforms (`RandomResizedCrop`, `RandomHorizontalFlip`, `RandomRotation(15°)`, mild translation). `ColorJitter` and `VerticalFlip` are excluded to preserve HU density and cranial anatomy.
7. **Model & Two-Stage Training (`Steps 10-12`):** `DenseNet121` (`6.96M` params, `Dropout(0.3) -> Linear(1024, 6)`, `inplace=False` ReLU for Grad-CAM) trained with official RSNA weighted BCE loss (`[1, 1, 1, 1, 1, 2]`) + mild label smoothing (`0.01`) + gradient clipping (`1.0`):
   - **Stage 1:** Frozen backbone head warmup.
   - **Stage 2:** Full fine-tuning with differential learning rates, `AdamW`, `CosineAnnealingLR`, and early stopping on `val_mean_auc`.
8. **Threshold Tuning & Test Evaluation (`Steps 13-15`):** Per-class decision thresholds tuned strictly on **Validation** (`optimal_thresholds.json`), then evaluated once on the unseen **Test Set** with **Horizontal Flip TTA** (`95.22%` Binary Acc, `97.10%` Binary ROC-AUC, `96.86%` Mean ROC-AUC).
9. **Pure-PyTorch Grad-CAM (`Step 16`):** Forward/backward hooks on `model.features.norm5` (`7 x 7 x 1024`) highlight discriminative regions over the Brain-window CT slice and export 10 unseen Test `.dcm` slices (`demo_dicoms/`) for live app inference.

## Core Design Decisions

- **Why 3-Channel CT Windowing?** Compressing 4,000 HU into 8-bit grayscale hides acute blood (`40-80 HU`); RGB windowing preserves parenchymal blood, thin subdural/epidural bleeds, and skull fractures simultaneously.
- **Why Union-Find patient splitting?** Prevents adjacent CT slices of the same patient from leaking across Train/Val/Test.
- **Why balanced Train + natural Val/Test?** Balanced training prevents rare-class collapse, while natural Val/Test reflects real clinical prevalence (calibrated via validation-only thresholds).
- **Why DenseNet121?** Dense feature reuse captures thin extra-axial bleeds with only `6.96M` parameters, minimizing overfitting.
