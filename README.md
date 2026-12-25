<div align="center">

# CareVision AI

**Where Medical Vision Meets Clear Care**

Explainable brain CT/MRI screening paired with a bilingual Arabic/English medical RAG assistant grounded in WHO, NHS, NIH, and RSNA.

[![Live Demo](https://img.shields.io/badge/Live%20Demo-CareVision%20AI-1E6F68?style=for-the-badge)](https://carevision-ai-efc94.containers.snapdeploy.app)

**Live Demo:** https://carevision-ai-efc94.containers.snapdeploy.app

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/Vision-PyTorch%20%26%20ONNX-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Frontend](https://img.shields.io/badge/Frontend-HTML%20%2F%20CSS%20%2F%20JS-0F766E?style=flat-square)
![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
![Qdrant](https://img.shields.io/badge/RAG-Qdrant%20%2B%20BM25%20RRF-DC244C?style=flat-square)
![Explainability](https://img.shields.io/badge/XAI-Grad--CAM-1E6F68?style=flat-square)
![Docker](https://img.shields.io/badge/Deploy-Docker-2496ED?style=flat-square&logo=docker&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

<br/>
<img width="90%" alt="CareVision AI Web Interface" src="https://github.com/user-attachments/assets/cd884697-5ef1-47bd-a3f4-e54e08c2eaad" />

</div>

## System Architecture

```mermaid
flowchart LR
    U[User: Brain Scan / Text / Voice] --> UI[Web Frontend & FastAPI]
    UI -->|Medical Consultation| G[General Hybrid RAG<br/>Qdrant + BM25 RRF]
    UI -->|Brain Scan Studio| R[CT vs MRI Modality Router<br/>DenseNet121 + Flip TTA]
    R -->|Head CT| CT[Hemorrhage Screening CNN<br/>3-Window HU + Grad-CAM]
    R -->|Brain MRI| MRI[Brain Tumor CNN<br/>ROI Norm + Grad-CAM]
    CT -->|Read-Only JSON| N[Neurology Hybrid RAG<br/>Scan-Aware Explanation]
    MRI -->|Read-Only JSON| N
    G --> C[Grounded Bilingual Answer + Official Citations]
    N --> C
```

## Core Technical Modules

### 1. Computer Vision & Explainability (`neurovision_ai/vision/`)

- **CT vs. MRI Modality Router (`router_ct_mri`):** Unified anti-shortcut Brain ROI preprocessing (`brain_roi_p1_p99`) applied identically to CT Brain Window grayscale and Brain MRI scans, trained with DenseNet121 + horizontal Flip TTA on patient-level and perceptual dHash leak-free splits for automatic `.dcm`, `.png`, and `.jpg` routing.
- **Head CT Intracranial Hemorrhage Screening (`rsna_hemorrhage_densenet121`):** Raw DICOM Hounsfield Unit (HU) calibration with RSNA 12-bit encoding fix, 3-channel neuroradiology windowing (`Brain: 40/80`, `Subdural: 80/200`, `Bone: 600/2800`), patient-level zero-leakage splits, multi-label DenseNet121 (`any` + 5 subtypes: Epidural, Intraparenchymal, Intraventricular, Subarachnoid, Subdural), validation-tuned per-class thresholds, Flip TTA, and exact Grad-CAM.
- **Brain MRI Tumor Classification (`mri_brain_tumor_densenet121`):** SHA-256 + perceptual dHash deduplicated leak-free splits, automatic Brain ROI contour cropping, 1st-99th percentile intensity standardization, domain-generalization augmentations, 4-class DenseNet121 (`Glioma`, `Meningioma`, `Pituitary`, `No Tumor`) with Flip TTA and exact Grad-CAM.
- **Low-Memory ONNX Runtime Engine (`export_onnx.py`, `inference.py`):** Exports all three DenseNet121 models to ONNX with algebraically exact Grad-CAM embedded in a single forward pass (`<= 1.85e-6` parity with PyTorch), cutting production RAM from `~1.15 GB` to `~280 MB` without sacrificing accuracy.

### 2. Bilingual Hybrid Medical RAG & Voice (`neurovision_ai/rag/`)

- **Dual Verified Knowledge Bases:** Curated from official WHO, NHS, NIH MedlinePlus, NIH NINDS/NCI, RSNA, and MedQuAD sources (`21,825` child chunks indexed with parent-section expansion).
- **Hybrid Retrieval Pipeline:** Combines Qdrant dense semantic search and memory-compact BM25Okapi keyword search via Reciprocal Rank Fusion (RRF), with optional multilingual cross-encoder reranking (`hybrid_rerank`) and a zero-vector lite mode (`BM25` only) for constrained cloud containers.
- **Clinical Safety & Guardrails:** Strict separation of roles (only the CNN analyzes images; the Neurology Assistant treats screening JSON as read-only context), automatic out-of-domain filtering, emergency red-flag detection, strict language matching (English / Arabic), and automatic Gemini-to-Groq-to-Extractive LLM failover.
- **Bilingual Voice Input:** Browser audio recording transcribed via Groq Whisper Large-v3-Turbo with Gemini Audio fallback.
- **Task-Based Multi-Frame Dialogue Agent (`dialogue_manager.py`):** Classic GUS frame-based slot-filling agent supporting Doctor Appointment Booking (with `after`/`before`/`at` time operators and clinic schedule querying) and Clinical Symptom Triage with persistent multi-frame state switching in English and Arabic.

### 3. Web Interface & FastAPI Backend (`frontend/`, `neurovision_ai/backend/`)

- **Brain Scan Studio (`frontend/`):** Drag-and-drop scan upload (`.dcm`, `.png`, `.jpg`), curated unseen CT/MRI sample picker, automatic modality detection, interactive before/after split wipe curtain, live attention-map opacity slider, side-by-side comparison, zoom controls, radial confidence gauge, and one-click **Clinical PDF Report** export.
- **Medical Consultation & Adaptive UX:** Dedicated General Medical Consultation workspace and scan-linked Neurology Assistant with voice input, clickable verified citations, private per-browser history (`localStorage`), one-click **Light / Dark mode**, and full **English (LTR) / Arabic (RTL)** support with zero frontend build dependencies.
- **Decoupled FastAPI REST API (`backend/api.py`):** Serves `/health`, `/api/v1/samples`, `/api/v1/samples/{id}/analyze`, `/api/v1/scan/analyze`, `/api/v1/chat`, `/api/v1/dialogue/step`, `/api/v1/voice/transcribe`, and interactive Swagger documentation at `/docs`.

## Evaluation Results

| Module | Unseen Leak-Free Test Set | Key Metrics |
| :--- | :--- | :--- |
| **CT vs. MRI Modality Router** | 898 scans (patient + dHash split) | `99.44%` Accuracy, `99.98%` ROC-AUC, `100%` CT Recall |
| **Head CT Hemorrhage CNN** | 25,647 slices (zero patient leakage) | `95.22%` Binary Acc, `97.10%` Binary AUC, `96.86%` Mean AUC |
| **Brain MRI Tumor CNN** | 1,445 scans (SHA-256 + dHash split) | `94.95%` Accuracy, `98.95%` Macro ROC-AUC, `94.81%` Macro-F1 |
| **Bilingual Hybrid Medical RAG** | English & Arabic evaluation suite | `1.000` Recall@5, `1.000` MRR, `100%` OOD Rejection |

### CT vs. MRI Modality Router

<p align="center">
  <img src="neurovision_ai/evaluation/ct_mri_router/02_router_test_confusion_and_roc.png" width="88%" alt="CT vs MRI Router Confusion Matrix and ROC Curve" />
</p>

### Head CT Hemorrhage & Grad-CAM

<p align="center">
  <img src="neurovision_ai/evaluation/ct_hemorrhage/04_test_confusion_and_roc.png" width="88%" alt="Head CT Hemorrhage Confusion Matrix and ROC Curves" />
</p>

<p align="center">
  <img src="neurovision_ai/evaluation/ct_hemorrhage/05_gradcam_explanations.png" width="88%" alt="Head CT Grad-CAM Visual Explanations" />
</p>

### Brain MRI Tumor & Grad-CAM

<p align="center">
  <img src="neurovision_ai/evaluation/mri_tumor/04_test_confusion_and_roc.png" width="88%" alt="Brain MRI Tumor Confusion Matrix and ROC Curves" />
</p>

<p align="center">
  <img src="neurovision_ai/evaluation/mri_tumor/05_gradcam_explanations.png" width="88%" alt="Brain MRI Grad-CAM Visual Explanations" />
</p>

## Repository Structure

```text
CareVision-AI/
├── Dockerfile                                 # Lightweight ONNX FastAPI + Web UI container
├── frontend/                                  # Custom bilingual Light/Dark clinical web UI
│   ├── index.html
│   ├── styles.css
│   ├── app.js
│   └── config.js
├── notebooks/
│   ├── ct_mri_router_densenet121.ipynb        # CT vs. MRI Modality Router training & eval
│   ├── rsna_hemorrhage_densenet121.ipynb      # Head CT Hemorrhage training & eval
│   └── mri_brain_tumor_densenet121.ipynb      # Brain MRI Tumor training & eval
└── neurovision_ai/
    ├── backend/                               # FastAPI REST API (api.py, Swagger /docs)
    ├── vision/                                # PyTorch & ONNX inference, Grad-CAM, ONNX export
    ├── rag/                                   # Hybrid RAG retriever, guardrails, voice, failover
    ├── knowledge_base/                        # Verified medical KB builder & provenance manifest
    ├── sample_scans/                          # Unseen Head CT DICOMs & Brain MRI scans
    ├── evaluation/                            # Saved curves, confusion matrices & Grad-CAM plots
    ├── build_rag_index.py                     # Qdrant + BM25 Parent-Child index builder
    ├── eval_rag.py                            # Bilingual RAG evaluation benchmark
    └── models/                                # Trained .pt / .onnx weights & thresholds
```

## Quickstart

### Local (GPU or CPU)

```bash
cd neurovision_ai
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                      # Add GEMINI_API_KEY and/or GROQ_API_KEY

# Build verified medical knowledge bases & Hybrid RAG index
python knowledge_base/fetch_medical_kb.py
python build_rag_index.py

# Launch Web Interface + FastAPI backend
uvicorn backend.api:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` (Swagger API docs at `http://127.0.0.1:8000/docs`).
Place trained checkpoints (`router_ct_mri.pt`, `best_radimagenet_densenet121.pt`, `best_radimagenet_densenet121_mri.pt`) in `neurovision_ai/models/`, or export lightweight ONNX weights with `python vision/export_onnx.py`.

### Docker (Lightweight ONNX Production Build)

```bash
docker build -t carevision-ai .
docker run -p 8000:8000 --env-file neurovision_ai/.env carevision-ai
```

## License & Disclaimer

Released under the [MIT License](LICENSE). CareVision AI is an educational research prototype only, not a certified medical device and not a substitute for professional medical diagnosis or emergency care.
