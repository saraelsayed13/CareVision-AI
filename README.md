<div align="center">

# CareVision AI

**Where Medical Vision Meets Clear Care**

Clinical brain CT/MRI screening paired with a bilingual Arabic/English medical RAG assistant grounded in WHO, NHS, NIH, and RSNA.

[![Live Demo](https://img.shields.io/badge/Live%20Demo-CareVision%20AI-1E6F68?style=for-the-badge&logo=streamlit&logoColor=white)](https://carevision-neuro.streamlit.app)
[![Model Weights](https://img.shields.io/badge/Hugging%20Face-Model%20Weights-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/sarsoraa/carevision-ai-models)

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-DenseNet121-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Deploy-Docker-2496ED?style=flat-square&logo=docker&logoColor=white)
![Qdrant](https://img.shields.io/badge/Vector%20DB-Qdrant%20Hybrid-DC244C?style=flat-square)
![Explainability](https://img.shields.io/badge/XAI-Grad--CAM-1E6F68?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

<br/><br/>
<img src="assets/preview_home.png" width="88%" alt="CareVision AI Home Workspace" />

</div>

## System Architecture

```mermaid
flowchart LR
    U[User: Text / Voice / Brain Scan] --> W{Workspace}
    W -->|Medical Consultation| G[General Hybrid RAG<br/>Qdrant + BM25 RRF]
    W -->|Brain Scan & Neurology| R[Modality Routing<br/>CT vs MRI]
    R -->|Head CT| CT[Hemorrhage CNN<br/>DenseNet121 + Grad-CAM]
    R -->|Brain MRI| MRI[Brain Tumor CNN<br/>DenseNet121 + Grad-CAM]
    CT -->|Read-Only JSON| N[Neurology Hybrid RAG<br/>Scan-Aware Explanation]
    MRI -->|Read-Only JSON| N
    G --> C[Grounded Answer + Official Citations]
    N --> C
```

## Core Modules

- **CT vs. MRI Modality Router (`vision/`):** Unified anti-shortcut Brain ROI preprocessing (`brain_roi_p1_p99`) on CT Brain Window grayscale and Brain MRI with DenseNet121 + Flip TTA for automatic `.dcm`, `.png`, and `.jpg` routing.
- **Head CT Hemorrhage Screening (`vision/`):** Calibrated DICOM Hounsfield Units (HU), 12-bit fix, 3-channel neuroradiology windowing (Brain, Subdural, Bone), patient-level zero-leakage split, DenseNet121 multi-label detection (Binary + 5 subtypes) with Flip TTA, and Pure-PyTorch Grad-CAM.
- **Brain MRI Tumor Classification (`vision/`):** SHA-256 + perceptual dHash leak-free splits, automatic Brain ROI contour cropping, 1st-99th percentile intensity standardization, domain-generalization augmentations, DenseNet121 4-class screening (Glioma, Meningioma, Pituitary, No Tumor) with Flip TTA, and Grad-CAM.
- **Medical Consultation (`rag/`):** Bilingual Arabic/English chat with voice input (Whisper + Gemini Audio fallback), persistent multi-turn history, and clickable WHO, NHS, and NIH citations.
- **Scan-Aware Neurology Assistant (`rag/`):** Backed by NIH NINDS, NCI, and RSNA. Strict clinical boundary: only the CNN analyzes scans; the assistant explains predictions as read-only context.
- **Hybrid Retrieval & Guardrails (`rag/`):** Parent-child chunking, Qdrant dense search + BM25 fused via RRF, out-of-domain filtering, emergency alerts, and automatic Gemini-to-Groq failover.
- **FastAPI Backend & Docker Deployment (`backend/`, `Dockerfile`):** Decoupled REST API (`/health`, `/api/v1/scan/analyze`, `/api/v1/chat`, `/api/v1/voice/transcribe`, Swagger `/docs`) packaged with Streamlit for single-container deployment on Docker or Hugging Face Spaces.

## Key Results

- **CT vs. MRI Modality Router (898 unseen test scans, patient + dHash leak-free):** `99.44%` Test Accuracy, `99.98%` ROC-AUC, `100%` CT Recall.
- **Head CT Hemorrhage CNN (25,647 unseen test slices, zero patient leakage):** `95.22%` Binary Accuracy, `97.10%` Binary ROC-AUC, `96.86%` Mean ROC-AUC across all 6 labels.
- **Brain MRI Tumor CNN (1,445 unseen test scans, SHA-256 + dHash leak-free):** `94.95%` Test Accuracy, `98.95%` Macro ROC-AUC, `94.81%` Macro-F1 across all 4 classes.
- **Bilingual Hybrid Medical RAG (`eval_rag.py`):** `1.000` Recall@5, `1.000` MRR (English and Arabic), `100%` out-of-domain rejection.

### CT vs. MRI Modality Router Evaluation

<p align="center">
  <img src="neurovision_ai/evaluation/ct_mri_router/02_router_test_confusion_and_roc.png" width="88%" alt="CT vs MRI Router Test Confusion Matrix and ROC Curve" />
</p>

### Head CT Hemorrhage Evaluation & Grad-CAM

<p align="center">
  <img src="neurovision_ai/evaluation/ct_hemorrhage/04_test_confusion_and_roc.png" width="88%" alt="CT Test Confusion Matrix and ROC Curves" />
</p>

<p align="center">
  <img src="neurovision_ai/evaluation/ct_hemorrhage/05_gradcam_explanations.png" width="88%" alt="CT Grad-CAM Visual Explanations" />
</p>

### Brain MRI Tumor Evaluation & Grad-CAM

<p align="center">
  <img src="neurovision_ai/evaluation/mri_tumor/04_test_confusion_and_roc.png" width="88%" alt="MRI Test Confusion Matrix and ROC Curves" />
</p>

<p align="center">
  <img src="neurovision_ai/evaluation/mri_tumor/05_gradcam_explanations.png" width="88%" alt="MRI Grad-CAM Visual Explanations" />
</p>

## Repository Layout

```text
CareVision-AI/
├── Dockerfile                                 # Single-container FastAPI + Streamlit deployment
├── assets/                                    # UI preview screenshots
├── notebooks/
│   ├── ct_mri_router_densenet121.ipynb        # CT vs. MRI Modality Router training & evaluation
│   ├── rsna_hemorrhage_densenet121.ipynb      # Head CT Hemorrhage training & evaluation
│   └── mri_brain_tumor_densenet121.ipynb      # Brain MRI Tumor training & evaluation
└── neurovision_ai/
    ├── app.py                                 # Streamlit web application
    ├── start.sh                               # Container entrypoint (FastAPI + Streamlit)
    ├── download_models.py                     # Optional Hugging Face Hub checkpoint fetcher
    ├── build_rag_index.py                     # Local Qdrant + BM25 index builder
    ├── eval_rag.py                            # Bilingual RAG evaluation suite
    ├── backend/                               # FastAPI REST API (api.py, Swagger /docs)
    ├── rag/                                   # Hybrid RAG, guardrails, voice, LLM failover
    ├── vision/                                # PyTorch CNN inference & Grad-CAM
    ├── knowledge_base/                        # KB build script & source provenance manifest
    ├── sample_scans/
    │   ├── ct_hemorrhage/                     # 10 unseen RSNA Test CT DICOMs
    │   └── mri_tumor/                         # 8 unseen Test Brain MRI scans
    ├── evaluation/
    │   ├── ct_mri_router/                     # Router confusion matrix, ROC & metrics
    │   ├── ct_hemorrhage/                     # CT curves, ROC, Confusion Matrix & Grad-CAM
    │   └── mri_tumor/                         # MRI curves, ROC, Confusion Matrix & Grad-CAM
    └── models/                                # Trained .pt checkpoints + thresholds
```

## Quickstart

```bash
cd neurovision_ai
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                      # Add GEMINI_API_KEY and/or GROQ_API_KEY

# Build verified medical knowledge bases (WHO, NHS, NIH, RSNA, MedQuAD) & vector index
python knowledge_base/fetch_medical_kb.py
python build_rag_index.py

# Run FastAPI backend + Streamlit UI (or run `streamlit run app.py` standalone)
uvicorn backend.api:app --host 127.0.0.1 --port 8000 &
CAREVISION_API_URL=http://127.0.0.1:8000 streamlit run app.py
```

Trained `.pt` weights (`router_ct_mri.pt`, `best_radimagenet_densenet121.pt`, `best_radimagenet_densenet121_mri.pt`) are hosted on [Hugging Face (`sarsoraa/carevision-ai-models`)](https://huggingface.co/sarsoraa/carevision-ai-models) and download automatically when `HF_MODEL_REPO=sarsoraa/carevision-ai-models` is set.

### Docker / Hugging Face Spaces

```bash
docker build -t carevision-ai .
docker run -p 7860:7860 --env-file neurovision_ai/.env carevision-ai
```

## License & Disclaimer

Licensed under the [MIT License](LICENSE). CareVision AI is an educational research prototype only, not a certified medical device and not a substitute for professional medical diagnosis or emergency care.
