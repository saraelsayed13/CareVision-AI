<div align="center">

# CareVision AI

**Clinical brain CT/MRI screening paired with a bilingual Arabic/English medical assistant grounded in WHO, NHS, NIH, and RSNA.**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-CareVision%20AI-1E6F68?style=for-the-badge)](https://carevision-ai-efc94.containers.snapdeploy.app)

**Live Demo:** https://carevision-ai-efc94.containers.snapdeploy.app

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/Vision-PyTorch%20%26%20ONNX-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Frontend](https://img.shields.io/badge/Frontend-HTML%20%2F%20CSS%20%2F%20JS-0F766E?style=flat-square)
![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Deploy-Docker-2496ED?style=flat-square&logo=docker&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

<br/>
<img width="90%" alt="CareVision AI Web Interface" src="https://github.com/user-attachments/assets/cd884697-5ef1-47bd-a3f4-e54e08c2eaad" />

</div>

## Highlights

- **Automatic Modality Routing:** Detects Head CT vs. Brain MRI automatically from `.dcm`, `.png`, and `.jpg` scans using unified Brain ROI preprocessing (`brain_roi_p1_p99`) and DenseNet121 with Flip TTA.
- **Explainable Brain Scan Screening:** Head CT hemorrhage detection (Binary + 5 subtypes with 3-channel HU windowing) and Brain MRI tumor classification (Glioma, Meningioma, Pituitary, No Tumor) with Grad-CAM visual attention overlays.
- **Bilingual Medical Assistant (EN / AR):** Dual knowledge-base Hybrid RAG (Qdrant + BM25 RRF) with voice input, emergency alerts, out-of-domain guardrails, and verified WHO, NHS, NIH, and RSNA references.
- **Lightweight Production Stack:** Custom bilingual Light/Dark web frontend (`frontend/`) paired with a decoupled FastAPI REST API (`backend/`) supporting both PyTorch GPU and low-memory ONNX Runtime deployment (~280 MB RAM).

## Web Interface (`frontend/`)

- **Brain Scan Studio:** Drag-and-drop upload (`.dcm`, `.png`, `.jpg`), curated CT/MRI sample scan picker, and a live 3-step clinical screening workflow.
- **Interactive Visual Attention Viewer:** Before/after split wipe curtain, live overlay opacity slider, side-by-side comparison, zoom controls, radial confidence gauge, and one-click **Clinical PDF Report** export.
- **Bilingual Medical Consultation:** Dedicated General Consultation workspace and scan-linked Neurology Assistant with voice recording, clickable official citations, emergency warning banners, and private per-browser history (`localStorage`).
- **Adaptive UX:** One-click **Light / Dark mode** toggle and full **English (LTR) / Arabic (RTL)** language switching with zero build dependencies.

## Architecture

```mermaid
flowchart LR
    U[User: Scan / Text / Voice] --> UI[Web Frontend & FastAPI]
    UI -->|General Medical| G[General Hybrid RAG]
    UI -->|Brain Scan| R[CT vs MRI Router]
    R -->|Head CT| CT[CT Hemorrhage CNN + Grad-CAM]
    R -->|Brain MRI| MRI[MRI Tumor CNN + Grad-CAM]
    CT -->|Read-Only JSON| N[Neurology Hybrid RAG]
    MRI -->|Read-Only JSON| N
    G --> OUT[Grounded Answer + Citations]
    N --> OUT
```

## Evaluation Results

| Module | Leak-Free Test Set | Key Metrics |
| :--- | :--- | :--- |
| **CT vs. MRI Modality Router** | 898 unseen scans | `99.44%` Accuracy, `99.98%` ROC-AUC, `100%` CT Recall |
| **Head CT Hemorrhage CNN** | 25,647 unseen slices | `95.22%` Binary Acc, `97.10%` Binary AUC, `96.86%` Mean AUC |
| **Brain MRI Tumor CNN** | 1,445 unseen scans | `94.95%` Accuracy, `98.95%` Macro ROC-AUC, `94.81%` Macro-F1 |
| **Bilingual Hybrid Medical RAG** | EN + AR eval suite | `1.000` Recall@5, `1.000` MRR, `100%` OOD Rejection |

<details>
<summary><strong>View Confusion Matrices, ROC Curves & Grad-CAM Visuals</strong></summary>

<p align="center">
  <img src="neurovision_ai/evaluation/ct_mri_router/02_router_test_confusion_and_roc.png" width="88%" alt="CT vs MRI Router Evaluation" />
</p>
<p align="center">
  <img src="neurovision_ai/evaluation/ct_hemorrhage/04_test_confusion_and_roc.png" width="88%" alt="Head CT Hemorrhage Evaluation" />
</p>
<p align="center">
  <img src="neurovision_ai/evaluation/ct_hemorrhage/05_gradcam_explanations.png" width="88%" alt="Head CT Grad-CAM" />
</p>
<p align="center">
  <img src="neurovision_ai/evaluation/mri_tumor/04_test_confusion_and_roc.png" width="88%" alt="Brain MRI Tumor Evaluation" />
</p>
<p align="center">
  <img src="neurovision_ai/evaluation/mri_tumor/05_gradcam_explanations.png" width="88%" alt="Brain MRI Grad-CAM" />
</p>

</details>

## Project Structure

```text
CareVision-AI/
├── Dockerfile                  # Lightweight ONNX FastAPI + Web UI container
├── frontend/                   # Bilingual Light/Dark clinical web interface
├── notebooks/                  # Training & evaluation notebooks (Router, CT, MRI)
└── neurovision_ai/
    ├── backend/                # FastAPI REST API & Swagger docs (/docs)
    ├── vision/                 # PyTorch & ONNX inference, Grad-CAM, ONNX exporter
    ├── rag/                    # Hybrid RAG retriever, guardrails, voice, LLM failover
    ├── knowledge_base/         # Verified medical KB fetcher & source manifest
    ├── sample_scans/           # Unseen CT DICOM and Brain MRI sample cases
    └── evaluation/             # Saved evaluation curves, confusion matrices & visuals
```

## Quickstart

### Local

```bash
cd neurovision_ai
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # Set GEMINI_API_KEY and/or GROQ_API_KEY

python knowledge_base/fetch_medical_kb.py
python build_rag_index.py
uvicorn backend.api:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` (API docs at `/docs`). Place trained model weights inside `neurovision_ai/models/`.

### Docker

```bash
docker build -t carevision-ai .
docker run -p 8000:8000 --env-file neurovision_ai/.env carevision-ai
```

## License & Disclaimer

Released under the [MIT License](LICENSE). CareVision AI is an educational research prototype only, not a certified medical device and not a substitute for professional medical diagnosis or emergency care.
