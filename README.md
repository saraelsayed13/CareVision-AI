<div align="center">

# CareVision AI

**Where Medical Vision Meets Clear Care**

Clinical brain CT/MRI screening paired with a bilingual Arabic/English medical RAG assistant grounded in WHO, NHS, NIH, and RSNA.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-DenseNet121-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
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
    W -->|Brain Scan & Neurology| R[Modality Router<br/>CT vs MRI]
    R -->|Head CT| CT[Hemorrhage CNN<br/>DenseNet121 + Grad-CAM]
    R -->|Brain MRI| MRI[Brain Tumor CNN<br/>DenseNet121 + Grad-CAM]
    CT -->|Read-Only JSON| N[Neurology Hybrid RAG<br/>Scan-Aware Explanation]
    MRI -->|Read-Only JSON| N
    G --> C[Grounded Answer + Official Citations]
    N --> C
```

## Core Modules

- **Brain Imaging (`vision/`):** Decodes Head CT DICOM (HU calibration + 3-channel Brain/Subdural/Bone windowing) and PNG/JPG scans, runs DenseNet121 with Flip TTA, and renders Pure-PyTorch Grad-CAM heatmaps. Modularly extensible to Brain MRI tumor classification and CT/MRI routing.
- **Medical Consultation (`rag/`):** Bilingual Arabic/English chat with voice input (Whisper + Gemini Audio fallback), persistent multi-turn history, and clickable WHO, NHS, and NIH citations.
- **Neurology Assistant (`rag/`):** Scan-aware specialist backed by NIH NINDS, NCI, and RSNA. Strict safety boundary: only the CNN analyzes images; the assistant explains predictions as read-only context.
- **Hybrid Retrieval & Guardrails (`rag/`):** Parent-child chunking, Qdrant dense search + BM25 fused via RRF, out-of-domain filtering, emergency alerts, and automatic Gemini-to-Groq failover.

## Key Results

- **Brain Hemorrhage CNN (25,647 unseen test slices, zero patient leakage):** `95.22%` Binary Accuracy, `97.10%` Binary ROC-AUC, `96.86%` Mean ROC-AUC across all 6 labels.
- **Bilingual Hybrid Medical RAG (`eval_rag.py`):** `1.000` Recall@5, `1.000` MRR (English and Arabic), `100%` out-of-domain rejection.

<p align="center">
  <img src="neurovision_ai/evaluation_plots/04_test_confusion_and_roc.png" width="88%" alt="Test Confusion Matrix and ROC Curves" />
</p>

<p align="center">
  <img src="neurovision_ai/evaluation_plots/05_gradcam_explanations.png" width="88%" alt="Grad-CAM Visual Explanations on Unseen Head CT Scans" />
</p>

## Repository Layout

```text
carevision-ai/
├── assets/                               # UI preview screenshots
├── notebooks/rsna_hemorrhage_densenet121.ipynb
└── neurovision_ai/
    ├── app.py                            # Streamlit web application
    ├── build_rag_index.py                # Local Qdrant + BM25 index builder
    ├── eval_rag.py                       # Bilingual RAG evaluation suite
    ├── rag/                              # Hybrid RAG, guardrails, voice, LLM failover
    ├── vision/                           # PyTorch CNN inference & Grad-CAM
    ├── knowledge_base/                   # KB build script & source provenance manifest
    ├── demo_dicoms/                      # 10 unseen RSNA Test CT DICOMs
    ├── evaluation_plots/                 # Curves, ROC, Confusion Matrix, Grad-CAM
    └── models/                           # Trained .pt checkpoints + thresholds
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

streamlit run app.py
```

Place trained `.pt` weights inside `neurovision_ai/models/` (`best_radimagenet_densenet121.pt`, and optionally `tumor_densenet121.pt` and `router_ct_mri.pt`).

## License & Disclaimer

Licensed under the [MIT License](LICENSE). CareVision AI is an educational research prototype only, not a certified medical device and not a substitute for professional medical diagnosis or emergency care.
