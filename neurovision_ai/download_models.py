"""
CareVision AI - Automatic Model & Knowledge Base Downloader (Hugging Face Hub).

Downloads missing model weights (PyTorch .pt or lightweight ONNX .onnx + metadata)
and verified knowledge base files when HF_MODEL_REPO is configured.

Usage:
  HF_MODEL_REPO=sarsoraa/carevision-ai-models python download_models.py
  CAREVISION_VISION_BACKEND=onnx HF_MODEL_REPO=sarsoraa/carevision-ai-models python download_models.py
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    pass

MODELS_DIR = Path(__file__).resolve().parent / "models"
KB_DATA_DIR = Path(__file__).resolve().parent / "knowledge_base" / "data"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
KB_DATA_DIR.mkdir(parents=True, exist_ok=True)

COMMON_FILES = [
    ("optimal_thresholds.json", MODELS_DIR / "optimal_thresholds.json"),
    ("kb_data/general_knowledge_base.md", KB_DATA_DIR / "general_knowledge_base.md"),
    ("kb_data/neuro_knowledge_base.md", KB_DATA_DIR / "neuro_knowledge_base.md"),
]

TORCH_MODEL_FILES = [
    ("router_ct_mri.pt", MODELS_DIR / "router_ct_mri.pt"),
    ("best_radimagenet_densenet121.pt", MODELS_DIR / "best_radimagenet_densenet121.pt"),
    ("best_radimagenet_densenet121_mri.pt", MODELS_DIR / "best_radimagenet_densenet121_mri.pt"),
]

ONNX_MODEL_FILES = [
    ("onnx/router_ct_mri.onnx", MODELS_DIR / "router_ct_mri.onnx"),
    ("onnx/router_ct_mri.meta.json", MODELS_DIR / "router_ct_mri.meta.json"),
    ("onnx/hemorrhage_ct_densenet121.onnx", MODELS_DIR / "hemorrhage_ct_densenet121.onnx"),
    ("onnx/hemorrhage_ct_densenet121.meta.json", MODELS_DIR / "hemorrhage_ct_densenet121.meta.json"),
    ("onnx/tumor_mri_densenet121.onnx", MODELS_DIR / "tumor_mri_densenet121.onnx"),
    ("onnx/tumor_mri_densenet121.meta.json", MODELS_DIR / "tumor_mri_densenet121.meta.json"),
]


def _select_files() -> list[tuple[str, Path]]:
    backend = os.getenv("CAREVISION_VISION_BACKEND", "auto").strip().lower()
    low_mem = os.getenv("CAREVISION_LOW_MEM", "0").strip().lower() in ("1", "true", "yes")
    if backend == "onnx" or low_mem:
        return ONNX_MODEL_FILES + COMMON_FILES
    return TORCH_MODEL_FILES + COMMON_FILES


def ensure_models() -> None:
    files = _select_files()
    missing = [(remote, local) for remote, local in files if not local.exists()]
    if not missing:
        print(f"[download_models] All {len(files)} model & KB files present.")
        return

    repo_id = os.getenv("HF_MODEL_REPO", "").strip()
    if not repo_id:
        names = [r for r, _ in missing]
        print(
            f"[download_models] Missing {names}, and HF_MODEL_REPO is not set. "
            "Set HF_MODEL_REPO=<user>/<repo> or place checkpoints in neurovision_ai/models/."
        )
        return

    token = os.getenv("HF_TOKEN", "").strip() or None
    from huggingface_hub import hf_hub_download

    for remote_name, local_path in missing:
        try:
            cached_path = hf_hub_download(
                repo_id=repo_id,
                filename=remote_name,
                token=token,
            )
            local_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cached_path, local_path)
            size_mb = local_path.stat().st_size / (1024 * 1024)
            print(f"[download_models] Downloaded {remote_name} ({size_mb:.1f} MB) from {repo_id}")
        except Exception as exc:
            print(f"[download_models] Warning: could not download {remote_name} from {repo_id}: {exc}")


if __name__ == "__main__":
    ensure_models()
