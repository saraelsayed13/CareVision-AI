"""
CareVision AI - Automatic Model Checkpoint Downloader (Hugging Face Hub).

Downloads missing trained PyTorch checkpoints into neurovision_ai/models/
when HF_MODEL_REPO is configured (for Docker / Hugging Face Spaces deployment).

Usage:
  HF_MODEL_REPO=saraelsayed13/carevision-ai-models python download_models.py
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

MODEL_FILES = [
    ("router_ct_mri.pt", MODELS_DIR / "router_ct_mri.pt"),
    ("best_radimagenet_densenet121.pt", MODELS_DIR / "best_radimagenet_densenet121.pt"),
    ("best_radimagenet_densenet121_mri.pt", MODELS_DIR / "best_radimagenet_densenet121_mri.pt"),
    ("optimal_thresholds.json", MODELS_DIR / "optimal_thresholds.json"),
    ("kb_data/general_knowledge_base.md", KB_DATA_DIR / "general_knowledge_base.md"),
    ("kb_data/neuro_knowledge_base.md", KB_DATA_DIR / "neuro_knowledge_base.md"),
]


def ensure_models() -> None:
    missing = [(remote, local) for remote, local in MODEL_FILES if not local.exists()]
    if not missing:
        print(f"[download_models] All {len(MODEL_FILES)} model & KB files present.")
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
