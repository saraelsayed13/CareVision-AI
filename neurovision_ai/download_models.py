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
MODELS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_FILES = [
    "router_ct_mri.pt",
    "best_radimagenet_densenet121.pt",
    "best_radimagenet_densenet121_mri.pt",
    "optimal_thresholds.json",
]


def ensure_models() -> None:
    missing = [name for name in MODEL_FILES if not (MODELS_DIR / name).exists()]
    if not missing:
        print(f"[download_models] All {len(MODEL_FILES)} model files present in {MODELS_DIR}")
        return

    repo_id = os.getenv("HF_MODEL_REPO", "").strip()
    if not repo_id:
        print(
            f"[download_models] Missing {missing}, and HF_MODEL_REPO is not set. "
            "Set HF_MODEL_REPO=<user>/<repo> or place checkpoints in neurovision_ai/models/."
        )
        return

    token = os.getenv("HF_TOKEN", "").strip() or None
    from huggingface_hub import hf_hub_download

    for filename in missing:
        try:
            cached_path = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                token=token,
            )
            shutil.copy2(cached_path, MODELS_DIR / filename)
            size_mb = (MODELS_DIR / filename).stat().st_size / (1024 * 1024)
            print(f"[download_models] Downloaded {filename} ({size_mb:.1f} MB) from {repo_id}")
        except Exception as exc:
            print(f"[download_models] Warning: could not download {filename} from {repo_id}: {exc}")


if __name__ == "__main__":
    ensure_models()
