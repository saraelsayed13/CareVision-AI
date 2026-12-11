"""
NeuroVision AI — Modular PyTorch Inference & Pure-PyTorch Grad-CAM Engine.

Automatically loads available checkpoints from ./models/:
  - models/best_radimagenet_densenet121.pt  (RSNA Head CT Hemorrhage — Binary + 5 Subtypes)
  - models/tumor_densenet121.pt             (Brain MRI Tumor — Glioma / Meningioma / Pituitary / No Tumor)
  - models/router_ct_mri.pt                 (Modality Router — CT vs MRI)

Supports raw Head CT DICOM (.dcm) with calibrated HU + RSNA 12-bit fix + 3-Channel CT Windowing,
as well as standard PNG/JPG brain scans.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pydicom
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

HEMORRHAGE_LABELS = [
    "epidural",
    "intraparenchymal",
    "intraventricular",
    "subarachnoid",
    "subdural",
    "any",
]
DEFAULT_HEMORRHAGE_THRESHOLDS = {
    "epidural": 0.75,
    "intraparenchymal": 0.60,
    "intraventricular": 0.68,
    "subarachnoid": 0.55,
    "subdural": 0.65,
    "any": 0.65,
}
DEFAULT_TUMOR_CLASSES = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]
DEFAULT_ROUTER_CLASSES = ["CT", "MRI"]

EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class DenseNet121Head(nn.Module):
    """Unified DenseNet121 wrapper matching our Kaggle training notebooks."""

    def __init__(self, num_classes: int, dropout: float = 0.30):
        super().__init__()
        base = models.densenet121(weights=None)
        self.features = base.features
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(base.classifier.in_features, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = F.relu(self.features(x), inplace=False)
        pooled = F.adaptive_avg_pool2d(feat, (1, 1)).flatten(1)
        return self.classifier(pooled)


class DenseNetGradCAM:
    """Dependency-free Grad-CAM targeting DenseNet121 features.norm5."""

    def __init__(self, model: nn.Module):
        self.model = model
        self.activations = None
        self.gradients = None
        self._h1 = model.features.norm5.register_forward_hook(self._save_act)
        self._h2 = model.features.norm5.register_full_backward_hook(self._save_grad)

    def _save_act(self, module, inp, out):
        self.activations = F.relu(out).detach()

    def _save_grad(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def generate(self, img_tensor: torch.Tensor, class_idx: int) -> np.ndarray:
        self.model.eval()
        self.model.zero_grad()
        logits = self.model(img_tensor)
        logits[0, class_idx].backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True)).squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam

    def remove(self) -> None:
        self._h1.remove()
        self._h2.remove()


def _first_scalar(val, default: float) -> float:
    if isinstance(val, (list, tuple, pydicom.multival.MultiValue)):
        val = val[0] if len(val) else default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def dicom_bytes_to_3window_rgb(raw_bytes: bytes, target_size: int = 256) -> tuple[np.ndarray, np.ndarray, str]:
    """
    Decode raw DICOM bytes -> calibrated Hounsfield Units + RSNA 12-bit fix -> 3-Window RGB.
    Returns (rgb_256, display_gray_224, dicom_modality_tag).
    """
    from io import BytesIO

    dcm = pydicom.dcmread(BytesIO(raw_bytes))
    modality = str(getattr(dcm, "Modality", "CT")).strip().upper()
    img = dcm.pixel_array.astype(np.float32)

    if modality == "CT":
        bits_stored = int(getattr(dcm, "BitsStored", 16))
        pixel_rep = int(getattr(dcm, "PixelRepresentation", 0))
        slope = _first_scalar(getattr(dcm, "RescaleSlope", 1.0), 1.0)
        intercept = _first_scalar(getattr(dcm, "RescaleIntercept", 0.0), 0.0)
        slope = 1.0 if (not np.isfinite(slope) or slope == 0.0) else slope

        if bits_stored == 12 and pixel_rep == 0 and intercept > -100.0:
            img = img + 1000.0
            img[img >= 4096.0] -= 4096.0
            intercept = -1000.0

        hu = img * slope + intercept
        if str(getattr(dcm, "PhotometricInterpretation", "MONOCHROME2")).strip().upper() == "MONOCHROME1":
            hu = float(hu.max() + hu.min()) - hu

        windows = [(40.0, 80.0), (80.0, 200.0), (600.0, 2800.0)]
        channels = [
            np.rint(np.clip((hu - (c - w / 2.0)) / w, 0.0, 1.0) * 255.0).astype(np.uint8)
            for c, w in windows
        ]
        rgb = np.stack(channels, axis=-1)
    else:
        # MRI DICOM min-max scaling to uint8 RGB
        mn, mx = float(img.min()), float(img.max())
        norm = np.rint(np.clip((img - mn) / max(mx - mn, 1e-6), 0.0, 1.0) * 255.0).astype(np.uint8)
        rgb = np.stack([norm, norm, norm], axis=-1)

    h, w = rgb.shape[:2]
    if h != w:
        side = max(h, w)
        top, left = (side - h) // 2, (side - w) // 2
        rgb = cv2.copyMakeBorder(rgb, top, side - h - top, left, side - w - left, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    rgb_256 = cv2.resize(rgb, (target_size, target_size), interpolation=cv2.INTER_AREA)
    display_gray = cv2.resize(rgb_256[:, :, 0], (224, 224), interpolation=cv2.INTER_AREA)
    return rgb_256, display_gray, ("MRI" if modality in ("MR", "MRI") else "CT")


def preprocess_brain_mri_roi(pil_img: Image.Image, target_size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic Brain ROI Auto-Crop + 1st-99th Percentile Standardization + Square Pad."""
    gray = np.asarray(pil_img.convert("L"), dtype=np.uint8)
    h, w = gray.shape

    border_vals = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    if h > 64 and w > 64 and float(np.percentile(border_vals, 90)) > 180.0:
        bh, bw = max(2, int(h * 0.025)), max(2, int(w * 0.025))
        gray = gray[bh : h - bh, bw : w - bw]
        h, w = gray.shape

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    otsu_thr, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = max(12, min(int(otsu_thr * 0.65), 60))
    mask = ((blurred > thr) & (gray < 253)).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    roi = gray
    if contours:
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) >= 0.10 * (h * w):
            x, y, bw, bh = cv2.boundingRect(largest)
            pad_x, pad_y = int(bw * 0.04), int(bh * 0.04)
            x1, y1 = max(0, x - pad_x), max(0, y - pad_y)
            x2, y2 = min(w, x + bw + pad_x), min(h, y + bh + pad_y)
            roi = gray[y1:y2, x1:x2]

    fg = roi[roi > 8]
    if fg.size > 100:
        p1, p99 = np.percentile(fg, [1.0, 99.0])
        if p99 - p1 > 10.0:
            roi_f = np.clip((roi.astype(np.float32) - p1) / (p99 - p1), 0.0, 1.0)
            roi = np.rint(roi_f * 255.0).astype(np.uint8)

    rh, rw = roi.shape
    if rh != rw:
        side = max(rh, rw)
        top, left = (side - rh) // 2, (side - rw) // 2
        roi = cv2.copyMakeBorder(roi, top, side - rh - top, left, side - rw - left, cv2.BORDER_CONSTANT, value=0)
    resized = cv2.resize(roi, (target_size, target_size), interpolation=cv2.INTER_AREA)
    rgb = np.stack([resized, resized, resized], axis=-1)
    display_gray = cv2.resize(resized, (224, 224), interpolation=cv2.INTER_AREA)
    return rgb, display_gray


def build_gradcam_visuals(display_gray_224: np.ndarray, cam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (heatmap_rgb_224, overlay_rgb_224) for Streamlit display."""
    cam_u8 = np.uint8(255 * cv2.resize(cam, (224, 224)))
    heatmap = cv2.cvtColor(cv2.applyColorMap(cam_u8, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    base_rgb = np.stack([display_gray_224] * 3, axis=-1) if display_gray_224.ndim == 2 else display_gray_224
    overlay = cv2.addWeighted(base_rgb, 0.58, heatmap, 0.42, 0)
    return heatmap, overlay


class NeuroVisionAnalyzer:
    """Unified Brain Scan Analyzer loading available PyTorch checkpoints cleanly."""

    def __init__(self, models_dir: Path = MODELS_DIR):
        self.models_dir = models_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.hemorrhage_model, self.hemorrhage_thresholds, self.hemorrhage_meta = self._load_hemorrhage()
        self.tumor_model, self.tumor_classes, self.tumor_preprocessing = self._load_tumor()
        self.router_model, self.router_classes, self.router_preprocessing = self._load_router()

    def status(self) -> dict[str, bool]:
        return {
            "hemorrhage_ct": self.hemorrhage_model is not None,
            "tumor_mri": self.tumor_model is not None,
            "modality_router": self.router_model is not None,
            "cuda": self.device.type == "cuda",
        }

    def _load_hemorrhage(self):
        candidates = [
            self.models_dir / "best_radimagenet_densenet121.pt",
            self.models_dir / "hemorrhage_densenet121.pt",
        ]
        ckpt_path = next((p for p in candidates if p.exists()), None)
        if ckpt_path is None:
            return None, DEFAULT_HEMORRHAGE_THRESHOLDS, {}

        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        model = DenseNet121Head(num_classes=6, dropout=0.30).to(self.device)
        sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        model.load_state_dict(sd, strict=True)
        model.eval()

        th = DEFAULT_HEMORRHAGE_THRESHOLDS.copy()
        if isinstance(ckpt, dict) and "optimal_thresholds" in ckpt:
            th.update(ckpt["optimal_thresholds"])
        th_json = self.models_dir / "optimal_thresholds.json"
        if th_json.exists():
            th.update(json.loads(th_json.read_text(encoding="utf-8")))
        meta = {"weight_source": ckpt.get("weight_source", "DenseNet121") if isinstance(ckpt, dict) else "DenseNet121"}
        return model, th, meta

    def _load_tumor(self):
        candidates = [
            self.models_dir / "best_radimagenet_densenet121_mri.pt",
            self.models_dir / "best_radimagenet_densenet121_mri.pth",
            self.models_dir / "tumor_densenet121.pt",
            self.models_dir / "tumor_densenet121.pth",
            self.models_dir / "best_tumor_densenet121.pt",
        ]
        ckpt_path = next((p for p in candidates if p.exists()), None)
        if ckpt_path is None:
            return None, DEFAULT_TUMOR_CLASSES, "raw"

        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        raw_classes = (
            ckpt.get("class_names") or ckpt.get("classes") or DEFAULT_TUMOR_CLASSES
            if isinstance(ckpt, dict)
            else DEFAULT_TUMOR_CLASSES
        )
        pretty_map = {
            "notumor": "No Tumor",
            "no_tumor": "No Tumor",
            "no tumor": "No Tumor",
            "glioma": "Glioma",
            "meningioma": "Meningioma",
            "pituitary": "Pituitary",
        }
        classes = [pretty_map.get(str(c).strip().lower(), str(c).replace("_", " ").title()) for c in raw_classes]
        preproc = ckpt.get("preprocessing", "raw") if isinstance(ckpt, dict) else "raw"
        model = DenseNet121Head(num_classes=len(classes), dropout=0.30).to(self.device)
        sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        model.load_state_dict(sd, strict=True)
        model.eval()
        return model, classes, preproc

    def _load_router(self):
        candidates = [
            self.models_dir / "router_ct_mri.pt",
            self.models_dir / "modality_router.pt",
        ]
        ckpt_path = next((p for p in candidates if p.exists()), None)
        if ckpt_path is None:
            return None, DEFAULT_ROUTER_CLASSES, "raw"

        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        classes = ckpt.get("class_names", DEFAULT_ROUTER_CLASSES) if isinstance(ckpt, dict) else DEFAULT_ROUTER_CLASSES
        preproc = ckpt.get("preprocessing", "raw") if isinstance(ckpt, dict) else "raw"
        model = DenseNet121Head(num_classes=len(classes), dropout=0.20).to(self.device)
        sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        model.load_state_dict(sd, strict=True)
        model.eval()
        return model, classes, preproc

    def predict_modality(self, pil_img: Image.Image, dicom_hint: str | None = None) -> tuple[str, float, str]:
        if self.router_model is not None:
            if self.router_preprocessing == "brain_roi_p1_p99":
                roi_rgb, _ = preprocess_brain_mri_roi(pil_img, target_size=256)
                x = EVAL_TRANSFORM(Image.fromarray(roi_rgb)).unsqueeze(0).to(self.device)
            else:
                x = EVAL_TRANSFORM(pil_img).unsqueeze(0).to(self.device)
            with torch.no_grad():
                p1 = torch.softmax(self.router_model(x), dim=1)
                p2 = torch.softmax(self.router_model(torch.flip(x, dims=[3])), dim=1)
                probs = (0.5 * (p1 + p2)).float().cpu().numpy()[0]
            idx = int(np.argmax(probs))
            return self.router_classes[idx], float(probs[idx]), "Modality Router CNN"
        if dicom_hint:
            return dicom_hint, 1.0, "DICOM Modality Metadata"
        return "CT", 0.5, "Default (Upload .dcm or select modality until Router .pt is added)"

    def analyze_upload(
        self,
        file_bytes: bytes,
        filename: str,
        modality_override: str = "Auto",
    ) -> dict:
        """Run full NeuroVision AI analysis (Modality -> Disease CNN -> Grad-CAM)."""
        is_dcm = filename.lower().endswith(".dcm")
        dicom_hint = None

        if is_dcm:
            rgb_256, display_gray, dicom_hint = dicom_bytes_to_3window_rgb(file_bytes)
            pil_img = Image.fromarray(rgb_256)
            router_pil = Image.fromarray(rgb_256[:, :, 0]).convert("RGB")
        else:
            from io import BytesIO

            pil_raw = Image.open(BytesIO(file_bytes)).convert("RGB")
            pil_img = pil_raw.resize((256, 256), Image.Resampling.LANCZOS)
            router_pil = pil_raw
            display_gray = np.asarray(pil_raw.resize((224, 224), Image.Resampling.LANCZOS).convert("L"))

        if modality_override in ("CT", "MRI"):
            modality, mod_conf, mod_src = modality_override, 1.0, "Manual Selection"
        else:
            modality, mod_conf, mod_src = self.predict_modality(router_pil, dicom_hint=dicom_hint)

        x = EVAL_TRANSFORM(pil_img).unsqueeze(0).to(self.device)

        # --- Branch A: Head CT -> Hemorrhage DenseNet121 ---
        if modality == "CT":
            if self.hemorrhage_model is None:
                return {
                    "ready": False,
                    "modality": "CT",
                    "modality_confidence": mod_conf,
                    "modality_source": mod_src,
                    "display_image": display_gray,
                    "message": (
                        "Place your trained checkpoint `best_radimagenet_densenet121.pt` "
                        "(and optional `optimal_thresholds.json`) into `neurovision_ai/models/` to run live CT Hemorrhage inference."
                    ),
                }

            with torch.no_grad():
                p1 = torch.sigmoid(self.hemorrhage_model(x))
                p2 = torch.sigmoid(self.hemorrhage_model(torch.flip(x, dims=[3])))
                probs = (0.5 * (p1 + p2)).float().cpu().numpy()[0]

            any_prob = float(probs[-1])
            hemorrhage_detected = any_prob >= self.hemorrhage_thresholds["any"]
            detected_subtypes = [
                HEMORRHAGE_LABELS[i]
                for i in range(5)
                if probs[i] >= self.hemorrhage_thresholds[HEMORRHAGE_LABELS[i]]
            ]
            target_idx = int(np.argmax(probs[:-1])) if hemorrhage_detected else 5

            gcam = DenseNetGradCAM(self.hemorrhage_model)
            cam = gcam.generate(x, class_idx=target_idx)
            gcam.remove()
            heatmap, overlay = build_gradcam_visuals(display_gray, cam)

            condition = (
                f"Intracranial Hemorrhage ({', '.join(s.title() for s in detected_subtypes)})"
                if hemorrhage_detected and detected_subtypes
                else ("Intracranial Hemorrhage (Any)" if hemorrhage_detected else "Normal Head CT (No Hemorrhage Detected)")
            )
            cnn_json = {
                "modality": "CT",
                "model": self.hemorrhage_meta.get("weight_source", "DenseNet121"),
                "condition": condition,
                "hemorrhage_detected": bool(hemorrhage_detected),
                "confidence": round(any_prob if hemorrhage_detected else (1.0 - any_prob), 4),
                "confidence_any": round(any_prob, 4),
                "detected_subtypes": detected_subtypes,
                "all_probabilities": {HEMORRHAGE_LABELS[i]: round(float(probs[i]), 4) for i in range(6)},
                "input_is_dicom": is_dcm,
            }
            return {
                "ready": True,
                "modality": "CT",
                "modality_confidence": mod_conf,
                "modality_source": mod_src,
                "display_image": display_gray,
                "heatmap": heatmap,
                "overlay": overlay,
                "cnn_result": cnn_json,
            }

        # --- Branch B: Brain MRI -> Brain Tumor DenseNet121 ---
        if self.tumor_model is None:
            return {
                "ready": False,
                "modality": "MRI",
                "modality_confidence": mod_conf,
                "modality_source": mod_src,
                "display_image": display_gray,
                "message": (
                    "Place your teammate's trained checkpoint `best_radimagenet_densenet121_mri.pt` "
                    "into `neurovision_ai/models/` to run live Brain Tumor MRI inference."
                ),
            }

        if self.tumor_preprocessing == "brain_roi_p1_p99":
            roi_rgb, display_gray = preprocess_brain_mri_roi(pil_img, target_size=256)
            x_mri = EVAL_TRANSFORM(Image.fromarray(roi_rgb)).unsqueeze(0).to(self.device)
        else:
            x_mri = x

        with torch.no_grad():
            p1 = torch.softmax(self.tumor_model(x_mri), dim=1)
            p2 = torch.softmax(self.tumor_model(torch.flip(x_mri, dims=[3])), dim=1)
            probs = (0.5 * (p1 + p2)).float().cpu().numpy()[0]
        top_idx = int(np.argmax(probs))
        pred_class = self.tumor_classes[top_idx]

        gcam = DenseNetGradCAM(self.tumor_model)
        cam = gcam.generate(x_mri, class_idx=top_idx)
        gcam.remove()
        heatmap, overlay = build_gradcam_visuals(display_gray, cam)

        cnn_json = {
            "modality": "MRI",
            "model": "DenseNet121 (Brain Tumor MRI)",
            "condition": pred_class,
            "hemorrhage_detected": False,
            "confidence": round(float(probs[top_idx]), 4),
            "detected_subtypes": [] if "no tumor" in pred_class.lower() else [pred_class.lower()],
            "all_probabilities": {self.tumor_classes[i]: round(float(probs[i]), 4) for i in range(len(self.tumor_classes))},
            "input_is_dicom": is_dcm,
        }
        return {
            "ready": True,
            "modality": "MRI",
            "modality_confidence": mod_conf,
            "modality_source": mod_src,
            "display_image": display_gray,
            "heatmap": heatmap,
            "overlay": overlay,
            "cnn_result": cnn_json,
        }
