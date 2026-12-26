"""
CareVision AI - PyTorch to ONNX Exporter with Embedded Exact DenseNet121 CAM.

Exports the 3 trained DenseNet121 checkpoints into lightweight ONNX models so
production inference can run via `onnxruntime` without PyTorch (~4x lower RAM):
  - router_ct_mri.onnx               -> outputs: logits [B, 2]
  - hemorrhage_ct_densenet121.onnx   -> outputs: logits [B, 6], cams [B, 6, 7, 7]
  - tumor_mri_densenet121.onnx       -> outputs: logits [B, 4], cams [B, 4, 7, 7]

Mathematical equivalence of embedded CAM to Grad-CAM for DenseNet121:
  Because DenseNet121 applies Global Average Pooling followed by a single Linear
  layer W[C, 1024], d(logit_c)/d(feat_k) = W[c, k] / (H * W) identically everywhere.
  Thus ReLU(sum_k (W[c, k] / (H * W)) * feat_k) is algebraically identical to
  Grad-CAM targeting features.norm5, with zero backward pass or autograd required.

Usage:
  python vision/export_onnx.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F

from vision.inference import (
    DEFAULT_HEMORRHAGE_THRESHOLDS,
    DEFAULT_ROUTER_CLASSES,
    DEFAULT_TUMOR_CLASSES,
    DenseNet121Head,
    DenseNetGradCAM,
    MODELS_DIR,
)


class DenseNet121CAMExportWrapper(nn.Module):
    """Wraps a trained DenseNet121Head to emit logits and exact CAM maps in one pass."""

    def __init__(self, head: DenseNet121Head, include_cam: bool = True):
        super().__init__()
        self.features = head.features
        self.classifier = head.classifier
        self.include_cam = include_cam

    def forward(self, x: torch.Tensor):
        raw_norm5 = self.features(x)
        feat = F.relu(raw_norm5, inplace=False)
        pooled = F.adaptive_avg_pool2d(feat, (1, 1)).flatten(1)
        logits = self.classifier(pooled)
        if not self.include_cam:
            return logits
        # Exact Grad-CAM weights at features.norm5:
        # d(logit_c)/d(norm5) = (W[c, k] / 49) * (norm5 > 0)
        # weights[b, c, k] = mean_{h,w}(d(logit_c)/d(norm5)) = (W[c, k] / 49) * pos_frac[b, k]
        pos_frac = (raw_norm5 > 0).to(feat.dtype).mean(dim=(2, 3), keepdim=True)
        scaled_feat = feat * pos_frac
        linear: nn.Linear = self.classifier[1]
        weight = linear.weight.unsqueeze(-1).unsqueeze(-1)  # [C, 1024, 1, 1]
        cams = F.relu(F.conv2d(scaled_feat, weight) / 49.0)  # [B, C, 7, 7]
        return logits, cams


def _export_single(
    name: str,
    pt_path: Path,
    onnx_path: Path,
    meta_path: Path,
    num_classes: int,
    dropout: float,
    include_cam: bool,
    meta: dict,
) -> None:
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt

    model = DenseNet121Head(num_classes=num_classes, dropout=dropout)
    model.load_state_dict(sd, strict=True)
    model.eval()

    wrapper = DenseNet121CAMExportWrapper(model, include_cam=include_cam)
    wrapper.eval()

    dummy = torch.randn(1, 3, 224, 224)
    output_names = ["logits", "cams"] if include_cam else ["logits"]

    torch.onnx.export(
        wrapper,
        dummy,
        str(onnx_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=output_names,
        dynamic_axes=None,
        dynamo=False,
    )

    # Ensure single self-contained .onnx file (no external .data sidecar)
    proto = onnx.load(str(onnx_path))
    onnx.checker.check_model(proto)
    onnx.save_model(proto, str(onnx_path), save_as_external_data=False)
    sidecar = Path(str(onnx_path) + ".data")
    if sidecar.exists():
        sidecar.unlink()

    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Numerical parity verification against PyTorch (+ Grad-CAM if enabled)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    test_np = np.random.RandomState(42).randn(1, 3, 224, 224).astype(np.float32)
    test_t = torch.from_numpy(test_np)

    with torch.no_grad():
        pt_logits = model(test_t).numpy()
    ort_out = sess.run(None, {"input": test_np})
    ort_logits = ort_out[0]
    max_logit_diff = float(np.max(np.abs(pt_logits - ort_logits)))

    cam_msg = ""
    if include_cam:
        max_cam_diff = 0.0
        for c in range(num_classes):
            gcam = DenseNetGradCAM(model)
            pt_cam = gcam.generate(test_t, class_idx=c)
            gcam.remove()
            ort_cam_raw = ort_out[1][0, c]
            ort_cam = (ort_cam_raw - ort_cam_raw.min()) / (ort_cam_raw.max() - ort_cam_raw.min() + 1e-8)
            max_cam_diff = max(max_cam_diff, float(np.max(np.abs(pt_cam - ort_cam))))
        cam_msg = f" | max_cam_diff(all {num_classes} classes)={max_cam_diff:.2e}"
        assert max_cam_diff < 1e-4, f"CAM parity mismatch for {name}: {max_cam_diff}"

    assert max_logit_diff < 1e-4, f"Logit parity mismatch for {name}: {max_logit_diff}"
    size_mb = onnx_path.stat().st_size / (1024 * 1024)
    print(f"[export_onnx] {name}: {onnx_path.name} ({size_mb:.1f} MB) | max_logit_diff={max_logit_diff:.2e}{cam_msg}")


def export_all(models_dir: Path = MODELS_DIR) -> None:
    # 1. Modality Router (CT vs MRI)
    router_pt = models_dir / "router_ct_mri.pt"
    if router_pt.exists():
        ckpt = torch.load(router_pt, map_location="cpu", weights_only=False)
        classes = ckpt.get("class_names", DEFAULT_ROUTER_CLASSES) if isinstance(ckpt, dict) else DEFAULT_ROUTER_CLASSES
        preproc = ckpt.get("preprocessing", "brain_roi_p1_p99") if isinstance(ckpt, dict) else "brain_roi_p1_p99"
        _export_single(
            name="Modality Router",
            pt_path=router_pt,
            onnx_path=models_dir / "router_ct_mri.onnx",
            meta_path=models_dir / "router_ct_mri.meta.json",
            num_classes=len(classes),
            dropout=0.20,
            include_cam=False,
            meta={
                "class_names": classes,
                "preprocessing": preproc,
                "weight_source": ckpt.get("weight_source", "DenseNet121") if isinstance(ckpt, dict) else "DenseNet121",
            },
        )

    # 2. Head CT Hemorrhage (Binary + 5 Subtypes)
    hem_pt = models_dir / "best_radimagenet_densenet121.pt"
    if hem_pt.exists():
        ckpt = torch.load(hem_pt, map_location="cpu", weights_only=False)
        th = DEFAULT_HEMORRHAGE_THRESHOLDS.copy()
        if isinstance(ckpt, dict) and "optimal_thresholds" in ckpt:
            th.update(ckpt["optimal_thresholds"])
        th_json = models_dir / "optimal_thresholds.json"
        if th_json.exists():
            th.update(json.loads(th_json.read_text(encoding="utf-8")))
        _export_single(
            name="CT Hemorrhage",
            pt_path=hem_pt,
            onnx_path=models_dir / "hemorrhage_ct_densenet121.onnx",
            meta_path=models_dir / "hemorrhage_ct_densenet121.meta.json",
            num_classes=6,
            dropout=0.30,
            include_cam=True,
            meta={
                "optimal_thresholds": th,
                "weight_source": ckpt.get("weight_source", "DenseNet121") if isinstance(ckpt, dict) else "DenseNet121",
            },
        )

    # 3. Brain MRI Tumor (4 Classes)
    mri_pt = models_dir / "best_radimagenet_densenet121_mri.pt"
    if mri_pt.exists():
        ckpt = torch.load(mri_pt, map_location="cpu", weights_only=False)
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
        preproc = ckpt.get("preprocessing", "brain_roi_p1_p99") if isinstance(ckpt, dict) else "brain_roi_p1_p99"
        _export_single(
            name="MRI Tumor",
            pt_path=mri_pt,
            onnx_path=models_dir / "tumor_mri_densenet121.onnx",
            meta_path=models_dir / "tumor_mri_densenet121.meta.json",
            num_classes=len(classes),
            dropout=0.30,
            include_cam=True,
            meta={
                "class_names": classes,
                "preprocessing": preproc,
                "weight_source": ckpt.get("weight_source", "DenseNet121") if isinstance(ckpt, dict) else "DenseNet121",
            },
        )


if __name__ == "__main__":
    export_all()
