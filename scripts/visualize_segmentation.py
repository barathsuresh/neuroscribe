"""Diagnostic-only: render predicted-vs-ground-truth segmentation overlays and
compute Dice scores for the 5 sanity-check patients. Reads existing outputs
from scripts/segmentation_sanity_check.py; does not modify pipeline code.
"""

from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

from src.config import REPO_ROOT

PATIENT_IDS = [f"BraTS20_Training_{i:03d}" for i in (1, 2, 3, 4, 5)]
RAW_ROOT = REPO_ROOT / "data" / "raw" / "brats2020" / "BraTS2020_TrainingData" / "MICCAI_BraTS2020_TrainingData"
PRED_DIR = REPO_ROOT / "data" / "processed" / "predicted_masks"

LABEL_COLORS = {
    1: (0.90, 0.20, 0.20),  # necrotic/NET - red
    2: (0.20, 0.75, 0.30),  # edema - green
    4: (0.95, 0.85, 0.10),  # enhancing - yellow
}
LABEL_NAMES = {1: "necrotic/NET", 2: "edema", 4: "enhancing"}


def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    p, g = pred.astype(bool), gt.astype(bool)
    denom = p.sum() + g.sum()
    if denom == 0:
        return 1.0
    return float(2 * np.logical_and(p, g).sum() / denom)


def compute_dice_scores(pred_mask: np.ndarray, gt_mask: np.ndarray) -> dict[str, float]:
    scores = {}
    for label, name in LABEL_NAMES.items():
        scores[name] = dice(pred_mask == label, gt_mask == label)
    scores["whole_tumor"] = dice(pred_mask > 0, gt_mask > 0)
    scores["tumor_core"] = dice(np.isin(pred_mask, [1, 4]), np.isin(gt_mask, [1, 4]))
    return scores


def _overlay_rgb(flair_slice: np.ndarray, mask_slice: np.ndarray) -> np.ndarray:
    norm = flair_slice.astype(np.float32)
    lo, hi = np.percentile(norm, 1), np.percentile(norm, 99)
    norm = np.clip((norm - lo) / max(hi - lo, 1e-6), 0, 1)
    rgb = np.stack([norm] * 3, axis=-1)
    for label, color in LABEL_COLORS.items():
        m = mask_slice == label
        for c in range(3):
            rgb[..., c] = np.where(m, 0.55 * rgb[..., c] + 0.45 * color[c], rgb[..., c])
    return rgb


def render_patient_figure(patient_id: str, flair: np.ndarray, gt: np.ndarray, pred: np.ndarray, slice_idx: int) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), facecolor="#111318")
    titles = ["FLAIR", "Ground truth", "Predicted"]
    panels = [
        np.stack([_norm_gray(flair[:, :, slice_idx])] * 3, axis=-1),
        _overlay_rgb(flair[:, :, slice_idx], gt[:, :, slice_idx]),
        _overlay_rgb(flair[:, :, slice_idx], pred[:, :, slice_idx]),
    ]
    for ax, title, panel in zip(axes, titles, panels):
        ax.imshow(np.rot90(panel))
        ax.set_title(title, color="#e8e8ea", fontsize=11)
        ax.axis("off")
    fig.suptitle(f"{patient_id}  (axial slice {slice_idx})", color="#e8e8ea", fontsize=12)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def _norm_gray(arr: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(arr, 1), np.percentile(arr, 99)
    return np.clip((arr.astype(np.float32) - lo) / max(hi - lo, 1e-6), 0, 1)


def main() -> None:
    output = {"patients": []}

    for patient_id in PATIENT_IDS:
        patient_dir = RAW_ROOT / patient_id
        gt_path = patient_dir / f"{patient_id}_seg.nii"
        flair_path = patient_dir / f"{patient_id}_flair.nii"
        pred_path = PRED_DIR / f"{patient_id}_pred_seg.nii.gz"

        if not (gt_path.exists() and flair_path.exists() and pred_path.exists()):
            print(f"skipping {patient_id}, missing file(s)", file=sys.stderr)
            continue

        gt = np.asarray(nib.load(str(gt_path)).dataobj).astype(np.uint8)
        pred = np.asarray(nib.load(str(pred_path)).dataobj).astype(np.uint8)
        flair = np.asarray(nib.load(str(flair_path)).dataobj)

        tumor_per_slice = (gt > 0).sum(axis=(0, 1))
        slice_idx = int(np.argmax(tumor_per_slice))

        scores = compute_dice_scores(pred, gt)
        image_b64 = render_patient_figure(patient_id, flair, gt, pred, slice_idx)

        output["patients"].append(
            {"patient_id": patient_id, "slice_idx": slice_idx, "dice": scores, "image_b64": image_b64}
        )
        print(f"{patient_id}: whole_tumor dice={scores['whole_tumor']:.3f}  slice={slice_idx}")

    out_path = REPO_ROOT / ".scratch" / "seg_viz_data.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(output))
    print(f"\nWrote {out_path} ({len(output['patients'])} patients)")


if __name__ == "__main__":
    main()
