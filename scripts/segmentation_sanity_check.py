"""Diagnostic-only sanity check: run the real MONAI bundle on 5 real BraTS2020
patients and compare predicted masks against ground truth. Does not modify
src/extraction/ or any pipeline stage; purely reads and reports.
"""

from __future__ import annotations

import resource
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from src.config import REPO_ROOT
from src.segmentation.download_bundle import DEFAULT_BUNDLE_DIR, DEFAULT_BUNDLE_NAME
from src.segmentation.inference import _load_model, _find_modality_files, run_segmentation, save_mask

PATIENT_IDS = [f"BraTS20_Training_{i:03d}" for i in (1, 2, 3, 4, 5)]
RAW_ROOT = REPO_ROOT / "data" / "raw" / "brats2020" / "BraTS2020_TrainingData" / "MICCAI_BraTS2020_TrainingData"
OUTPUT_DIR = REPO_ROOT / "data" / "processed" / "predicted_masks"
BUNDLE_ROOT = DEFAULT_BUNDLE_DIR / DEFAULT_BUNDLE_NAME

CLASSES = (0, 1, 2, 4)
CLASS_NAMES = {0: "background", 1: "necrotic/NET", 2: "edema", 4: "enhancing"}
NEAR_EMPTY_TUMOR_VOXELS = 100
ANOMALOUS_TIME_MULTIPLIER = 5.0


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes, Linux reports KB
    divisor = 1024 * 1024 if sys.platform == "darwin" else 1024
    return rss / divisor


def voxel_counts(mask: np.ndarray) -> dict[int, int]:
    return {c: int(np.sum(mask == c)) for c in CLASSES}


def main() -> None:
    print(f"Bundle root: {BUNDLE_ROOT}")
    if not (BUNDLE_ROOT / "models" / "model.pt").exists():
        raise SystemExit("Bundle not found — run src/segmentation/download_bundle.py first.")

    device = pick_device()
    print(f"Device: {device}")

    print("Loading model (excluded from per-patient inference timing)...")
    load_start = time.time()
    model = _load_model(BUNDLE_ROOT, torch.device(device))
    print(f"Model load time: {time.time() - load_start:.1f}s")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = []
    warnings: list[str] = []

    for patient_id in PATIENT_IDS:
        patient_dir = RAW_ROOT / patient_id
        seg_path = patient_dir / f"{patient_id}_seg.nii"
        if not patient_dir.exists() or not seg_path.exists():
            warnings.append(f"[{patient_id}] SKIPPED — missing patient dir or ground-truth seg file")
            continue

        print(f"\n=== {patient_id} ===")
        t0 = time.time()
        try:
            pred_mask = run_segmentation(patient_dir, model=model, device=device)
        except Exception as e:  # noqa: BLE001 — diagnostic script, report and continue
            elapsed = time.time() - t0
            warnings.append(f"[{patient_id}] INFERENCE FAILED after {elapsed:.1f}s: {e!r}")
            print(f"  FAILED: {e!r}")
            continue
        elapsed = time.time() - t0
        mem_mb = peak_rss_mb()

        out_path = OUTPUT_DIR / f"{patient_id}_pred_seg.nii.gz"
        ref_path = _find_modality_files(patient_dir)["flair"]
        save_mask(pred_mask, ref_path, out_path)

        gt_img = nib.load(str(seg_path))
        gt_mask = np.asarray(gt_img.dataobj).astype(np.uint8)

        shape_match = pred_mask.shape == gt_mask.shape
        if not shape_match:
            warnings.append(
                f"[{patient_id}] SHAPE MISMATCH: predicted {pred_mask.shape} vs ground truth {gt_mask.shape}"
            )

        pred_counts = voxel_counts(pred_mask)
        gt_counts = voxel_counts(gt_mask)

        pred_tumor_voxels = sum(pred_counts[c] for c in (1, 2, 4))
        gt_tumor_voxels = sum(gt_counts[c] for c in (1, 2, 4))
        if pred_tumor_voxels < NEAR_EMPTY_TUMOR_VOXELS and gt_tumor_voxels > 1000:
            warnings.append(
                f"[{patient_id}] NEAR-EMPTY PREDICTION: {pred_tumor_voxels} tumor voxels predicted "
                f"vs {gt_tumor_voxels} in ground truth"
            )

        for c in (1, 2, 4):
            if gt_counts[c] > 0 and pred_counts[c] == 0:
                warnings.append(
                    f"[{patient_id}] MISSING CLASS: '{CLASS_NAMES[c]}' (label {c}) present in ground "
                    f"truth ({gt_counts[c]} voxels) but completely absent from prediction"
                )

        print(f"  time: {elapsed:.1f}s   peak RSS: {mem_mb:.0f} MB   shape match: {shape_match}")
        print(f"  {'class':<14}{'predicted':>12}{'ground truth':>14}{'% diff':>10}")
        for c in CLASSES:
            p, g = pred_counts[c], gt_counts[c]
            pct_diff = ((p - g) / g * 100) if g > 0 else (float("nan") if p == 0 else float("inf"))
            pct_str = f"{pct_diff:+.1f}%" if pct_diff == pct_diff and pct_diff != float("inf") else "n/a"
            print(f"  {CLASS_NAMES[c]:<14}{p:>12}{g:>14}{pct_str:>10}")

        results.append({"patient_id": patient_id, "time_s": elapsed, "mem_mb": mem_mb, "shape_match": shape_match})

    if results:
        times = [r["time_s"] for r in results]
        mean_time = sum(times) / len(times)
        min_time = min(times)
        for r in results:
            if r["time_s"] > ANOMALOUS_TIME_MULTIPLIER * min_time and len(results) > 1:
                warnings.append(
                    f"[{r['patient_id']}] SLOW: {r['time_s']:.1f}s is >{ANOMALOUS_TIME_MULTIPLIER}x "
                    f"the fastest patient ({min_time:.1f}s)"
                )

    print("\n" + "=" * 60)
    print("WARNINGS" if warnings else "NO WARNINGS")
    print("=" * 60)
    for w in warnings:
        print(f"  ⚠ {w}")

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Patients attempted: {len(PATIENT_IDS)}, succeeded: {len(results)}")
    if results:
        times = [r["time_s"] for r in results]
        mems = [r["mem_mb"] for r in results]
        mean_time = sum(times) / len(times)
        print(f"Per-patient inference time: min={min(times):.1f}s max={max(times):.1f}s mean={mean_time:.1f}s")
        print(f"Peak RSS observed: {max(mems):.0f} MB")
        total_patients_remaining = 369 - 5
        est_seconds = mean_time * total_patients_remaining
        print(
            f"Estimated time for remaining {total_patients_remaining} patients at this rate: "
            f"{est_seconds / 60:.1f} min ({est_seconds / 3600:.2f} hr), device={device}"
        )
        print(f"Estimated time for all 369 patients: {(mean_time * 369) / 3600:.2f} hr, device={device}")


if __name__ == "__main__":
    main()
