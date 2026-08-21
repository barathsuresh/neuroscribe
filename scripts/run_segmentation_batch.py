"""Run real MONAI segmentation inference over a range of BraTS2020 patients
and save predicted masks. Skips patients that already have a predicted mask
(safe to re-run / resume).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from tqdm import tqdm

from src.config import REPO_ROOT
from src.segmentation.download_bundle import DEFAULT_BUNDLE_DIR, DEFAULT_BUNDLE_NAME
from src.segmentation.inference import _find_modality_files, _load_model, run_segmentation, save_mask

RAW_ROOT = REPO_ROOT / "data" / "raw" / "brats2020" / "BraTS2020_TrainingData" / "MICCAI_BraTS2020_TrainingData"
OUTPUT_DIR = REPO_ROOT / "data" / "processed" / "predicted_masks"
BUNDLE_ROOT = DEFAULT_BUNDLE_DIR / DEFAULT_BUNDLE_NAME


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch-run segmentation inference over a patient range")
    parser.add_argument("--start", type=int, required=True, help="first patient number, inclusive (e.g. 6)")
    parser.add_argument("--end", type=int, required=True, help="last patient number, inclusive (e.g. 200)")
    parser.add_argument("--device", default=None, help="cuda|mps|cpu, default: auto-detect")
    parser.add_argument("--force", action="store_true", help="re-run patients that already have a predicted mask")
    args = parser.parse_args()

    device = args.device or pick_device()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not (BUNDLE_ROOT / "models" / "model.pt").exists():
        raise SystemExit("Bundle not found — run: python -m src.segmentation.download_bundle")

    print(f"Device: {device}")
    print("Loading model...")
    model = _load_model(BUNDLE_ROOT, torch.device(device))

    patient_ids = [f"BraTS20_Training_{i:03d}" for i in range(args.start, args.end + 1)]

    done, skipped, failed = 0, 0, 0
    times: list[float] = []

    pbar = tqdm(patient_ids, desc="segmentation", unit="patient")
    for patient_id in pbar:
        pbar.set_postfix_str(patient_id)
        out_path = OUTPUT_DIR / f"{patient_id}_pred_seg.nii.gz"
        patient_dir = RAW_ROOT / patient_id

        if out_path.exists() and not args.force:
            skipped += 1
            continue
        if not patient_dir.exists():
            tqdm.write(f"[{patient_id}] SKIPPED — no raw patient directory")
            failed += 1
            continue

        t0 = time.time()
        try:
            mask = run_segmentation(patient_dir, model=model, device=device)
            ref_path = _find_modality_files(patient_dir)["flair"]
            save_mask(mask, ref_path, out_path)
        except Exception as e:  # noqa: BLE001 — batch script, log and continue
            tqdm.write(f"[{patient_id}] FAILED: {e!r}")
            failed += 1
            continue
        elapsed = time.time() - t0
        times.append(elapsed)
        done += 1

    print("\n=== segmentation batch summary ===")
    print(f"range: {args.start}-{args.end} ({len(patient_ids)} patients)")
    print(f"done: {done}   skipped (already had mask): {skipped}   failed: {failed}")
    if times:
        print(f"per-patient time: min={min(times):.1f}s max={max(times):.1f}s mean={sum(times)/len(times):.1f}s")


if __name__ == "__main__":
    main()
