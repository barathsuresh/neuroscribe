"""Re-run feature extraction over patients 1-200 using PREDICTED segmentation
masks instead of ground truth. Diffs predicted vs ground truth (recomputed
fresh from the immutable raw seg.nii every run — never from the mutable
features/ output, which this script itself overwrites) and decides which
patients' existing generated reports are now stale enough to need
regeneration.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from tqdm import tqdm

from src.config import REPO_ROOT
from src.extraction.extract import extract_features, save_features
from src.validation.numeric_check import RATIO_TOLERANCE, VOLUME_ABS_TOLERANCE_CM3, VOLUME_FIELDS, VOLUME_REL_TOLERANCE

RAW_ROOT = REPO_ROOT / "data" / "raw" / "brats2020" / "BraTS2020_TrainingData" / "MICCAI_BraTS2020_TrainingData"
PRED_DIR = REPO_ROOT / "data" / "processed" / "predicted_masks"
FEATURES_DIR = REPO_ROOT / "data" / "processed" / "features"
REPORTS_PATH = REPO_ROOT / "data" / "synthetic" / "raw" / "reports.jsonl"
DIFF_OUTPUT_PATH = REPO_ROOT / "data" / "processed" / "gt_vs_predicted_diff.json"
REGEN_LIST_PATH = REPO_ROOT / "data" / "processed" / "regenerate_patient_ids.txt"
NEW_PATIENT_LIST_PATH = REPO_ROOT / "data" / "processed" / "new_patient_ids.txt"

VOLUME_DELTA_FLAG_PCT = 15.0
# Patients 1-100 were originally extracted+reported from ground-truth masks
# (project history, not inferrable from any file state). Only for these does
# "ground truth vs predicted" tell us whether the *existing* report text is
# now stale. Any patient beyond this range whose report already exists was
# necessarily generated from predicted features already, so no re-diff
# decision applies to it.
ORIGINAL_GT_COHORT_MAX = 100


def existing_report_patient_ids() -> set[str]:
    if not REPORTS_PATH.exists():
        return set()
    with REPORTS_PATH.open() as f:
        return {json.loads(line)["patient_id"] for line in f if line.strip()}


def volume_tolerance(value: float) -> float:
    return max(VOLUME_ABS_TOLERANCE_CM3, VOLUME_REL_TOLERANCE * abs(value))


def load_ground_truth_features(patient_id: str) -> dict | None:
    """Always recomputed from the raw, never-mutated seg.nii — not from
    features/<id>.json, which this script overwrites with predictions.
    """
    seg_path = RAW_ROOT / patient_id / f"{patient_id}_seg.nii"
    if not seg_path.exists():
        return None
    img = nib.load(str(seg_path))
    mask = np.asarray(img.dataobj).astype(np.uint8)
    return json.loads(extract_features(mask, img.affine, patient_id).model_dump_json())


def needs_regeneration(old: dict, new: dict) -> tuple[bool, list[str]]:
    reasons = []
    if old.get("hemisphere") != new.get("hemisphere"):
        reasons.append(f"hemisphere: {old.get('hemisphere')} -> {new.get('hemisphere')}")
    if old.get("lobe") != new.get("lobe"):
        reasons.append(f"lobe: {old.get('lobe')} -> {new.get('lobe')}")
    for f in VOLUME_FIELDS:
        ov, nv = old.get(f), new.get(f)
        if ov is None or nv is None:
            continue
        tol = volume_tolerance(ov)
        if abs(nv - ov) > tol:
            reasons.append(f"{f}: {ov:.2f}->{nv:.2f} (tol {tol:.2f})")
    ro, rn = old.get("enhancing_ratio"), new.get("enhancing_ratio")
    if ro is not None and rn is not None and abs(rn - ro) > RATIO_TOLERANCE:
        reasons.append(f"enhancing_ratio: {ro:.3f}->{rn:.3f}")
    return (len(reasons) > 0, reasons)


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-extract features from predicted masks, with GT diff")
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--end", type=int, required=True)
    args = parser.parse_args()

    patient_ids = [f"BraTS20_Training_{i:03d}" for i in range(args.start, args.end + 1)]
    reported_ids = existing_report_patient_ids()

    diff_records = []
    regenerate_ids: list[str] = []
    new_patient_ids: list[str] = []
    kept_count = 0
    already_predicted_based_count = 0
    missing_pred = []

    for patient_id in tqdm(patient_ids, desc="extract", unit="patient"):
        pred_path = PRED_DIR / f"{patient_id}_pred_seg.nii.gz"
        if not pred_path.exists():
            missing_pred.append(patient_id)
            continue

        pred_img = nib.load(str(pred_path))
        pred_mask = np.asarray(pred_img.dataobj).astype(np.uint8)
        new_features = extract_features(pred_mask, pred_img.affine, patient_id)
        new_dict = json.loads(new_features.model_dump_json())

        patient_num = int(patient_id.rsplit("_", 1)[-1])
        is_original_gt_cohort = patient_num <= ORIGINAL_GT_COHORT_MAX
        has_report = patient_id in reported_ids

        gt_dict = load_ground_truth_features(patient_id)
        if gt_dict is not None:
            gt_wt = gt_dict["whole_tumor_volume_cm3"]
            pred_wt = new_dict["whole_tumor_volume_cm3"]
            delta_pct = ((pred_wt - gt_wt) / gt_wt * 100) if gt_wt > 0 else float("inf")
            volume_flagged = abs(delta_pct) > VOLUME_DELTA_FLAG_PCT
            regen, reasons = needs_regeneration(gt_dict, new_dict)

            if has_report and is_original_gt_cohort:
                # existing report was GT-based — decide if it's now stale
                if regen:
                    regenerate_ids.append(patient_id)
                else:
                    kept_count += 1
            elif has_report:
                # existing report was already predicted-based (from a prior
                # stray run) — nothing to compare against, already consistent
                already_predicted_based_count += 1
            else:
                new_patient_ids.append(patient_id)

            diff_records.append(
                {
                    "patient_id": patient_id,
                    "gt_whole_tumor_volume_cm3": gt_wt,
                    "predicted_whole_tumor_volume_cm3": pred_wt,
                    "whole_tumor_delta_pct": round(delta_pct, 2),
                    "volume_delta_flagged_gt15pct": volume_flagged,
                    "has_report": has_report,
                    "original_gt_cohort": is_original_gt_cohort,
                    "regeneration_applicable": has_report and is_original_gt_cohort,
                    "needs_regeneration": regen if (has_report and is_original_gt_cohort) else False,
                    "regeneration_reasons": reasons if (has_report and is_original_gt_cohort) else [],
                }
            )
        elif not has_report:
            new_patient_ids.append(patient_id)
        else:
            already_predicted_based_count += 1

        save_features(new_features, output_dir=FEATURES_DIR)

    if diff_records:
        print(f"\n{'patient_id':<24}{'gt cm3':>10}{'pred cm3':>10}{'delta %':>10}  flag")
        for r in sorted(diff_records, key=lambda x: -abs(x["whole_tumor_delta_pct"])):
            flag = "⚠ >15%" if r["volume_delta_flagged_gt15pct"] else ""
            print(
                f"{r['patient_id']:<24}{r['gt_whole_tumor_volume_cm3']:>10.2f}"
                f"{r['predicted_whole_tumor_volume_cm3']:>10.2f}{r['whole_tumor_delta_pct']:>+9.1f}%  {flag}"
            )

    DIFF_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    DIFF_OUTPUT_PATH.write_text(json.dumps(diff_records, indent=2))
    REGEN_LIST_PATH.write_text("\n".join(regenerate_ids) + ("\n" if regenerate_ids else ""))
    NEW_PATIENT_LIST_PATH.write_text("\n".join(new_patient_ids) + ("\n" if new_patient_ids else ""))

    n_flagged_volume = sum(1 for r in diff_records if r["volume_delta_flagged_gt15pct"])
    n_regen_applicable = sum(1 for r in diff_records if r["regeneration_applicable"])
    processed = len(patient_ids) - len(missing_pred)
    print("\n=== re-extraction summary ===")
    print(f"patients processed: {processed} / requested {len(patient_ids)}")
    print(f"missing predicted mask (skipped): {len(missing_pred)}" + (f" -> {missing_pred}" if missing_pred else ""))
    print(f"ground-truth diffed (seg.nii available): {len(diff_records)}")
    print(f"  volume delta >15%: {n_flagged_volume}")
    print(f"  original GT-based cohort (<={ORIGINAL_GT_COHORT_MAX}) with an existing report: {n_regen_applicable}")
    print(f"    needs_regeneration: {len(regenerate_ids)}")
    print(f"    kept as-is (still within tolerance): {kept_count}")
    print(f"already predicted-based report on file (no comparison needed): {already_predicted_based_count}")
    print(f"new patients (no report yet, need fresh generation): {len(new_patient_ids)}")
    print(f"\nDiff summary saved to {DIFF_OUTPUT_PATH}")
    print(f"Regeneration target list saved to {REGEN_LIST_PATH} ({len(regenerate_ids)} patient ids)")
    print(f"New-patient target list saved to {NEW_PATIENT_LIST_PATH} ({len(new_patient_ids)} patient ids)")


if __name__ == "__main__":
    main()
