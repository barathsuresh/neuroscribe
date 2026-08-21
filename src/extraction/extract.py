"""Extract structured tumor features from a BraTS segmentation mask."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import center_of_mass

from src.config import REPO_ROOT
from src.extraction.schema import Lobe, TumorFeatures

NECROTIC, EDEMA, ENHANCING = 1, 2, 4

DEFAULT_OUTPUT_DIR = REPO_ROOT / "data" / "processed" / "features"


def _estimate_lobe(centroid: tuple[float, float, float], shape: tuple[int, ...]) -> Lobe:
    """Coarse, best-effort lobe estimate from normalized centroid position.

    Assumes RAS-oriented volume: axis 1 = posterior(0) -> anterior(1),
    axis 2 = inferior(0) -> superior(1). Not clinically validated.
    """
    if shape[1] == 0 or shape[2] == 0:
        return "unknown"

    y_frac = centroid[1] / shape[1]  # anterior-posterior
    z_frac = centroid[2] / shape[2]  # inferior-superior

    if y_frac >= 0.6:
        return "frontal"
    if y_frac <= 0.35:
        return "occipital" if z_frac <= 0.55 else "parietal"
    return "temporal" if z_frac <= 0.45 else "parietal"


def extract_features(mask: np.ndarray, nifti_affine: np.ndarray, patient_id: str) -> TumorFeatures:
    """Convert a voxel-wise BraTS label mask (0/1/2/4) into structured TumorFeatures.

    Volumes are computed from voxel counts using the true voxel volume derived
    from the NIfTI affine (handles anisotropic/non-unit spacing correctly).
    """
    necrotic_voxels = int(np.sum(mask == NECROTIC))
    edema_voxels = int(np.sum(mask == EDEMA))
    enhancing_voxels = int(np.sum(mask == ENHANCING))

    voxel_volume_mm3 = abs(np.linalg.det(np.asarray(nifti_affine)[:3, :3]))
    voxel_volume_cm3 = voxel_volume_mm3 / 1000.0

    necrotic_volume_cm3 = necrotic_voxels * voxel_volume_cm3
    edema_volume_cm3 = edema_voxels * voxel_volume_cm3
    enhancing_volume_cm3 = enhancing_voxels * voxel_volume_cm3
    whole_tumor_volume_cm3 = necrotic_volume_cm3 + edema_volume_cm3 + enhancing_volume_cm3
    tumor_core_volume_cm3 = necrotic_volume_cm3 + enhancing_volume_cm3
    enhancing_ratio = (
        enhancing_volume_cm3 / whole_tumor_volume_cm3 if whole_tumor_volume_cm3 > 0 else 0.0
    )

    tumor_mask = mask > 0
    if tumor_mask.any():
        centroid = tuple(float(c) for c in center_of_mass(tumor_mask))
    else:
        centroid = tuple(float(s) / 2 for s in mask.shape)

    # Best-effort: BraTS volumes are consistently oriented with axis 0 as
    # left-right, so compare centroid against the volume midline. Right
    # hemisphere = second half of axis 0 (RAS convention: R = +x).
    hemisphere = "right" if centroid[0] >= mask.shape[0] / 2 else "left"
    lobe = _estimate_lobe(centroid, mask.shape)

    return TumorFeatures(
        patient_id=patient_id,
        necrotic_core_volume_cm3=necrotic_volume_cm3,
        edema_volume_cm3=edema_volume_cm3,
        enhancing_tumor_volume_cm3=enhancing_volume_cm3,
        whole_tumor_volume_cm3=whole_tumor_volume_cm3,
        tumor_core_volume_cm3=tumor_core_volume_cm3,
        enhancing_ratio=enhancing_ratio,
        centroid_voxel=centroid,
        hemisphere=hemisphere,
        lobe=lobe,
    )


def save_features(features: TumorFeatures, output_dir: Path = DEFAULT_OUTPUT_DIR) -> Path:
    """Write TumorFeatures as JSON to <output_dir>/<patient_id>.json."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{features.patient_id}.json"
    out_path.write_text(json.dumps(json.loads(features.model_dump_json()), indent=2))
    return out_path


def main() -> None:
    import nibabel as nib

    parser = argparse.ArgumentParser(description="Extract structured features from a segmentation mask")
    parser.add_argument("mask_path", type=Path, help="Path to a segmentation mask .nii/.nii.gz")
    parser.add_argument("--patient-id", required=True)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    img = nib.load(str(args.mask_path))
    mask = np.asarray(img.dataobj)
    features = extract_features(mask, img.affine, args.patient_id)
    out_path = save_features(features, args.output_dir)
    print(f"Saved features to {out_path}")


if __name__ == "__main__":
    main()
