import json

import numpy as np
import pytest

from src.extraction.extract import extract_features, save_features


def test_volume_math_with_known_voxel_counts():
    shape = (10, 10, 10)
    mask = np.zeros(shape, dtype=np.uint8)

    # exact, non-overlapping voxel counts per label
    mask.flat[0:40] = 1  # necrotic
    mask.flat[40:65] = 2  # edema
    mask.flat[65:75] = 4  # enhancing

    affine = np.diag([2.0, 2.0, 2.0, 1.0])  # 2mm isotropic -> 8mm3/voxel = 0.008 cm3

    features = extract_features(mask, affine, patient_id="TEST_001")

    assert features.necrotic_core_volume_cm3 == pytest.approx(40 * 0.008)
    assert features.edema_volume_cm3 == pytest.approx(25 * 0.008)
    assert features.enhancing_tumor_volume_cm3 == pytest.approx(10 * 0.008)
    assert features.whole_tumor_volume_cm3 == pytest.approx(75 * 0.008)
    assert features.tumor_core_volume_cm3 == pytest.approx(50 * 0.008)
    assert features.enhancing_ratio == pytest.approx((10 * 0.008) / (75 * 0.008))


def test_volume_math_with_unit_affine():
    shape = (5, 5, 5)
    mask = np.zeros(shape, dtype=np.uint8)
    mask.flat[0:10] = 1  # necrotic, 1mm3/voxel -> 0.01 cm3 each

    features = extract_features(mask, np.eye(4), patient_id="TEST_002")

    assert features.necrotic_core_volume_cm3 == pytest.approx(10 * 0.001)
    assert features.edema_volume_cm3 == 0.0
    assert features.enhancing_tumor_volume_cm3 == 0.0
    assert features.enhancing_ratio == 0.0


def test_hemisphere_from_centroid():
    shape = (30, 30, 30)

    right_mask = np.zeros(shape, dtype=np.uint8)
    right_mask[25, 15, 15] = 4
    right_features = extract_features(right_mask, np.eye(4), patient_id="RIGHT")
    assert right_features.hemisphere == "right"

    left_mask = np.zeros(shape, dtype=np.uint8)
    left_mask[5, 15, 15] = 4
    left_features = extract_features(left_mask, np.eye(4), patient_id="LEFT")
    assert left_features.hemisphere == "left"


def test_empty_mask_has_zero_volumes_and_fallback_centroid():
    shape = (10, 10, 10)
    mask = np.zeros(shape, dtype=np.uint8)

    features = extract_features(mask, np.eye(4), patient_id="EMPTY")

    assert features.whole_tumor_volume_cm3 == 0.0
    assert features.enhancing_ratio == 0.0
    assert features.centroid_voxel == (5.0, 5.0, 5.0)


def test_save_features_writes_json(tmp_path):
    shape = (5, 5, 5)
    mask = np.zeros(shape, dtype=np.uint8)
    mask.flat[0:5] = 1

    features = extract_features(mask, np.eye(4), patient_id="SAVE_TEST")
    out_path = save_features(features, output_dir=tmp_path)

    assert out_path == tmp_path / "SAVE_TEST.json"
    saved = json.loads(out_path.read_text())
    assert saved["patient_id"] == "SAVE_TEST"
    assert saved["necrotic_core_volume_cm3"] == pytest.approx(5 * 0.001)
