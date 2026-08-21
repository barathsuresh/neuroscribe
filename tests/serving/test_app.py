"""Tests for src/serving/app.py that don't require a GPU or the LoRA
adapter — /segment and /extract work on any machine (MONAI segmentation
runs fine on CPU/MPS/CUDA); /report, /qa, /analyze correctly 503 with a
clear message when the LLM isn't loaded, which is exercised here rather
than mocked, since it's real behavior on this machine.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.config import REPO_ROOT
from src.serving.app import app

PATIENT_DIR = (
    REPO_ROOT
    / "data"
    / "raw"
    / "brats2020"
    / "BraTS2020_TrainingData"
    / "MICCAI_BraTS2020_TrainingData"
    / "BraTS20_Training_001"
)
_have_real_data = PATIENT_DIR.exists()


@pytest.fixture()
def client():
    with TestClient(app) as c:
        yield c


def test_health_reports_llm_state(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert "llm_loaded" in body
    assert "llm_error" in body


def test_report_returns_503_with_clear_message_when_llm_unavailable(client):
    if client.get("/health").json()["llm_loaded"]:
        pytest.skip("LLM is loaded on this machine — the unavailable-LLM path isn't exercised here")
    r = client.post(
        "/report",
        json={
            "features": {
                "patient_id": "P1",
                "necrotic_core_volume_cm3": 1.0,
                "edema_volume_cm3": 1.0,
                "enhancing_tumor_volume_cm3": 1.0,
                "whole_tumor_volume_cm3": 3.0,
                "tumor_core_volume_cm3": 2.0,
                "enhancing_ratio": 0.33,
                "centroid_voxel": [1.0, 1.0, 1.0],
                "hemisphere": "left",
                "lobe": "frontal",
            },
            "style": "concise_clinical_note",
        },
    )
    assert r.status_code == 503
    assert "not available" in r.json()["detail"].lower()


def test_report_validates_style_before_checking_llm(client):
    r = client.post(
        "/report",
        json={
            "features": {
                "patient_id": "P1",
                "necrotic_core_volume_cm3": 1.0,
                "edema_volume_cm3": 1.0,
                "enhancing_tumor_volume_cm3": 1.0,
                "whole_tumor_volume_cm3": 3.0,
                "tumor_core_volume_cm3": 2.0,
                "enhancing_ratio": 0.33,
                "centroid_voxel": [1.0, 1.0, 1.0],
                "hemisphere": "left",
                "lobe": "frontal",
            },
            "style": "not_a_real_style",
        },
    )
    assert r.status_code == 422
    assert "style must be one of" in r.json()["detail"]


def test_extract_rejects_non_nifti_upload(client):
    r = client.post(
        "/extract",
        data={"patient_id": "P1"},
        files={"mask_file": ("not_nifti.txt", b"hello", "text/plain")},
    )
    assert r.status_code == 400
    assert "must be a .nii" in r.json()["detail"]


def test_segment_rejects_missing_modality(client):
    fake = ("t1.nii", b"fake bytes", "application/octet-stream")
    r = client.post(
        "/segment",
        data={"patient_id": "P1"},
        files={"t1": fake, "t1ce": fake, "t2": fake},  # flair missing
    )
    assert r.status_code == 422  # FastAPI's own required-field validation


@pytest.mark.skipif(not _have_real_data, reason="BraTS2020 raw data not present on this machine")
def test_segment_then_extract_end_to_end_with_real_mri(client, tmp_path):
    """Real integration test: actual MRI -> actual MONAI inference -> actual
    predicted mask -> actual extracted features. No mocking.
    """
    modality_files = {
        mod: PATIENT_DIR / f"BraTS20_Training_001_{mod}.nii" for mod in ("t1", "t1ce", "t2", "flair")
    }
    assert all(p.exists() for p in modality_files.values()), "expected real BraTS20_Training_001 files"

    files = {
        mod: (f"{mod}.nii", path.open("rb"), "application/octet-stream")
        for mod, path in modality_files.items()
    }
    r = client.post("/segment", data={"patient_id": "BraTS20_Training_001"}, files=files)
    assert r.status_code == 200
    body = r.json()
    assert body["mask_shape"] == [240, 240, 155]
    assert set(body["mask_summary"].keys()) == {"0", "1", "2", "4"}
    assert body["mask_summary"]["1"] + body["mask_summary"]["2"] + body["mask_summary"]["4"] > 0

    mask_path = Path(body["mask_path"])
    assert mask_path.exists()

    r2 = client.post(
        "/extract",
        data={"patient_id": "BraTS20_Training_001"},
        files={"mask_file": ("mask.nii.gz", mask_path.open("rb"), "application/octet-stream")},
    )
    assert r2.status_code == 200
    features = r2.json()["features"]
    assert features["whole_tumor_volume_cm3"] > 0
    assert features["hemisphere"] in ("left", "right")
