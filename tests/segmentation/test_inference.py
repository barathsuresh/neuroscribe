import nibabel as nib
import numpy as np
import pytest
import torch
from torch import nn

from src.segmentation.inference import MODALITIES, run_segmentation


class _DummyNet(nn.Module):
    """1x1x1 conv standing in for the bundle's SegResNet: 4 in-channels -> 3 out-channels."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv3d(4, 3, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


def _write_dummy_patient(tmp_path, patient_id: str, shape=(16, 16, 16)):
    patient_dir = tmp_path / patient_id
    patient_dir.mkdir()
    affine = np.eye(4)
    for mod in MODALITIES:
        data = np.random.rand(*shape).astype(np.float32)
        img = nib.Nifti1Image(data, affine)
        nib.save(img, patient_dir / f"{patient_id}_{mod}.nii.gz")
    return patient_dir


def test_run_segmentation_shape_and_labels(tmp_path):
    shape = (16, 16, 16)
    patient_dir = _write_dummy_patient(tmp_path, "BraTS20_Training_999", shape=shape)

    mask = run_segmentation(
        patient_dir,
        model=_DummyNet(),
        roi_size=shape,
        sw_batch_size=1,
        device="cpu",
    )

    assert mask.shape == shape
    assert mask.dtype == np.uint8
    assert set(np.unique(mask)).issubset({0, 1, 2, 4})


def test_run_segmentation_missing_modality_raises(tmp_path):
    patient_dir = tmp_path / "BraTS20_Training_000"
    patient_dir.mkdir()
    (patient_dir / "BraTS20_Training_000_flair.nii.gz").touch()

    with pytest.raises(FileNotFoundError):
        run_segmentation(patient_dir, model=_DummyNet())
