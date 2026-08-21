"""Run the MONAI brats_mri_segmentation bundle on one BraTS patient folder.

Model is loaded via the bundle's own config (monai.bundle.ConfigParser +
network_def), not manually instantiated, per the MONAI bundle inference
pattern: https://docs.monai.io/projects/model-zoo (brats_mri_segmentation).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from monai.bundle import ConfigParser
from monai.inferers import SlidingWindowInferer
from monai.transforms import (
    Compose,
    ConcatItemsd,
    EnsureChannelFirstd,
    EnsureTyped,
    LoadImaged,
    NormalizeIntensityd,
)

from src.segmentation.download_bundle import DEFAULT_BUNDLE_DIR, DEFAULT_BUNDLE_NAME
from src.segmentation.labels import multilabel_to_brats

# Channel order fed to the network. Verified against the downloaded bundle's
# configs/metadata.json (network_data_format.inputs.image.channel_def):
# {0: "T1c", 1: "T1", 2: "T2", 3: "FLAIR"}. ConcatItemsd concatenates in the
# order these keys are listed, so this order is load-bearing.
MODALITIES = ["t1ce", "t1", "t2", "flair"]

# BraTS2020 volumes are pre-registered to a common 240x240x155, 1mm-isotropic
# grid, so orientation/spacing resampling is intentionally skipped here to
# guarantee the output mask shape matches the input exactly. If feeding
# non-standard-grid data, add Orientationd/Spacingd + an Invertd postprocess
# step to map the prediction back to native space.


def _find_modality_files(patient_dir: Path) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for mod in MODALITIES:
        candidates = sorted(patient_dir.glob(f"*_{mod}.nii*"))
        if not candidates:
            raise FileNotFoundError(f"missing modality '{mod}' in {patient_dir}")
        files[mod] = candidates[0]
    return files


def _build_preprocessing() -> Compose:
    return Compose(
        [
            LoadImaged(keys=MODALITIES, image_only=True),
            EnsureChannelFirstd(keys=MODALITIES),
            EnsureTyped(keys=MODALITIES, dtype=torch.float32),
            NormalizeIntensityd(keys=MODALITIES, nonzero=True, channel_wise=True),
            ConcatItemsd(keys=MODALITIES, name="image", dim=0),
        ]
    )


def _load_model(bundle_root: Path, device: torch.device) -> torch.nn.Module:
    config_path = bundle_root / "configs" / "inference.json"
    weights_path = bundle_root / "models" / "model.pt"

    parser = ConfigParser()
    parser.read_config(str(config_path))
    network = parser.get_parsed_content("network_def")

    state_dict = torch.load(weights_path, map_location=device)
    network.load_state_dict(state_dict)
    network.to(device)
    network.eval()
    return network


def _postprocess(logits: torch.Tensor) -> np.ndarray:
    probs = torch.sigmoid(logits)
    binary = (probs > 0.5).cpu().numpy().astype(np.uint8)
    return multilabel_to_brats(binary[0])  # drop batch dim: (1,3,*sp) -> (3,*sp) -> (*sp)


def run_segmentation(
    patient_dir: Path,
    bundle_root: Path | None = None,
    device: str = "cpu",
    model: torch.nn.Module | None = None,
    roi_size: tuple[int, int, int] = (128, 128, 128),
    sw_batch_size: int = 1,
    overlap: float = 0.5,
) -> np.ndarray:
    """Load the 4 BraTS modalities from patient_dir, run bundle inference,
    and return a voxel-wise class prediction (values 0/1/2/4) with the same
    spatial shape as the input volumes.

    Pass `model` to inject an already-loaded network (e.g. in tests) and
    skip the bundle lookup.
    """
    patient_dir = Path(patient_dir)
    files = _find_modality_files(patient_dir)
    data = {mod: str(path) for mod, path in files.items()}

    processed = _build_preprocessing()(data)
    image = processed["image"].unsqueeze(0)  # (1, 4, H, W, D)

    torch_device = torch.device(device)
    image = image.to(torch_device)

    if model is None:
        bundle_root = bundle_root or (DEFAULT_BUNDLE_DIR / DEFAULT_BUNDLE_NAME)
        model = _load_model(Path(bundle_root), torch_device)
    model = model.to(torch_device)
    model.eval()

    inferer = SlidingWindowInferer(roi_size=roi_size, sw_batch_size=sw_batch_size, overlap=overlap)
    with torch.no_grad():
        logits = inferer(image, model)

    return _postprocess(logits)


def save_mask(mask: np.ndarray, reference_image_path: Path, output_path: Path) -> None:
    """Save a label map as .nii.gz, reusing affine/header from a reference input modality."""
    import nibabel as nib

    ref = nib.load(str(reference_image_path))
    out_img = nib.Nifti1Image(mask.astype(np.uint8), affine=ref.affine, header=ref.header)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(out_img, str(output_path))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BraTS MRI segmentation on one patient folder")
    parser.add_argument("patient_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bundle-root", type=Path, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    mask = run_segmentation(args.patient_dir, bundle_root=args.bundle_root, device=args.device)
    ref_path = _find_modality_files(args.patient_dir)["flair"]
    save_mask(mask, ref_path, args.output)
    print(f"Saved segmentation mask to {args.output}")


if __name__ == "__main__":
    main()
