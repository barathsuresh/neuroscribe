"""Download the pretrained MONAI brats_mri_segmentation bundle."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from src.config import REPO_ROOT

DEFAULT_BUNDLE_NAME = "brats_mri_segmentation"
DEFAULT_BUNDLE_DIR = REPO_ROOT / "models" / "bundles"


def download_bundle(
    bundle_name: str = DEFAULT_BUNDLE_NAME,
    bundle_dir: Path = DEFAULT_BUNDLE_DIR,
) -> Path:
    """Fetch a MONAI model-zoo bundle into bundle_dir/<bundle_name>/."""
    bundle_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "monai.bundle",
        "download",
        "--name",
        bundle_name,
        "--bundle_dir",
        str(bundle_dir),
    ]
    subprocess.run(cmd, check=True)
    return bundle_dir / bundle_name


def main() -> None:
    parser = argparse.ArgumentParser(description="Download a MONAI segmentation bundle")
    parser.add_argument("--name", default=DEFAULT_BUNDLE_NAME)
    parser.add_argument("--bundle-dir", type=Path, default=DEFAULT_BUNDLE_DIR)
    args = parser.parse_args()

    path = download_bundle(args.name, args.bundle_dir)
    print(f"Bundle downloaded to {path}")


if __name__ == "__main__":
    main()
