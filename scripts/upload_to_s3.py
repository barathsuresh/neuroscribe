"""Upload the merged model directory to S3 as a SageMaker-ready model.tar.gz.

Checks AWS credentials are actually usable before doing anything else —
fails with clear setup instructions rather than a raw boto3 stack trace.
"""

from __future__ import annotations

import argparse
import sys
import tarfile
import tempfile
from pathlib import Path

import boto3
from botocore.exceptions import ClientError, NoCredentialsError

CREDENTIALS_HELP = """\
AWS credentials are not configured (or are invalid).

Set them up one of these ways:
  1. `aws configure` (interactive: access key, secret key, region)
  2. Export env vars: AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_DEFAULT_REGION
  3. An IAM role, if running on an EC2/SageMaker instance that already has one

Verify with: aws sts get-caller-identity
"""


def check_aws_credentials() -> str:
    """Returns the caller's account id if credentials work, else exits with setup help."""
    try:
        identity = boto3.client("sts").get_caller_identity()
    except (NoCredentialsError, ClientError) as e:
        print(CREDENTIALS_HELP, file=sys.stderr)
        raise SystemExit(f"AWS credential check failed: {e}") from e
    return identity["Account"]


def build_model_tarball(model_dir: Path, output_path: Path) -> None:
    """SageMaker's HuggingFace DLC expects model.tar.gz with model files at
    the archive root (not nested in a subdirectory)."""
    if not model_dir.exists() or not any(model_dir.iterdir()):
        raise SystemExit(f"model directory not found or empty: {model_dir}")

    print(f"Building {output_path} from {model_dir}...")
    # compresslevel=1 (fastest), not the tarfile default of 9 (max/slowest):
    # gzip's speed scales with compression level regardless of how
    # compressible the input actually is, and model weights (bf16 floats)
    # barely compress at all — level 9 burns huge CPU time for near-zero
    # size benefit here. SageMaker still needs real gzip (not a bare .tar
    # renamed .tar.gz), so compression can't be skipped, just sped up.
    with tarfile.open(output_path, "w:gz", compresslevel=1) as tar:
        for item in model_dir.iterdir():
            tar.add(item, arcname=item.name)
    size_gb = output_path.stat().st_size / (1024**3)
    print(f"Built tarball: {size_gb:.2f} GB")


def upload_to_s3(local_path: Path, bucket: str, key: str) -> str:
    s3 = boto3.client("s3")
    try:
        s3.head_bucket(Bucket=bucket)
    except ClientError as e:
        raise SystemExit(
            f"Cannot access bucket '{bucket}': {e}\n"
            f"Create it first: aws s3 mb s3://{bucket} --region <your-region>"
        ) from e

    print(f"Uploading to s3://{bucket}/{key} (this can take a while for a ~15GB file)...")
    s3.upload_file(str(local_path), bucket, key, Callback=_ProgressPrinter(local_path.stat().st_size))
    print()
    s3_uri = f"s3://{bucket}/{key}"
    print(f"Uploaded: {s3_uri}")
    return s3_uri


class _ProgressPrinter:
    def __init__(self, total_size: int) -> None:
        self.total_size = total_size
        self.uploaded = 0

    def __call__(self, bytes_amount: int) -> None:
        self.uploaded += bytes_amount
        pct = self.uploaded / self.total_size * 100
        print(f"\r  {pct:.1f}% ({self.uploaded / (1024**3):.2f} / {self.total_size / (1024**3):.2f} GB)", end="")


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload merged model to S3 for SageMaker deployment")
    parser.add_argument("--model-dir", type=Path, required=True, help="local merged model directory")
    parser.add_argument("--bucket", required=True, help="S3 bucket name (must already exist)")
    parser.add_argument("--key", default="neuroscribe/model.tar.gz", help="S3 object key")
    parser.add_argument(
        "--tarball-path", type=Path, default=None, help="where to build model.tar.gz (default: temp dir)"
    )
    args = parser.parse_args()

    account_id = check_aws_credentials()
    print(f"AWS credentials OK (account {account_id})")

    if args.tarball_path:
        tarball_path = args.tarball_path
        build_model_tarball(args.model_dir, tarball_path)
        s3_uri = upload_to_s3(tarball_path, args.bucket, args.key)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            tarball_path = Path(tmp) / "model.tar.gz"
            build_model_tarball(args.model_dir, tarball_path)
            s3_uri = upload_to_s3(tarball_path, args.bucket, args.key)

    print(f"\nSet this as model_artifact_s3_path in infra/terraform/terraform.tfvars:\n  {s3_uri}")


if __name__ == "__main__":
    main()
