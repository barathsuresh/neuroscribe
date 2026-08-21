"""Permanently delete the model artifact S3 bucket and everything in it.

Destructive, irreversible. Only run this when you're done with SageMaker
deployment and no longer need the uploaded model.tar.gz (re-uploading means
rebuilding the tarball from models/merged_model/ and paying the upload time
again).
"""

from __future__ import annotations

import argparse
import sys

import boto3
from botocore.exceptions import ClientError


def delete_bucket(bucket: str) -> None:
    s3 = boto3.client("s3")

    try:
        s3.head_bucket(Bucket=bucket)
    except ClientError as e:
        raise SystemExit(f"Bucket '{bucket}' not accessible: {e}") from e

    paginator = s3.get_paginator("list_objects_v2")
    objects = [
        {"Key": obj["Key"]}
        for page in paginator.paginate(Bucket=bucket)
        for obj in page.get("Contents", [])
    ]

    if objects:
        print(f"Deleting {len(objects)} object(s) from s3://{bucket}...")
        # S3 batch delete caps at 1000 keys per call.
        for i in range(0, len(objects), 1000):
            s3.delete_objects(Bucket=bucket, Delete={"Objects": objects[i : i + 1000]})

    print(f"Deleting bucket s3://{bucket}...")
    s3.delete_bucket(Bucket=bucket)
    print("Done.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Permanently delete an S3 bucket and its contents")
    parser.add_argument("--bucket", required=True, help="bucket name to delete")
    args = parser.parse_args()

    delete_bucket(args.bucket)


if __name__ == "__main__":
    main()
