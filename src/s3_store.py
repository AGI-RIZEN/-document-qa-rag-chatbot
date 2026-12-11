"""Stores and retrieves source documents through AWS S3.

If no S3 bucket/credentials are configured (e.g. for local development or
a demo), calls transparently fall back to a local directory so the rest of
the pipeline works unchanged.
"""
import os
import shutil
from pathlib import Path
from typing import List

BASE_DIR = Path(__file__).resolve().parent.parent
LOCAL_FALLBACK_DIR = BASE_DIR / "documents"

S3_BUCKET = os.getenv("S3_BUCKET")


def _s3_client():
    import boto3  # imported lazily so boto3 isn't required for the local fallback path

    return boto3.client("s3")


def upload_document(local_path: Path, key: str | None = None) -> str:
    """Uploads a document to S3 (or copies it into the local fallback dir)."""
    key = key or local_path.name
    if S3_BUCKET:
        _s3_client().upload_file(str(local_path), S3_BUCKET, key)
        return f"s3://{S3_BUCKET}/{key}"

    LOCAL_FALLBACK_DIR.mkdir(parents=True, exist_ok=True)
    dest = LOCAL_FALLBACK_DIR / key
    if Path(local_path).resolve() != dest.resolve():
        shutil.copy(local_path, dest)
    return str(dest)


def download_document(key: str, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / key
    if S3_BUCKET:
        _s3_client().download_file(S3_BUCKET, key, str(dest_path))
        return dest_path

    shutil.copy(LOCAL_FALLBACK_DIR / key, dest_path)
    return dest_path


def list_documents() -> List[str]:
    if S3_BUCKET:
        resp = _s3_client().list_objects_v2(Bucket=S3_BUCKET)
        return [obj["Key"] for obj in resp.get("Contents", [])]

    LOCAL_FALLBACK_DIR.mkdir(parents=True, exist_ok=True)
    return [p.name for p in LOCAL_FALLBACK_DIR.glob("*.txt")]
