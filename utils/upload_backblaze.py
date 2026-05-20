import os
import zipfile
from pathlib import Path

import boto3
from dotenv import load_dotenv

load_dotenv()

_B2_KEY_ID = os.getenv("B2_KEY_ID")
_B2_APPLICATION_KEY = os.getenv("B2_APPLICATION_KEY")
_B2_BUCKET_NAME = os.getenv("B2_BUCKET_NAME")
_B2_REGION = os.getenv("B2_REGION")
_B2_ENDPOINT_URL = f"https://s3.{_B2_REGION}.backblazeb2.com"
_B2_PREFIX = os.getenv("B2_KEY_PREFIX", "drs-results")


def _get_s3_client():
    return boto3.client(
        "s3",
        endpoint_url=_B2_ENDPOINT_URL,
        aws_access_key_id=_B2_KEY_ID,
        aws_secret_access_key=_B2_APPLICATION_KEY,
        region_name=_B2_REGION,
    )


def _zip_directory(source_dir: str, zip_path: str) -> str:
    source = Path(source_dir)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for file in source.rglob("*"):
            if file.is_file():
                zf.write(file, file.relative_to(source.parent))
    return zip_path


def upload_uuid_dir(uuid_dir: str) -> str:
    """
    Zip the UUID results directory and upload it to Backblaze B2.

    Args:
        uuid_dir: Absolute path to the UUID directory (e.g. .../balltracking/{uuid})

    Returns:
        The B2 object key the zip was uploaded to.
    """
    missing = [v for v in ("B2_KEY_ID", "B2_APPLICATION_KEY", "B2_BUCKET_NAME", "B2_REGION") if not os.getenv(v)]
    if missing:
        raise EnvironmentError(f"[B2] Missing required environment variables: {', '.join(missing)}")

    uuid_name = Path(uuid_dir).name
    zip_path = uuid_dir.rstrip("/\\") + ".zip"
    object_key = f"{_B2_PREFIX}/{uuid_name}.zip"

    _zip_directory(uuid_dir, zip_path)
    print(f"[B2] Uploading {zip_path} → {object_key}")

    s3 = _get_s3_client()
    s3.upload_file(
        Filename=zip_path,
        Bucket=_B2_BUCKET_NAME,
        Key=object_key,
        ExtraArgs={"ContentType": "application/zip"},
    )

    os.remove(zip_path)
    print(f"[B2] Upload complete: {object_key}")
    return object_key
