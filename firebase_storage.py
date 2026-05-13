import os
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

_bucket = None
_initialized = False


def _get_bucket():
    global _bucket, _initialized
    if _initialized:
        return _bucket
    _initialized = True

    sa_path = os.getenv("FIREBASE_SERVICE_ACCOUNT")
    bucket_name = os.getenv("FIREBASE_STORAGE_BUCKET")

    if not sa_path or not bucket_name:
        logger.warning("Firebase not configured (FIREBASE_SERVICE_ACCOUNT or FIREBASE_STORAGE_BUCKET missing) — storage sync disabled")
        return None

    try:
        import firebase_admin
        from firebase_admin import credentials, storage

        if not firebase_admin._apps:
            cred = credentials.Certificate(sa_path)
            firebase_admin.initialize_app(cred, {"storageBucket": bucket_name})

        _bucket = storage.bucket()
        logger.info("Firebase Storage connected: gs://%s", bucket_name)
    except Exception as e:
        logger.error("Firebase init failed: %s", e)

    return _bucket


def upload_file(local_path: str, remote_path: str) -> bool:
    bucket = _get_bucket()
    if not bucket:
        return False
    try:
        blob = bucket.blob(remote_path)
        blob.upload_from_filename(local_path)
        logger.info("Uploaded %s → gs://%s/%s", local_path, bucket.name, remote_path)
        return True
    except Exception as e:
        logger.error("Upload failed (%s): %s", remote_path, e)
        return False


def download_file(remote_path: str, local_path: str) -> bool:
    bucket = _get_bucket()
    if not bucket:
        return False
    try:
        Path(local_path).parent.mkdir(parents=True, exist_ok=True)
        blob = bucket.blob(remote_path)
        if not blob.exists():
            logger.warning("Remote file not found: gs://%s/%s", bucket.name, remote_path)
            return False
        blob.download_to_filename(local_path)
        logger.info("Downloaded gs://%s/%s → %s", bucket.name, remote_path, local_path)
        return True
    except Exception as e:
        logger.error("Download failed (%s): %s", remote_path, e)
        return False


def file_exists(remote_path: str) -> bool:
    bucket = _get_bucket()
    if not bucket:
        return False
    try:
        return bucket.blob(remote_path).exists()
    except Exception as e:
        logger.error("Exists check failed (%s): %s", remote_path, e)
        return False
