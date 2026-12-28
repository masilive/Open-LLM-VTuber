import hashlib
import os
import shutil
import tarfile
import tempfile
from pathlib import Path

import requests
from loguru import logger
from tqdm import tqdm

# (connect, read) timeout in seconds for model downloads
DOWNLOAD_TIMEOUT = (10, 60)
ARCHIVE_SUFFIX = ".tar.bz2"


def download_and_extract(url: str, output_dir: str, sha256: str | None = None) -> Path:
    """
    Download a file from a URL and extract it if it is a tar.bz2 archive.

    The download and the extraction are staged, so an interrupted run leaves
    nothing behind that would be mistaken for a complete model.

    Args:
        url (str): The URL to download the file from.
        output_dir (str): The directory to save the downloaded file.
        sha256 (str | None): Expected SHA-256 of the download, if known.

    Returns:
        Path: Path to the extracted directory if it's a tar.bz2 file,
             otherwise Path to the downloaded file.

    Raises:
        requests.RequestException: If the download fails.
        ValueError: If the download is incomplete or the content is not what
            was expected.
        tarfile.TarError: If the archive is corrupt or unsafe.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    # Get the file name from the URL
    file_name = url.split("/")[-1]
    file_path = output / file_name

    # Extract the root directory name from the filename (removing .tar.bz2)
    extracted_dir_path = output / file_name.replace(ARCHIVE_SUFFIX, "")

    # Check if the extracted directory already exists
    if extracted_dir_path.exists():
        logger.info(
            f"✅ The directory {extracted_dir_path} already exists. I would assume that the model is already downloaded and we are ready to go. Skipping download and extraction."
        )
        return extracted_dir_path

    _download(url, file_path, sha256)

    if not file_name.endswith(ARCHIVE_SUFFIX):
        logger.warning("The downloaded file is not a tar.bz2 archive.")
        return file_path

    logger.info(f"Extracting {file_name}...")
    try:
        _extract_archive(file_path, output, extracted_dir_path.name)
    finally:
        # A bad archive must not be picked up again; a good one is now unpacked.
        os.remove(file_path)
        logger.debug(f"Deleted the compressed file: {file_name}")
    logger.info("Extraction completed.")
    return extracted_dir_path


def _download(url: str, file_path: Path, sha256: str | None) -> None:
    """Stream ``url`` to ``file_path``, publishing it only once it is complete."""
    partial_path = file_path.with_name(file_path.name + ".part")
    logger.info(f"🏃‍♂️Downloading {url} to {file_path}...")
    digest = hashlib.sha256()
    received = 0
    try:
        with requests.get(url, stream=True, timeout=DOWNLOAD_TIMEOUT) as response:
            response.raise_for_status()  # Raise an error for bad status codes
            total_size = int(response.headers.get("content-length", 0))
            # With a content encoding the length describes the compressed bytes.
            encoded = bool(response.headers.get("content-encoding"))
            logger.debug(f"Total file size: {total_size / 1024 / 1024:.2f} MB")

            with (
                open(partial_path, "wb") as f,
                tqdm(
                    desc=file_path.name,
                    total=total_size,
                    unit="iB",
                    unit_scale=True,
                    unit_divisor=1024,
                ) as pbar,
            ):
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
                    digest.update(chunk)
                    received += len(chunk)
                    pbar.update(len(chunk))

        if total_size and not encoded and received != total_size:
            raise ValueError(
                f"Incomplete download: got {received} of {total_size} bytes"
            )
        if sha256 and digest.hexdigest() != sha256.lower():
            raise ValueError(f"Checksum mismatch for {file_path.name}")
        os.replace(partial_path, file_path)
    finally:
        partial_path.unlink(missing_ok=True)
    logger.info(f"Downloaded {file_path.name} successfully.")


def _extract_archive(archive_path: Path, output: Path, root_name: str) -> None:
    """Unpack into a staging directory, then move the result into ``output``."""
    staging = Path(tempfile.mkdtemp(prefix=".extract-", dir=output))
    try:
        with tarfile.open(archive_path, "r:bz2") as tar:
            _extract_safely(tar, staging)
        entries = list(staging.iterdir())
        if root_name not in [entry.name for entry in entries]:
            raise ValueError(f"Archive does not contain the folder '{root_name}'")
        conflicts = [entry.name for entry in entries if (output / entry.name).exists()]
        if conflicts:
            raise ValueError(f"Refusing to overwrite existing files: {conflicts}")
        for entry in entries:
            os.replace(entry, output / entry.name)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _extract_safely(tar: tarfile.TarFile, destination: Path) -> None:
    """Extract a tar archive without letting members escape ``destination``."""
    if hasattr(tarfile, "data_filter"):
        tar.extractall(path=destination, filter="data")
        return

    # Python releases without extraction filters: allow only plain files and
    # directories that stay inside the destination.
    root = destination.resolve()
    for member in tar.getmembers():
        target = (root / member.name).resolve()
        if not (member.isfile() or member.isdir()) or not target.is_relative_to(root):
            raise tarfile.TarError(f"Unsafe member in archive: {member.name}")
    tar.extractall(path=destination)


def check_and_extract_local_file(url: str, output_dir: str) -> Path | None:
    """
    Check if a local file exists and extract it if it is a tar.bz2 archive.

    Args:
        url (str): The URL of the file.
        output_dir (str): The directory to save the extracted files.

    Returns:
        Path | None: Path to the extracted directory if it's a tar.bz2 file,
            otherwise None.
    """
    # Get the file name from the URL
    file_name = url.split("/")[-1]
    compressed_path = Path(output_dir) / file_name

    # Check if the compressed file exists and is a tar.bz2 archive
    extracted_dir = Path(output_dir) / file_name.replace(ARCHIVE_SUFFIX, "")

    if extracted_dir.exists():
        logger.info(
            f"✅ Extracted directory exists: {extracted_dir}, no operation needed."
        )
        return extracted_dir

    if compressed_path.exists() and file_name.endswith(ARCHIVE_SUFFIX):
        logger.info(f"🔍 Found local archive file: {compressed_path}")

        try:
            logger.info("⏳ Extracting archive file...")
            _extract_archive(compressed_path, Path(output_dir), extracted_dir.name)
            logger.success(f"Extracted archive to the path: {extracted_dir}")
            os.remove(compressed_path)  # Remove the compressed file
            return extracted_dir
        except Exception as e:
            logger.error(f"Fail to extract file: {str(e)}")
            return None

    logger.warning(f"Local file not found or not a tar.bz2 archive: {compressed_path}")
    return None
