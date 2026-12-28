"""Model downloads must never leave something that looks complete but is not."""

import hashlib
import io
import tarfile

import pytest
import requests

from src.open_llm_vtuber.asr import utils

URL = "https://example.invalid/models/model-a.tar.bz2"


def _archive(members: dict[str, bytes], links: dict[str, str] | None = None) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:bz2") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        for name, target in (links or {}).items():
            info = tarfile.TarInfo(name)
            info.type = tarfile.SYMTYPE
            info.linkname = target
            tar.addfile(info)
    return buffer.getvalue()


class _Response:
    def __init__(self, body=b"", headers=None, status=200, fail_midway=False):
        self.body = body
        self.status = status
        self.fail_midway = fail_midway
        self.headers = (
            {"content-length": str(len(body))} if headers is None else headers
        )

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def raise_for_status(self):
        if self.status >= 400:
            raise requests.HTTPError(f"status {self.status}")

    def iter_content(self, chunk_size):
        yield self.body[:10]
        if self.fail_midway:
            raise requests.ConnectionError("connection reset")
        yield self.body[10:]


@pytest.fixture
def server(monkeypatch):
    """Serve one prepared response and record how it was requested."""
    state = {"response": None, "requests": []}

    def get(url, **kwargs):
        state["requests"].append((url, kwargs))
        return state["response"]

    monkeypatch.setattr(utils.requests, "get", get)
    return state


def _files(directory):
    return sorted(
        str(p.relative_to(directory)).replace("\\", "/") for p in directory.rglob("*")
    )


def test_download_extracts_and_removes_the_archive(tmp_path, server):
    body = _archive({"model-a/model.onnx": b"weights"})
    server["response"] = _Response(body)

    result = utils.download_and_extract(
        URL, str(tmp_path), sha256=hashlib.sha256(body).hexdigest().upper()
    )

    assert result == tmp_path / "model-a"
    assert _files(tmp_path) == ["model-a", "model-a/model.onnx"]
    assert server["requests"][0][1]["timeout"] == utils.DOWNLOAD_TIMEOUT
    assert server["requests"][0][1]["stream"] is True


def test_download_is_skipped_when_the_model_exists(tmp_path, server):
    (tmp_path / "model-a").mkdir()

    assert utils.download_and_extract(URL, str(tmp_path)) == tmp_path / "model-a"
    assert server["requests"] == []


def test_non_archive_downloads_are_kept_as_files(tmp_path, server):
    server["response"] = _Response(b"0123456789abc", headers={})

    result = utils.download_and_extract(
        "https://example.invalid/voice.onnx", str(tmp_path)
    )

    assert result.read_bytes() == b"0123456789abc"


@pytest.mark.parametrize(
    "response, error",
    [
        (_Response(b"x" * 20, status=404), requests.HTTPError),
        (_Response(b"x" * 20, fail_midway=True), requests.ConnectionError),
        (_Response(b"x" * 20, headers={"content-length": "99"}), ValueError),
    ],
    ids=["http-error", "interrupted", "truncated"],
)
def test_failed_downloads_leave_nothing_behind(tmp_path, server, response, error):
    server["response"] = response

    with pytest.raises(error):
        utils.download_and_extract(URL, str(tmp_path))

    assert _files(tmp_path) == []


def test_length_is_not_compared_for_encoded_responses(tmp_path, server):
    body = _archive({"model-a/m": b"w"})
    server["response"] = _Response(
        body, headers={"content-length": "3", "content-encoding": "gzip"}
    )

    assert utils.download_and_extract(URL, str(tmp_path)).is_dir()


def test_checksum_mismatch_is_rejected(tmp_path, server):
    server["response"] = _Response(_archive({"model-a/m": b"w"}))

    with pytest.raises(ValueError, match="Checksum mismatch"):
        utils.download_and_extract(URL, str(tmp_path), sha256="0" * 64)

    assert _files(tmp_path) == []


@pytest.mark.parametrize(
    "body, error",
    [
        (b"this is not an archive", tarfile.TarError),
        (_archive({"model-a/m": b"w" * 5000})[:-20], (tarfile.TarError, EOFError)),
        (_archive({"other/m": b"w"}), ValueError),
        (_archive({"model-a/m": b"w", "../escape": b"x"}), tarfile.TarError),
    ],
    ids=["garbage", "truncated", "wrong-folder", "path-traversal"],
)
def test_bad_archives_leave_no_partial_model(tmp_path, server, body, error):
    output = tmp_path / "models"
    server["response"] = _Response(body)

    with pytest.raises(error):
        utils.download_and_extract(URL, str(output))

    assert _files(tmp_path) == ["models"]


def test_extraction_never_overwrites_existing_files(tmp_path, server):
    (tmp_path / "readme").write_text("mine", encoding="utf-8")
    server["response"] = _Response(_archive({"model-a/m": b"w", "readme": b"theirs"}))

    with pytest.raises(ValueError, match="Refusing to overwrite"):
        utils.download_and_extract(URL, str(tmp_path))

    assert (tmp_path / "readme").read_text(encoding="utf-8") == "mine"
    assert not (tmp_path / "model-a").exists()


@pytest.mark.parametrize(
    "members, links",
    [
        ({"model-a/m": b"w", "../escape": b"x"}, {}),
        ({"model-a/m": b"w"}, {"model-a/link": "/etc/passwd"}),
    ],
    ids=["traversal", "symlink"],
)
def test_fallback_extraction_without_data_filter(
    tmp_path, server, monkeypatch, members, links
):
    monkeypatch.delattr(utils.tarfile, "data_filter", raising=False)
    server["response"] = _Response(_archive(members, links))

    with pytest.raises(tarfile.TarError, match="Unsafe member"):
        utils.download_and_extract(URL, str(tmp_path / "models"))

    assert _files(tmp_path) == ["models"]


def test_fallback_extraction_accepts_a_normal_archive(tmp_path, server, monkeypatch):
    monkeypatch.delattr(utils.tarfile, "data_filter", raising=False)
    server["response"] = _Response(_archive({"model-a/m": b"w"}))

    result = utils.download_and_extract(URL, str(tmp_path))

    assert (result / "m").read_bytes() == b"w"


def test_local_archive_is_extracted_and_removed(tmp_path):
    archive = tmp_path / "model-a.tar.bz2"
    archive.write_bytes(_archive({"model-a/m": b"w"}))

    assert utils.check_and_extract_local_file(URL, str(tmp_path)) == (
        tmp_path / "model-a"
    )
    assert not archive.exists()
    # A second call finds the extracted folder.
    assert utils.check_and_extract_local_file(URL, str(tmp_path)) == (
        tmp_path / "model-a"
    )


def test_broken_local_archive_is_reported_and_kept(tmp_path):
    archive = tmp_path / "model-a.tar.bz2"
    archive.write_bytes(b"broken")

    assert utils.check_and_extract_local_file(URL, str(tmp_path)) is None
    assert _files(tmp_path) == ["model-a.tar.bz2"]


def test_missing_local_archive_returns_none(tmp_path):
    assert utils.check_and_extract_local_file(URL, str(tmp_path)) is None
