import os
import urllib.error

import pytest

from src.vision import hand_extractor


def test_download_model_skips_existing_model(tmp_path, monkeypatch):
    model_path = tmp_path / "hand_landmarker.task"
    model_path.write_bytes(b"existing model")

    monkeypatch.setattr(
        hand_extractor,
        "MODEL_PATH",
        str(model_path)
    )

    def fail_download(*args, **kwargs):
        raise AssertionError("Download should not happen")

    monkeypatch.setattr(
        hand_extractor.urllib.request,
        "urlretrieve",
        fail_download
    )

    hand_extractor.download_model()

    assert model_path.read_bytes() == b"existing model"


def test_download_model_success(tmp_path, monkeypatch):
    model_path = tmp_path / "saved_models" / "hand_landmarker.task"

    monkeypatch.setattr(
        hand_extractor,
        "MODEL_PATH",
        str(model_path)
    )

    def fake_download(url, destination):
        with open(destination, "wb") as file:
            file.write(b"valid model data")

    monkeypatch.setattr(
        hand_extractor.urllib.request,
        "urlretrieve",
        fake_download
    )

    hand_extractor.download_model()

    assert model_path.exists()
    assert model_path.read_bytes() == b"valid model data"
    assert not os.path.exists(str(model_path) + ".part")


def test_download_model_failure_cleans_partial_file(tmp_path, monkeypatch):
    model_path = tmp_path / "hand_landmarker.task"

    monkeypatch.setattr(
        hand_extractor,
        "MODEL_PATH",
        str(model_path)
    )

    def failed_download(url, destination):
        with open(destination, "wb") as file:
            file.write(b"partial data")

        raise urllib.error.URLError("No internet connection")

    monkeypatch.setattr(
        hand_extractor.urllib.request,
        "urlretrieve",
        failed_download
    )

    with pytest.raises(RuntimeError, match="تعذر تحميل نموذج اليد"):
        hand_extractor.download_model()

    assert not model_path.exists()
    assert not os.path.exists(str(model_path) + ".part")


def test_download_model_rejects_empty_file(tmp_path, monkeypatch):
    model_path = tmp_path / "hand_landmarker.task"

    monkeypatch.setattr(
        hand_extractor,
        "MODEL_PATH",
        str(model_path)
    )

    def empty_download(url, destination):
        with open(destination, "wb"):
            pass

    monkeypatch.setattr(
        hand_extractor.urllib.request,
        "urlretrieve",
        empty_download
    )

    with pytest.raises(RuntimeError, match="تعذر تحميل نموذج اليد"):
        hand_extractor.download_model()

    assert not model_path.exists()
    assert not os.path.exists(str(model_path) + ".part")


def test_download_model_cleanup_error_does_not_mask_original_error(
    tmp_path,
    monkeypatch
):
    model_path = tmp_path / "hand_landmarker.task"

    monkeypatch.setattr(
        hand_extractor,
        "MODEL_PATH",
        str(model_path)
    )

    def failed_download(url, destination):
        with open(destination, "wb") as file:
            file.write(b"partial data")

        raise urllib.error.URLError("Original download error")

    monkeypatch.setattr(
        hand_extractor.urllib.request,
        "urlretrieve",
        failed_download
    )

    def failed_remove(path):
        raise PermissionError("Cannot remove temporary file")

    monkeypatch.setattr(
        hand_extractor.os,
        "remove",
        failed_remove
    )

    with pytest.raises(RuntimeError, match="تعذر تحميل نموذج اليد") as exc_info:
        hand_extractor.download_model()

    assert isinstance(exc_info.value.__cause__, urllib.error.URLError)
