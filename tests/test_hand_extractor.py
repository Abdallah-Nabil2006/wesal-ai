import io
import os
import types
import urllib.error
import zipfile

import numpy as np
import pytest

from src.vision import hand_extractor


def _build_valid_task_bytes() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("hand_detector.tflite", b"detector-bytes")
        archive.writestr("hand_landmarks_detector.tflite", b"landmarks-bytes")
    return buffer.getvalue()


class _FakeResponse:
    def __init__(self, data: bytes | None = None, error_on_read: Exception | None = None):
        self._stream = io.BytesIO(data or b"")
        self._error_on_read = error_on_read

    def read(self, size: int = -1) -> bytes:
        if self._error_on_read is not None:
            chunk = self._stream.read(size)
            if chunk:
                return chunk
            raise self._error_on_read
        return self._stream.read(size)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False


def test_download_model_skips_existing_model(tmp_path, monkeypatch):
    model_path = tmp_path / "hand_landmarker.task"
    valid_bytes = _build_valid_task_bytes()
    model_path.write_bytes(valid_bytes)

    monkeypatch.setattr(hand_extractor, "MODEL_PATH", str(model_path))

    def fail_download(*args, **kwargs):
        raise AssertionError("Download should not happen")

    monkeypatch.setattr(hand_extractor.urllib.request, "urlopen", fail_download)

    hand_extractor.download_model()

    assert model_path.read_bytes() == valid_bytes


def test_download_model_success(tmp_path, monkeypatch):
    model_path = tmp_path / "saved_models" / "hand_landmarker.task"
    valid_bytes = _build_valid_task_bytes()
    recorded_timeouts = []

    monkeypatch.setattr(hand_extractor, "MODEL_PATH", str(model_path))

    def fake_urlopen(url, timeout=None):
        recorded_timeouts.append(timeout)
        return _FakeResponse(valid_bytes)

    monkeypatch.setattr(hand_extractor.urllib.request, "urlopen", fake_urlopen)

    hand_extractor.download_model()

    assert model_path.exists()
    assert model_path.read_bytes() == valid_bytes
    assert recorded_timeouts == [hand_extractor.DOWNLOAD_TIMEOUT]
    assert not os.path.exists(str(model_path) + ".part")


def test_download_model_failure_cleans_partial_file(tmp_path, monkeypatch):
    model_path = tmp_path / "hand_landmarker.task"

    monkeypatch.setattr(hand_extractor, "MODEL_PATH", str(model_path))

    def failed_urlopen(url, timeout=None):
        return _FakeResponse(
            b"partial data",
            error_on_read=urllib.error.URLError("No internet connection"),
        )

    monkeypatch.setattr(hand_extractor.urllib.request, "urlopen", failed_urlopen)

    with pytest.raises(RuntimeError, match="تعذر تحميل نموذج اليد"):
        hand_extractor.download_model()

    assert not model_path.exists()
    assert not os.path.exists(str(model_path) + ".part")


def test_download_model_rejects_empty_file(tmp_path, monkeypatch):
    model_path = tmp_path / "hand_landmarker.task"

    monkeypatch.setattr(hand_extractor, "MODEL_PATH", str(model_path))

    def empty_urlopen(url, timeout=None):
        return _FakeResponse(b"")

    monkeypatch.setattr(hand_extractor.urllib.request, "urlopen", empty_urlopen)

    with pytest.raises(RuntimeError, match="تعذر تحميل نموذج اليد"):
        hand_extractor.download_model()

    assert not model_path.exists()
    assert not os.path.exists(str(model_path) + ".part")


def test_download_model_cleanup_error_does_not_mask_original_error(
    tmp_path,
    monkeypatch,
):
    model_path = tmp_path / "hand_landmarker.task"

    monkeypatch.setattr(hand_extractor, "MODEL_PATH", str(model_path))

    def failed_urlopen(url, timeout=None):
        return _FakeResponse(
            b"partial data",
            error_on_read=urllib.error.URLError("Original download error"),
        )

    monkeypatch.setattr(hand_extractor.urllib.request, "urlopen", failed_urlopen)

    def failed_remove(path):
        raise PermissionError("Cannot remove temporary file")

    monkeypatch.setattr(hand_extractor.os, "remove", failed_remove)

    with pytest.raises(RuntimeError, match="تعذر تحميل نموذج اليد") as exc_info:
        hand_extractor.download_model()

    assert isinstance(exc_info.value.__cause__, urllib.error.URLError)


def test_is_valid_model_file_rejects_corrupted_and_incomplete_archives(tmp_path):
    empty_file = tmp_path / "empty.task"
    empty_file.write_bytes(b"")
    assert not hand_extractor.is_valid_model_file(str(empty_file))

    bad_zip = tmp_path / "bad.task"
    bad_zip.write_bytes(b"not a zip archive")
    assert not hand_extractor.is_valid_model_file(str(bad_zip))

    missing_entries = tmp_path / "missing.task"
    with zipfile.ZipFile(missing_entries, "w") as archive:
        archive.writestr("other.txt", b"hello")
    assert not hand_extractor.is_valid_model_file(str(missing_entries))

    zero_entry = tmp_path / "zero_entry.task"
    with zipfile.ZipFile(zero_entry, "w") as archive:
        archive.writestr("hand_detector.tflite", b"")
        archive.writestr("hand_landmarks_detector.tflite", b"ok")
    assert not hand_extractor.is_valid_model_file(str(zero_entry))

    valid_file = tmp_path / "valid.task"
    valid_file.write_bytes(_build_valid_task_bytes())
    assert hand_extractor.is_valid_model_file(str(valid_file))


def test_corrupted_local_model_preserved_on_failed_download_and_replaced_on_success(
    tmp_path,
    monkeypatch,
):
    model_path = tmp_path / "hand_landmarker.task"
    model_path.write_bytes(b"corrupted local bytes")
    monkeypatch.setattr(hand_extractor, "MODEL_PATH", str(model_path))

    def failed_urlopen(url, timeout=None):
        raise urllib.error.URLError("Offline")

    monkeypatch.setattr(hand_extractor.urllib.request, "urlopen", failed_urlopen)

    with pytest.raises(RuntimeError):
        hand_extractor.download_model()

    assert model_path.read_bytes() == b"corrupted local bytes"

    valid_bytes = _build_valid_task_bytes()
    monkeypatch.setattr(
        hand_extractor.urllib.request,
        "urlopen",
        lambda url, timeout=None: _FakeResponse(valid_bytes),
    )

    hand_extractor.download_model()
    assert model_path.read_bytes() == valid_bytes


def test_model_path_is_independent_of_cwd(tmp_path, monkeypatch):
    expected_path = hand_extractor.MODEL_PATH
    assert os.path.isabs(expected_path)

    monkeypatch.chdir(tmp_path)

    assert hand_extractor.MODEL_PATH == expected_path
    assert expected_path.endswith(
        os.path.join("saved_models", "hand_landmarker.task")
    )


def test_download_model_handles_timeout(tmp_path, monkeypatch):
    model_path = tmp_path / "hand_landmarker.task"
    monkeypatch.setattr(hand_extractor, "MODEL_PATH", str(model_path))

    def timeout_urlopen(url, timeout=None):
        raise TimeoutError("timed out")

    monkeypatch.setattr(hand_extractor.urllib.request, "urlopen", timeout_urlopen)

    with pytest.raises(RuntimeError, match="انتهت مهلة الاتصال") as exc_info:
        hand_extractor.download_model(timeout=1.5)

    assert isinstance(exc_info.value.__cause__, TimeoutError)
    assert not model_path.exists()
    assert not os.path.exists(str(model_path) + ".part")


def test_download_model_handles_path_without_parent_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(hand_extractor, "MODEL_PATH", "hand_landmarker.task")

    valid_bytes = _build_valid_task_bytes()
    monkeypatch.setattr(
        hand_extractor.urllib.request,
        "urlopen",
        lambda url, timeout=None: _FakeResponse(valid_bytes),
    )

    hand_extractor.download_model()

    assert (tmp_path / "hand_landmarker.task").read_bytes() == valid_bytes


def test_hand_extractor_create_from_options_failure_raises_runtime_error(
    tmp_path,
    monkeypatch,
):
    model_path = tmp_path / "hand_landmarker.task"
    model_path.write_bytes(_build_valid_task_bytes())
    monkeypatch.setattr(hand_extractor, "MODEL_PATH", str(model_path))

    fake_python = types.SimpleNamespace(
        BaseOptions=lambda model_asset_path: types.SimpleNamespace(
            model_asset_path=model_asset_path
        )
    )

    class _FakeHandLandmarker:
        @staticmethod
        def create_from_options(options):
            raise ValueError("Invalid task model")

    fake_vision = types.SimpleNamespace(
        RunningMode=types.SimpleNamespace(IMAGE="IMAGE", VIDEO="VIDEO"),
        HandLandmarkerOptions=lambda **kwargs: kwargs,
        HandLandmarker=_FakeHandLandmarker,
    )
    fake_tasks = types.SimpleNamespace(
        python=types.SimpleNamespace(
            BaseOptions=fake_python.BaseOptions,
            vision=fake_vision,
        )
    )
    fake_mp = types.SimpleNamespace(tasks=fake_tasks)

    monkeypatch.setattr(hand_extractor, "mp", fake_mp)
    monkeypatch.setitem(
        os.sys.modules,
        "mediapipe.tasks",
        fake_tasks,
    )
    monkeypatch.setitem(
        os.sys.modules,
        "mediapipe.tasks.python",
        fake_tasks.python,
    )

    with pytest.raises(RuntimeError, match="تعذر تشغيل نموذج اليد") as exc_info:
        hand_extractor.HandExtractor()

    assert isinstance(exc_info.value.__cause__, ValueError)


def test_hand_extractor_legacy_api_and_context_manager(monkeypatch):
    close_calls = []

    class _FakeLandmark:
        def __init__(self, x, y, z):
            self.x = x
            self.y = y
            self.z = z

    fake_landmarks = [_FakeLandmark(i * 0.1, i * 0.2, 0.0) for i in range(21)]

    class _FakeHands:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def process(self, rgb):
            return types.SimpleNamespace(
                multi_hand_landmarks=[
                    types.SimpleNamespace(landmark=fake_landmarks)
                ]
            )

        def close(self):
            close_calls.append("legacy")

    fake_mp = types.SimpleNamespace(
        solutions=types.SimpleNamespace(
            hands=types.SimpleNamespace(Hands=_FakeHands)
        )
    )
    monkeypatch.setattr(hand_extractor, "mp", fake_mp)
    monkeypatch.setattr(hand_extractor.cv2, "cvtColor", lambda img, code: img)

    with hand_extractor.HandExtractor(static_mode=True) as extractor:
        assert extractor.use_legacy is True
        result = extractor.extract_normalized(np.zeros((10, 10, 3), dtype=np.uint8))
        assert result is not None
        assert result.shape == (63,)
        assert result.dtype == np.float32
        assert np.allclose(result[:3], [0.0, 0.0, 0.0])

    extractor.close()
    assert close_calls == ["legacy"]


def test_hand_extractor_tasks_api_and_context_manager(tmp_path, monkeypatch):
    model_path = tmp_path / "hand_landmarker.task"
    model_path.write_bytes(_build_valid_task_bytes())
    monkeypatch.setattr(hand_extractor, "MODEL_PATH", str(model_path))

    close_calls = []
    captured_options = {}
    video_timestamps = []

    class _FakeLandmark:
        def __init__(self, x, y, z):
            self.x = x
            self.y = y
            self.z = z

    fake_landmarks = [_FakeLandmark(1.0 + i * 0.1, 2.0, 0.0) for i in range(21)]

    class _FakeDetector:
        def __init__(self):
            self.calls = 0

        def detect(self, mp_image):
            raise AssertionError("detect() should not be called in VIDEO mode")

        def detect_for_video(self, mp_image, timestamp_ms):
            self.calls += 1
            video_timestamps.append(timestamp_ms)
            if self.calls == 1:
                return types.SimpleNamespace(hand_landmarks=[fake_landmarks])
            return types.SimpleNamespace(hand_landmarks=[])

        def close(self):
            close_calls.append("tasks")

    def _create_from_options(options):
        captured_options.update(options)
        return _FakeDetector()

    fake_vision = types.SimpleNamespace(
        RunningMode=types.SimpleNamespace(IMAGE="IMAGE", VIDEO="VIDEO"),
        HandLandmarkerOptions=lambda **kwargs: kwargs,
        HandLandmarker=types.SimpleNamespace(
            create_from_options=_create_from_options
        ),
    )
    fake_tasks = types.SimpleNamespace(
        python=types.SimpleNamespace(
            BaseOptions=lambda model_asset_path: model_asset_path,
            vision=fake_vision,
        )
    )
    fake_mp = types.SimpleNamespace(
        ImageFormat=types.SimpleNamespace(SRGB="SRGB"),
        Image=lambda image_format, data: (image_format, data),
        tasks=fake_tasks,
    )

    monkeypatch.setattr(hand_extractor, "mp", fake_mp)
    monkeypatch.setattr(hand_extractor.cv2, "cvtColor", lambda img, code: img)
    monkeypatch.setitem(os.sys.modules, "mediapipe.tasks", fake_tasks)
    monkeypatch.setitem(os.sys.modules, "mediapipe.tasks.python", fake_tasks.python)

    with hand_extractor.HandExtractor(static_mode=False) as extractor:
        assert extractor.use_legacy is False
        assert captured_options["running_mode"] == "VIDEO"
        assert captured_options["min_tracking_confidence"] == 0.5
        assert captured_options["min_hand_detection_confidence"] == 0.7
        assert captured_options["num_hands"] == 1

        frame = np.zeros((10, 10, 3), dtype=np.uint8)
        result = extractor.extract_normalized(frame)
        assert result is not None
        assert result.shape == (63,)
        assert result.dtype == np.float32
        assert extractor.extract_normalized(frame) is None

    assert len(video_timestamps) == 2
    assert video_timestamps[1] > video_timestamps[0]

    extractor.close()
    assert close_calls == ["tasks"]


def test_hand_extractor_tasks_api_image_mode_uses_detect(tmp_path, monkeypatch):
    model_path = tmp_path / "hand_landmarker.task"
    model_path.write_bytes(_build_valid_task_bytes())
    monkeypatch.setattr(hand_extractor, "MODEL_PATH", str(model_path))

    captured_options = {}
    detect_calls = []

    class _FakeLandmark:
        def __init__(self, x, y, z):
            self.x = x
            self.y = y
            self.z = z

    fake_landmarks = [_FakeLandmark(i * 0.1, 0.0, 0.0) for i in range(21)]

    class _FakeDetector:
        def detect(self, mp_image):
            detect_calls.append(mp_image)
            return types.SimpleNamespace(hand_landmarks=[fake_landmarks])

        def detect_for_video(self, mp_image, timestamp_ms):
            raise AssertionError("detect_for_video() should not be called in IMAGE mode")

        def close(self):
            pass

    def _create_from_options(options):
        captured_options.update(options)
        return _FakeDetector()

    fake_vision = types.SimpleNamespace(
        RunningMode=types.SimpleNamespace(IMAGE="IMAGE", VIDEO="VIDEO"),
        HandLandmarkerOptions=lambda **kwargs: kwargs,
        HandLandmarker=types.SimpleNamespace(
            create_from_options=_create_from_options
        ),
    )
    fake_tasks = types.SimpleNamespace(
        python=types.SimpleNamespace(
            BaseOptions=lambda model_asset_path: model_asset_path,
            vision=fake_vision,
        )
    )
    fake_mp = types.SimpleNamespace(
        ImageFormat=types.SimpleNamespace(SRGB="SRGB"),
        Image=lambda image_format, data: (image_format, data),
        tasks=fake_tasks,
    )

    monkeypatch.setattr(hand_extractor, "mp", fake_mp)
    monkeypatch.setattr(hand_extractor.cv2, "cvtColor", lambda img, code: img)
    monkeypatch.setitem(os.sys.modules, "mediapipe.tasks", fake_tasks)
    monkeypatch.setitem(os.sys.modules, "mediapipe.tasks.python", fake_tasks.python)

    with hand_extractor.HandExtractor(static_mode=True) as extractor:
        assert captured_options["running_mode"] == "IMAGE"
        frame = np.zeros((10, 10, 3), dtype=np.uint8)
        result = extractor.extract_normalized(frame)
        assert result is not None
        assert result.shape == (63,)
        assert len(detect_calls) == 1


def test_hand_extractor_video_timestamps_strictly_increase_on_same_ms(
    tmp_path,
    monkeypatch,
):
    model_path = tmp_path / "hand_landmarker.task"
    model_path.write_bytes(_build_valid_task_bytes())
    monkeypatch.setattr(hand_extractor, "MODEL_PATH", str(model_path))

    timestamps = []

    class _FakeDetector:
        def detect_for_video(self, mp_image, timestamp_ms):
            timestamps.append(timestamp_ms)
            return types.SimpleNamespace(hand_landmarks=[])

        def close(self):
            pass

    fake_vision = types.SimpleNamespace(
        RunningMode=types.SimpleNamespace(IMAGE="IMAGE", VIDEO="VIDEO"),
        HandLandmarkerOptions=lambda **kwargs: kwargs,
        HandLandmarker=types.SimpleNamespace(
            create_from_options=lambda options: _FakeDetector()
        ),
    )
    fake_tasks = types.SimpleNamespace(
        python=types.SimpleNamespace(
            BaseOptions=lambda model_asset_path: model_asset_path,
            vision=fake_vision,
        )
    )
    fake_mp = types.SimpleNamespace(
        ImageFormat=types.SimpleNamespace(SRGB="SRGB"),
        Image=lambda image_format, data: (image_format, data),
        tasks=fake_tasks,
    )

    monkeypatch.setattr(hand_extractor, "mp", fake_mp)
    monkeypatch.setattr(hand_extractor.cv2, "cvtColor", lambda img, code: img)
    monkeypatch.setattr(hand_extractor.time, "monotonic_ns", lambda: 1_000_000_000)
    monkeypatch.setitem(os.sys.modules, "mediapipe.tasks", fake_tasks)
    monkeypatch.setitem(os.sys.modules, "mediapipe.tasks.python", fake_tasks.python)

    with hand_extractor.HandExtractor(static_mode=False) as extractor:
        frame = np.zeros((10, 10, 3), dtype=np.uint8)
        extractor.extract_normalized(frame)
        extractor.extract_normalized(frame)
        extractor.extract_normalized(frame)

    assert timestamps == [1000, 1001, 1002]


def test_extract_to_csv_releases_camera_and_extractor_on_exception(monkeypatch):
    import importlib

    extract_mod = importlib.import_module("1_extract_data")
    events = []

    class _FakeExtractor:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            events.append("extractor.close")
            return False

        def extract_normalized(self, frame):
            raise RuntimeError("frame processing failed")

    class _FakeCapture:
        def isOpened(self):
            return True

        def read(self):
            return True, np.zeros((10, 10, 3), dtype=np.uint8)

        def release(self):
            events.append("cap.release")

    monkeypatch.setattr(extract_mod, "HandExtractor", lambda **kwargs: _FakeExtractor())
    monkeypatch.setattr(extract_mod.cv2, "VideoCapture", lambda src: _FakeCapture())
    monkeypatch.setattr(extract_mod.cv2, "flip", lambda frame, code: frame)
    monkeypatch.setattr(
        extract_mod.cv2,
        "destroyAllWindows",
        lambda: events.append("cv2.destroyAllWindows"),
    )

    with pytest.raises(RuntimeError, match="frame processing failed"):
        extract_mod.extract_to_csv("user", "alef", "أ", 0)

    assert events == ["cap.release", "cv2.destroyAllWindows", "extractor.close"]


def test_run_realtime_releases_camera_and_extractor_on_exception(
    tmp_path,
    monkeypatch,
):
    import importlib

    app_mod = importlib.import_module("3_run_app")
    events = []

    class _FakeExtractor:
        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc_val, exc_tb):
            events.append("extractor.close")
            return False

        def extract_normalized(self, frame):
            raise RuntimeError("inference failed")

    class _FakeCapture:
        def isOpened(self):
            return True

        def read(self):
            return True, np.zeros((10, 10, 3), dtype=np.uint8)

        def release(self):
            events.append("cap.release")

    monkeypatch.setattr(app_mod.os.path, "exists", lambda p: True)
    monkeypatch.setattr(app_mod.StaticSignClassifier, "load", staticmethod(lambda p: object()))
    monkeypatch.setattr(app_mod, "HandExtractor", lambda **kwargs: _FakeExtractor())
    monkeypatch.setattr(app_mod.cv2, "VideoCapture", lambda src: _FakeCapture())
    monkeypatch.setattr(app_mod.cv2, "flip", lambda frame, code: frame)
    monkeypatch.setattr(
        app_mod.cv2,
        "destroyAllWindows",
        lambda: events.append("cv2.destroyAllWindows"),
    )

    with pytest.raises(RuntimeError, match="inference failed"):
        app_mod.run_realtime()

    assert events == ["cap.release", "cv2.destroyAllWindows", "extractor.close"]
