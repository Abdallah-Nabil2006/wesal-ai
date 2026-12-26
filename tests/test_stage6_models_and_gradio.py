"""
tests/test_stage6_models_and_gradio.py
======================================
اختبارات المرحلة السادسة: كبت فئة idle / no_sign، زيادة البيانات الزمنية
للكلمات، ميزات اتجاه الكف للحروف، وواجهة Gradio فوق ``WesalEngine``.

كل الاختبارات أوفلاين: من غير كاميرا، ولا سيرفر، ولا حزمة gradio.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from src.config import IDLE_LABELS, WORD_FEATURE_DIM, WORD_SEQ_LEN, WORD_TO_ARABIC
from src.engine import AppState, WesalEngine, WordWindowTracker
from src.models.static_classifier import HandFeatureEngineer, StaticSignClassifier
from src.models.word_classifier import (
    WordSignClassifier,
    augment_word_dataset,
    augment_word_sequence,
)
from src.ui import gradio_app


# ---------------------------------------------------------------------------
# أدوات مساعدة
# ---------------------------------------------------------------------------


class _FixedWordModel:
    """موديل كلمات ثابت بيرجّع احتمالات محددة."""

    def __init__(self, label: str, confidence: float = 0.92):
        self.classes_ = np.array(["idle", "no_sign", "salam", "pain"])
        self.index = int(np.where(self.classes_ == label)[0][0])
        self.confidence = confidence
        self.batches = []

    def predict_proba(self, batch):
        self.batches.append(batch)
        probs = np.full((1, len(self.classes_)), (1.0 - self.confidence) / 3.0)
        probs[0, self.index] = self.confidence
        return probs


class _MovingExtractor:
    """مستخرج بديل: حركة بسيطة للفريمات غير الفارغة وصفر للفارغة."""

    def __init__(self):
        self.index = 0

    def extract_word_frame(self, frame):
        if not np.any(frame):
            return np.zeros(WORD_FEATURE_DIM, dtype=np.float32)
        self.index += 1
        return np.full(
            WORD_FEATURE_DIM, 0.1 * np.sin(self.index / 3.0), dtype=np.float32
        )

    def extract_normalized(self, frame):
        return None


class _FakeTTS:
    def __init__(self):
        self.auto_speak = True
        self.spoken = []

    def speak_latest(self, text, force=False):
        self.spoken.append(text)

    def is_speaking(self):
        return False

    def stop(self, wait_for_queue=False):
        pass


class _FakeClassifier:
    def predict_with_confidence(self, features):
        return "alef", 0.99


def _feed_sign(tracker, model, frames=45, pause=15):
    """حركة نص ثانية وبعدها وقفة قصيرة = إشارة خلصت."""
    results, notes = [], []
    for index in range(frames):
        feat = np.full(WORD_FEATURE_DIM, 0.1 * np.sin(index / 3.0), dtype=np.float32)
        results.append(tracker.push_and_maybe_predict(feat, model))
        notes.append(tracker.status_note)
    for _ in range(pause):
        results.append(
            tracker.push_and_maybe_predict(
                np.zeros(WORD_FEATURE_DIM, dtype=np.float32), model
            )
        )
        notes.append(tracker.status_note)
    return results, notes


# ---------------------------------------------------------------------------
# idle / no_sign
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("label", sorted(IDLE_LABELS))
def test_word_tracker_suppresses_idle_classes(label):
    tracker = WordWindowTracker(cooldown_frames=0)
    model = _FixedWordModel(label)

    results, notes = _feed_sign(tracker, model)

    assert model.batches, "the tracker should still run inference"
    assert not any(result[3] for result in results)
    assert all(result[0] == "" and result[1] == "" for result in results)
    assert "IDLE" in notes
    assert tracker.last_word_label == ""


def test_word_tracker_still_predicts_real_words():
    tracker = WordWindowTracker(cooldown_frames=0)
    model = _FixedWordModel("salam")

    results, _ = _feed_sign(tracker, model)
    triggered = [result for result in results if result[3]]

    assert len(triggered) == 1
    label, arabic_word, confidence, _ = triggered[0]
    assert label == "salam"
    assert arabic_word == WORD_TO_ARABIC["salam"]
    assert confidence > 0.9


def test_engine_keeps_idle_predictions_silent():
    tts = _FakeTTS()
    engine = WesalEngine(
        clf=_FakeClassifier(),
        words_estimator=_FixedWordModel("idle"),
        extractor=_MovingExtractor(),
        word_tracker=WordWindowTracker(cooldown_frames=0),
        state=AppState(),
        tts=tts,
        stt=None,
    )
    engine.state.set_mode("words")

    statuses = []
    for index in range(60):
        frame = np.full((8, 8, 3), 255 if index < 45 else 0, dtype=np.uint8)
        snapshot = engine.process_frame(frame)
        statuses.append(snapshot.hand_status)

    assert engine.state.get_sign_text() == ""
    assert tts.spoken == []
    assert "IDLE" in statuses
    engine.close()


# ---------------------------------------------------------------------------
# زيادة بيانات الكلمات
# ---------------------------------------------------------------------------


def test_augment_word_sequence_shape_and_values():
    sequence = np.random.default_rng(7).normal(size=(40, WORD_FEATURE_DIM)).astype(np.float32)
    before = sequence.copy()

    augmented = augment_word_sequence(sequence, rng=np.random.default_rng(7))

    assert augmented.shape == (WORD_SEQ_LEN, WORD_FEATURE_DIM)
    assert augmented.dtype == np.float32
    assert np.all(np.isfinite(augmented))
    # الرسغ يفضل جوه الإطار
    assert augmented[:, -2:].min() >= 0.0 and augmented[:, -2:].max() <= 1.0
    # المدخل مايتغيرش في المكان
    assert np.array_equal(sequence, before)
    # نسختين بنفس البذرة متساويتين، وببذرة تانية مختلفتين
    assert np.array_equal(augmented, augment_word_sequence(sequence, rng=np.random.default_rng(7)))
    assert not np.array_equal(
        augmented, augment_word_sequence(sequence, rng=np.random.default_rng(8))
    )


def test_augment_word_sequence_rejects_short_or_1d_input():
    with pytest.raises(ValueError):
        augment_word_sequence(np.zeros((3, WORD_FEATURE_DIM), dtype=np.float32))
    with pytest.raises(ValueError):
        augment_word_sequence(np.zeros(WORD_FEATURE_DIM, dtype=np.float32))


def test_augment_word_dataset_adds_copies_for_training_only():
    X = np.zeros((4, WORD_SEQ_LEN, WORD_FEATURE_DIM), dtype=np.float32)
    y = np.array(["salam", "pain", "salam", "ok"])

    X_aug, y_aug = augment_word_dataset(X, y, copies=2, random_state=42)

    assert X_aug.shape == (12, WORD_SEQ_LEN, WORD_FEATURE_DIM)
    assert y_aug.shape == (12,)
    assert np.array_equal(y_aug[:4], y)
    assert np.all(np.isfinite(X_aug))
    # بدون نسخ بيرجّع نفس البيانات
    assert augment_word_dataset(X, y, copies=0)[0].shape == X.shape


def test_word_classifier_soft_voting_and_calibration_variants():
    rng = np.random.default_rng(3)
    words = ["salam", "pain", "ok"]
    X = np.stack(
        [rng.normal(loc=index, scale=0.05, size=(30, 65)) for index in range(9)]
    ).astype(np.float32)
    y = np.array([words[index % 3] for index in range(9)])

    for variant in ("calibrated", "soft_voting"):
        clf = WordSignClassifier(
            n_estimators=10, random_state=42, n_jobs=1, variant=variant
        )
        clf.fit(X, y)
        probs = clf.predict_proba(X[:2])
        assert probs.shape == (2, 3)
        assert np.allclose(probs.sum(axis=1), 1.0)


# ---------------------------------------------------------------------------
# الحروف: اتجاه الكف
# ---------------------------------------------------------------------------


def test_hand_feature_engineer_palm_orientation_switch():
    X = np.random.default_rng(11).normal(size=(6, 63)).astype(np.float32)

    assert HandFeatureEngineer().transform(X).shape == (6, 93)
    palm = HandFeatureEngineer(include_palm_orientation=True).transform(X)
    assert palm.shape == (6, 102)
    assert np.all(np.isfinite(palm))
    # أول 93 ميزة زي ما هي، والتسعة الجديدة متجهات وحدة
    assert np.allclose(palm[:, :93], HandFeatureEngineer().transform(X))
    for start in (93, 96, 99):
        norms = np.linalg.norm(palm[:, start : start + 3], axis=1)
        assert np.allclose(norms, 1.0, atol=1e-4)


def test_static_classifier_uses_palm_features_when_asked():
    plain = StaticSignClassifier("rf")
    palm = StaticSignClassifier("rf", include_palm_orientation=True)

    assert plain.model.named_steps["fe"].include_palm_orientation is False
    assert palm.model.named_steps["fe"].include_palm_orientation is True


# ---------------------------------------------------------------------------
# تدريب الحروف: التطبيع الموحد وملخص النموذج المحفوظ
# ---------------------------------------------------------------------------


def _load_train_model():
    spec = importlib.util.spec_from_file_location("train_model_stage6", Path("2_train_model.py"))
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_normalize_landmarks_l2_matches_hand_extractor_rule():
    train_model = _load_train_model()
    rng = np.random.default_rng(5)
    X = rng.normal(scale=0.3, size=(10, 63)).astype(np.float32)

    normalized = train_model.normalize_landmarks_l2(X)
    pts = normalized.reshape(-1, 21, 3)

    assert normalized.shape == X.shape
    assert np.allclose(pts[:, 0, :], 0.0)
    assert np.allclose(np.max(np.linalg.norm(pts, axis=2), axis=1), 1.0, atol=1e-5)


def test_training_summary_names_the_model_that_was_saved(tmp_path):
    train_model = _load_train_model()
    data_dir = tmp_path / "letters"
    rng = np.random.default_rng(9)

    for subject in ("s1", "s2", "s3"):
        for letter in ("alef", "baa"):
            letter_dir = data_dir / letter
            letter_dir.mkdir(parents=True, exist_ok=True)
            rows = rng.normal(scale=0.2, size=(60, 63)).astype(np.float32)
            rows -= rows[:, 0:1].repeat(63, axis=1).reshape(60, 63)
            np.savetxt(letter_dir / f"{subject}.csv", rows, delimiter=",")

    model_path = tmp_path / "letters_model.pkl"
    summary_path = tmp_path / "letters_model_summary.json"
    summary = train_model.run_training_pipeline(
        data_dir=data_dir,
        model_path=model_path,
        summary_path=summary_path,
        model_types=("rf",),
        aug_copies=0,
        validate=False,
        l2_normalize=True,
    )

    on_disk = json.loads(summary_path.read_text(encoding="utf-8"))
    assert on_disk["best_model"] == "RF"
    assert summary["best_model"] == "RF"
    assert on_disk["best_accuracy"] == summary["best_accuracy"]
    assert on_disk["reproducibility"]["l2_normalize"] is True
    assert model_path.exists()


# ---------------------------------------------------------------------------
# واجهة Gradio
# ---------------------------------------------------------------------------


class _FakeEngine:
    """محرك محاكى: من غير كاميرا ولا نماذج ولا سيرفر."""

    def __init__(self):
        self.state = AppState()
        self.tts = _FakeTTS()
        self.spell_corrector = None
        self.stt = None
        self.actions = []
        self.closed = False

    def process_frame(self, frame, active=True):
        from src.engine.state import FrameSnapshot

        return FrameSnapshot(
            arabic_text=self.state.get_sign_text(),
            prediction="alef",
            confidence=0.9,
            hand_status="HAND DETECTED",
            mode=self.state.get_mode(),
        )

    def handle_action(self, action):
        self.actions.append(action)
        if action == "toggle_mode":
            mode = "words" if self.state.get_mode() == "letters" else "letters"
            self.state.set_mode(mode)
            return mode
        if action == "clear":
            self.state.set_sign_text("")
            return ""
        if action == "toggle_spell_corrector":
            self.spell_corrector = object() if self.spell_corrector is None else None
            return self.spell_corrector is not None
        return None

    def close(self):
        self.closed = True


def test_gradio_app_frame_and_action_helpers_use_the_engine():
    engine = _FakeEngine()
    frame = np.zeros((16, 16, 3), dtype=np.uint8)

    image, text, prediction, status, mode, tts, spell, stt = gradio_app.process_frame(
        engine, frame
    )
    assert image is frame
    assert text == ""
    assert prediction.startswith("alef")
    assert status == "HAND DETECTED"
    assert mode == "الوضع: حروف"
    assert "يعمل" in tts
    assert "متوقف" in spell
    assert "غير متاح" in stt

    engine.state.set_sign_text("السلام عليكم")
    text, _, _, mode, *_ = gradio_app.run_action(engine, "toggle_mode")
    assert engine.actions == ["toggle_mode"]
    assert mode == "الوضع: كلمات"
    assert text == "السلام عليكم"

    _, _, _, mode, _, spell, _ = gradio_app.run_action(engine, "toggle_spell_corrector")
    assert mode == "الوضع: كلمات"
    assert "مفعّل" in spell


def test_gradio_app_explains_a_missing_package(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "gradio" or name.startswith("gradio."):
            raise ImportError("no gradio here")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    assert gradio_app.gradio_available() is False
    with pytest.raises(RuntimeError, match="requirements-ui.txt"):
        gradio_app.require_gradio()
    with pytest.raises(RuntimeError, match="gradio"):
        gradio_app.build_ui(_FakeEngine())


def test_run_app_ui_flag_dispatches_to_gradio(monkeypatch):
    app_mod = importlib.import_module("3_run_app")

    opened = {}
    monkeypatch.setattr(app_mod, "_opencv_main", lambda argv: opened.setdefault("argv", argv))
    app_mod.main(["3_run_app.py"])
    assert opened["argv"] == ["3_run_app.py"]

    monkeypatch.setattr(
        gradio_app, "main", lambda argv: opened.setdefault("gradio", argv)
    )
    app_mod.main(["3_run_app.py", "--ui", "gradio"])
    assert opened["gradio"] == ["3_run_app.py"]
