"""
tests/test_config_and_contracts.py
==================================
اختبارات العقود (Contracts) لمصدر الحقيقة الموحد ``src/config.py``، استقلالية
المسارات عن مجلد العمل الحالي (CWD)، وتطابق فئات النماذج المحفوظة مع القواميس.
"""

from __future__ import annotations

import importlib
from pathlib import Path

import joblib
import pytest

from src import config
from src.data import word_dataset
from src.vision import hand_extractor, sequence_preprocessor


EXPECTED_11_WORDS = {
    "fever",
    "good_evening",
    "good_morning",
    "goodbye",
    "headache",
    "my_name",
    "no",
    "ok",
    "pain",
    "salam",
    "thank_you",
}


def test_config_paths_are_absolute_and_cwd_independent(tmp_path: Path, monkeypatch):
    managed_paths = (
        config.PROJECT_ROOT,
        config.SAVED_MODELS_DIR,
        config.LETTERS_MODEL_PATH,
        config.WORDS_MODEL_PATH,
        config.HAND_LANDMARKER_PATH,
        config.FONT_DIR,
        config.DATA_DIR,
        config.LETTERS_DATA_DIR,
        config.WORDS_RAW_DIR,
        config.WORDS_PROCESSED_DIR,
    )

    for p in managed_paths:
        assert isinstance(p, Path)
        assert p.is_absolute(), f"Expected absolute path, got: {p}"

    assert (config.PROJECT_ROOT / "src" / "config.py").is_file()

    monkeypatch.chdir(tmp_path)

    assert Path.cwd() == tmp_path
    assert (config.PROJECT_ROOT / "src" / "config.py").is_file()
    assert config.LETTERS_MODEL_PATH.parent == config.PROJECT_ROOT / "saved_models"
    assert config.WORDS_MODEL_PATH.parent == config.PROJECT_ROOT / "saved_models"
    assert config.HAND_LANDMARKER_PATH.parent == config.PROJECT_ROOT / "saved_models"


def test_check_system_readiness_works_from_different_cwd(tmp_path: Path, monkeypatch):
    app_mod = importlib.import_module("3_run_app")

    expected_letters = config.LETTERS_MODEL_PATH.is_file()
    expected_words = config.WORDS_MODEL_PATH.is_file()
    expected_landmarker = config.HAND_LANDMARKER_PATH.is_file()

    monkeypatch.chdir(tmp_path)
    report = app_mod.check_system_readiness(probe_camera=False)

    assert report.model_ready is expected_letters
    assert report.words_model_ready is expected_words
    assert report.hand_landmarker_ready is expected_landmarker
    assert report.camera_ready is True


def test_feature_dimensions_and_backward_compatible_constants():
    app_mod = importlib.import_module("3_run_app")
    collect_mod = importlib.import_module("4_collect_words")

    assert config.WORD_SEQ_LEN == 30
    assert config.WORD_FEATURE_DIM == 65
    assert config.LETTER_FEATURE_DIM == 63

    assert app_mod.WORD_SEQ_LEN == config.WORD_SEQ_LEN
    assert app_mod.WORD_FEATURE_DIM == config.WORD_FEATURE_DIM
    assert collect_mod.WORD_FEATURE_DIM == config.WORD_FEATURE_DIM
    assert hand_extractor.WORD_FEATURE_DIM == config.WORD_FEATURE_DIM
    assert hand_extractor.EXPECTED_FEATURE_DIM == config.LETTER_FEATURE_DIM
    assert sequence_preprocessor.TARGET_SEQUENCE_LENGTH == config.WORD_SEQ_LEN
    assert sequence_preprocessor.EXPECTED_FEATURE_DIM == config.WORD_FEATURE_DIM
    assert word_dataset.TARGET_SEQUENCE_LENGTH == config.WORD_SEQ_LEN
    assert word_dataset.EXPECTED_FEATURE_DIM == config.WORD_FEATURE_DIM


def test_letter_and_word_mappings_equivalence_and_completeness():
    extract_mod = importlib.import_module("1_extract_data")
    app_mod = importlib.import_module("3_run_app")
    collect_mod = importlib.import_module("4_collect_words")

    assert len(config.FOLDER_TO_ARABIC) == 28
    assert len(config.ARABIC_TO_FOLDER) == 28
    assert config.ARABIC_TO_FOLDER == {
        arabic: folder for folder, arabic in config.FOLDER_TO_ARABIC.items()
    }
    assert {
        folder: arabic for arabic, folder in config.ARABIC_TO_FOLDER.items()
    } == config.FOLDER_TO_ARABIC

    assert len(config.WORD_TO_ARABIC) == 11
    assert set(config.WORD_TO_ARABIC.keys()) == EXPECTED_11_WORDS
    assert config.WORD_TO_ARABIC["salam"] == "السلام عليكم"
    assert all(
        isinstance(val, str) and val.strip()
        for val in config.WORD_TO_ARABIC.values()
    )

    assert extract_mod.ARABIC_TO_FOLDER == config.ARABIC_TO_FOLDER
    assert app_mod.FOLDER_TO_ARABIC == config.FOLDER_TO_ARABIC
    assert app_mod.ARABIC_TO_FOLDER == config.ARABIC_TO_FOLDER
    assert app_mod.WORD_TO_ARABIC == config.WORD_TO_ARABIC
    assert collect_mod.OFFICIAL_WORDS == config.WORD_TO_ARABIC


def test_saved_letters_model_classes_match_config():
    if not config.LETTERS_MODEL_PATH.is_file():
        pytest.skip(f"Letters model file not present: {config.LETTERS_MODEL_PATH}")

    artifact = joblib.load(config.LETTERS_MODEL_PATH)
    classes = getattr(artifact, "classes_", None)
    assert classes is not None, "Loaded letters model has no classes_ attribute"
    assert {str(c) for c in classes} == set(config.FOLDER_TO_ARABIC.keys())


def test_saved_words_model_classes_match_config():
    if not config.WORDS_MODEL_PATH.is_file():
        pytest.skip(f"Words model file not present: {config.WORDS_MODEL_PATH}")

    app_mod = importlib.import_module("3_run_app")
    artifact = joblib.load(config.WORDS_MODEL_PATH)
    estimator = app_mod._extract_model_estimator(artifact)
    assert estimator is not None, "Could not extract estimator from words_model.pkl"

    classes = getattr(estimator, "classes_", None)
    assert classes is not None, "Loaded words estimator has no classes_ attribute"
    assert {str(c) for c in classes} == set(config.WORD_TO_ARABIC.keys())
