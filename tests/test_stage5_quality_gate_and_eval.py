"""
tests/test_stage5_quality_gate_and_eval.py
=========================================
المرحلة الخامسة: بوابة جودة البيانات (Fast checks + DTW + المعايرة) وسكريبت
التقييم الواقعي للبث المستمر.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from src import config
from src.data.quality_gate import (
    ACCEPT,
    REJECT,
    REVIEW,
    DEFAULT_THRESHOLDS,
    DistanceThresholds,
    QualityGate,
    calibrate_thresholds,
    calibrate_word_thresholds,
    distance_to_score,
    dtw_distance,
    load_reference_bank,
    load_word_references,
    prepare_dtw_features,
    save_reference,
    sakoe_chiba_band,
    sequence_dtw_distance,
)
from src.vision.sequence_preprocessor import (
    WORD_FEATURE_DIM,
    WORD_SEQ_LEN,
    process_sequence,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
EVAL_SCRIPT = ROOT_DIR / "experiments" / "eval_realtime_stream.py"
SHAPE_DIM = WORD_FEATURE_DIM - 2


# =====================================
# Helpers
# =====================================


def sign_clip(
    seed: int,
    frames: int = 45,
    shape_scale: float = 0.35,
    wave: float = 0.12,
) -> np.ndarray:
    """A word-like clip: a per-word hand shape that moves, plus a wrist path."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, frames)
    base = rng.normal(0.0, shape_scale, size=(1, SHAPE_DIM))
    wave_amp = rng.normal(0.0, wave, size=(1, SHAPE_DIM))
    shape = base + wave_amp * np.sin(4.0 * np.pi * t[:, None])
    wrist = np.stack(
        [
            0.5 + 0.2 * np.sin(4.0 * np.pi * t + seed),
            0.5 + 0.2 * np.cos(4.0 * np.pi * t + seed),
        ],
        axis=1,
    )
    return np.concatenate([shape, wrist], axis=1).astype(np.float32)


def time_warp(clip: np.ndarray, factor: float) -> np.ndarray:
    """Same motion played faster or slower."""
    frames = clip.shape[0]
    target = max(2, int(round(frames * factor)))
    old = np.linspace(0.0, 1.0, frames)
    new = np.linspace(0.0, 1.0, target)
    columns = [np.interp(new, old, clip[:, i]) for i in range(clip.shape[1])]
    return np.stack(columns, axis=1).astype(np.float32)


def shift_on_screen(clip: np.ndarray, dx: float, dy: float) -> np.ndarray:
    moved = clip.copy()
    moved[:, -2] += dx
    moved[:, -1] += dy
    return moved


def gate_with(word: str, references: list[np.ndarray]) -> QualityGate:
    processed = [process_sequence(reference) for reference in references]
    return QualityGate(bank={word: processed})


def load_eval_module():
    spec = importlib.util.spec_from_file_location("eval_realtime_stream", EVAL_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    # Dataclasses resolve their annotations through sys.modules.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# =====================================
# 1. Config and reference bank
# =====================================


def test_references_directory_lives_in_config():
    assert config.WORDS_REFERENCES_DIR.is_absolute()
    assert config.WORDS_REFERENCES_DIR == config.DATA_DIR / "words" / "references"


def test_save_and_load_reference_round_trip(tmp_path):
    clip = sign_clip(seed=11)
    first = save_reference(clip, "salam", "tester", references_dir=tmp_path)
    second = save_reference(clip, "salam", "tester", references_dir=tmp_path)

    assert first.name == "tester_01.npy"
    assert second.name == "tester_02.npy"
    assert first.parent.name == "salam"

    stored = np.load(first, allow_pickle=False)
    assert stored.shape == (WORD_SEQ_LEN, WORD_FEATURE_DIM)
    assert len(load_word_references("salam", references_dir=tmp_path)) == 2

    bank = load_reference_bank(tmp_path)
    assert list(bank) == ["salam"]
    assert len(bank["salam"]) == 2
    assert load_reference_bank(tmp_path / "missing") == {}


def test_save_reference_refuses_a_static_clip(tmp_path):
    static = np.repeat(sign_clip(seed=3)[:1], 40, axis=0)
    with pytest.raises(ValueError):
        save_reference(static, "salam", "tester", references_dir=tmp_path)


# =====================================
# 2. Fast sanity checks
# =====================================


def test_fast_checks_reject_missing_hand():
    gate = QualityGate(bank={})
    verdict = gate.evaluate("salam", None)

    assert verdict.status == REJECT
    assert verdict.score == 0.0
    assert verdict.dtw_distance is None
    assert any("no frames" in reason for reason in verdict.reasons)


def test_fast_checks_reject_low_hand_presence():
    gate = QualityGate(bank={})
    clip = sign_clip(seed=5)
    verdict = gate.evaluate("salam", clip, total_frames=clip.shape[0] * 2)

    assert verdict.status == REJECT
    assert verdict.hand_presence_ratio == pytest.approx(0.5)
    assert any("hand visible" in reason for reason in verdict.reasons)


def test_fast_checks_reject_a_static_clip():
    gate = QualityGate(bank={})
    static = np.repeat(sign_clip(seed=7)[:1], 40, axis=0)
    verdict = gate.evaluate("salam", static)

    assert verdict.status == REJECT
    assert any("almost no motion" in reason for reason in verdict.reasons)


def test_fast_checks_reject_a_short_clip():
    gate = QualityGate(bank={})
    verdict = gate.evaluate("salam", sign_clip(seed=9, frames=5))

    assert verdict.status == REJECT
    assert any("too short" in reason for reason in verdict.reasons)


def test_fast_checks_accept_without_references():
    gate = QualityGate(bank={})
    verdict = gate.evaluate("salam", sign_clip(seed=13))

    assert verdict.status == ACCEPT
    assert verdict.reference_count == 0
    assert verdict.dtw_distance is None
    assert any("fast checks only" in reason for reason in verdict.reasons)


# =====================================
# 3. DTW behaviour
# =====================================


def test_sakoe_chiba_band_covers_length_difference():
    assert sakoe_chiba_band(30, 30) == 6
    assert sakoe_chiba_band(30, 60) == 30
    with pytest.raises(ValueError):
        sakoe_chiba_band(0, 30)


def test_dtw_is_zero_for_identical_and_symmetric():
    features = prepare_dtw_features(sign_clip(seed=21))

    assert dtw_distance(features, features) == pytest.approx(0.0)
    left = prepare_dtw_features(sign_clip(seed=21))
    right = prepare_dtw_features(sign_clip(seed=22))
    assert dtw_distance(left, right) == pytest.approx(dtw_distance(right, left))


def test_wrist_features_are_motion_not_absolute_position():
    clip = sign_clip(seed=23)
    features = prepare_dtw_features(clip)

    assert features.shape == clip.shape
    # Constant screen offset disappears from the wrist columns (float32 noise aside).
    moved = prepare_dtw_features(shift_on_screen(clip, 0.25, -0.2))
    assert np.allclose(features[:, -2:], moved[:, -2:], atol=1e-5)
    # The shape columns are untouched.
    assert np.allclose(features[:, :SHAPE_DIM], clip[:, :SHAPE_DIM])


def test_dtw_accepts_a_slower_recording():
    reference = sign_clip(seed=31)
    gate = gate_with("salam", [reference])

    verdict = gate.evaluate("salam", time_warp(reference, 1.7))

    assert verdict.status == ACCEPT
    assert verdict.score > 80.0
    assert verdict.dtw_distance is not None


def test_dtw_accepts_the_same_sign_elsewhere_on_screen():
    reference = sign_clip(seed=33)
    gate = gate_with("salam", [reference])

    verdict = gate.evaluate("salam", shift_on_screen(reference, 0.22, -0.18))

    assert verdict.status == ACCEPT
    assert verdict.score > 90.0


def test_dtw_rejects_another_word_and_random_motion():
    gate = gate_with("salam", [sign_clip(seed=41)])

    other_word = gate.evaluate("salam", sign_clip(seed=42))
    random_motion = gate.evaluate(
        "salam", np.random.default_rng(43).normal(0.0, 0.3, size=(45, WORD_FEATURE_DIM))
    )

    assert other_word.status == REJECT
    assert random_motion.status == REJECT
    assert other_word.score < 20.0


def test_dtw_uses_the_closest_references():
    reference = sign_clip(seed=51)
    variant = time_warp(reference, 1.1) + np.float32(0.01)
    gate = QualityGate(
        bank={"salam": [process_sequence(reference), process_sequence(variant)]}
    )

    verdict = gate.evaluate("salam", time_warp(reference, 1.2))

    assert verdict.reference_count == 2
    assert verdict.status == ACCEPT


# =====================================
# 4. Threshold calibration
# =====================================


def test_calibration_from_genuine_and_impostor_distances():
    thresholds = calibrate_thresholds(
        genuine=[0.20, 0.30, 0.40],
        impostor=[1.00, 1.20, 1.50],
    )

    assert thresholds.calibrated
    assert thresholds.genuine_samples == 3
    assert thresholds.impostor_samples == 3
    assert 0.35 <= thresholds.accept < thresholds.reject <= 1.00
    assert thresholds.status_for(0.2) == ACCEPT
    assert thresholds.status_for(0.7) == REVIEW
    assert thresholds.status_for(1.4) == REJECT


def test_calibration_falls_back_to_defaults_with_one_reference():
    thresholds = calibrate_thresholds(genuine=[], impostor=[1.0])

    assert thresholds == DEFAULT_THRESHOLDS
    assert not thresholds.calibrated
    assert thresholds.accept == DEFAULT_THRESHOLDS.accept
    assert thresholds.reject == DEFAULT_THRESHOLDS.reject


def test_calibration_without_impostors_keeps_a_gap():
    thresholds = calibrate_thresholds(genuine=[0.2, 0.25])

    assert thresholds.reject > thresholds.accept
    assert thresholds.reject >= thresholds.accept * 1.35
    assert thresholds.accept <= thresholds.reject * 0.6


def test_thresholds_from_a_reference_bank(tmp_path):
    for index in range(3):
        save_reference(sign_clip(seed=61, wave=0.05 + 0.01 * index), "salam", "tester", references_dir=tmp_path)
        save_reference(sign_clip(seed=62), "thank_you", "tester", references_dir=tmp_path)

    bank = load_reference_bank(tmp_path)
    thresholds = calibrate_word_thresholds(bank, "salam")

    assert thresholds.calibrated
    assert thresholds.genuine_samples > 0
    assert thresholds.impostor_samples > 0
    assert thresholds.accept < thresholds.reject


def test_distance_to_score_is_monotonic_and_clipped():
    assert distance_to_score(0.0, 1.0) == pytest.approx(100.0)
    assert distance_to_score(0.5, 1.0) == pytest.approx(50.0)
    assert distance_to_score(1.0, 1.0) == pytest.approx(0.0)
    assert distance_to_score(3.0, 1.0) == pytest.approx(0.0)
    assert distance_to_score(float("inf"), 1.0) == pytest.approx(0.0)


def test_status_bands():
    thresholds = DistanceThresholds(accept=0.4, reject=0.9)

    assert thresholds.status_for(0.1) == ACCEPT
    assert thresholds.status_for(0.4) == ACCEPT
    assert thresholds.status_for(0.6) == REVIEW
    assert thresholds.status_for(0.9) == REJECT
    assert thresholds.status_for(float("inf")) == REJECT


# =====================================
# 5. Collector wiring
# =====================================


def test_review_quality_verdict_decides_whether_to_save():
    collect = importlib.import_module("4_collect_words")

    asked = []

    def refuse(prompt):
        asked.append(prompt)
        return ""

    def accept(prompt):
        asked.append(prompt)
        return "y"

    from src.data.quality_gate import QualityVerdict

    accepted = QualityVerdict(ACCEPT, 91.0, 0.1, 1.0, ["ok"], 1)
    review = QualityVerdict(REVIEW, 45.0, 0.6, 1.0, ["dtw 0.6"], 1)
    rejected = QualityVerdict(REJECT, 0.0, 2.0, 1.0, ["dtw 2.0"], 1)

    assert collect.review_quality_verdict(accepted, ask=refuse) is True
    assert asked == []

    assert collect.review_quality_verdict(review, ask=refuse) is False
    assert collect.review_quality_verdict(review, ask=accept) is True
    assert len(asked) == 2

    assert collect.review_quality_verdict(rejected, ask=accept) is False
    assert len(asked) == 2


def test_collector_cli_exposes_gate_flags():
    collect = importlib.import_module("4_collect_words")
    parser = collect.build_arg_parser()

    plain = parser.parse_args([])
    assert plain.quality_gate is False
    assert plain.save_reference is False
    assert plain.camera == 0

    gated = parser.parse_args(
        ["--subject", "tester", "--words", "salam", "--reps", "8", "--quality-gate", "--save-reference"]
    )
    assert gated.quality_gate is True
    assert gated.save_reference is True
    assert gated.reps == 8


def test_collect_words_accepts_the_gate_arguments():
    import inspect

    collect = importlib.import_module("4_collect_words")
    signature = inspect.signature(collect.collect_words)

    assert "quality_gate" in signature.parameters
    assert "save_references" in signature.parameters
    assert signature.parameters["quality_gate"].default is None
    assert signature.parameters["save_references"].default is False


# =====================================
# 6. Real-world stream evaluation
# =====================================


def test_metrics_are_exact_on_a_known_stream():
    ev = load_eval_module()
    segments = [
        ev.Segment("salam", 5.0, 7.0),
        ev.Segment("thank_you", 20.0, 22.0),
        ev.Segment("no", 40.0, 42.0),
    ]
    detections = [
        ev.Detection("salam", 7.2, 0.9),
        ev.Detection("thank_you", 22.5, 0.8),
        ev.Detection("ok", 30.0, 0.7),
        ev.Detection("no", 42.3, 0.9),
    ]

    metrics = ev.compute_metrics(detections, segments, duration_s=60.0)

    assert metrics["matched"] == 3
    assert metrics["missed"] == 0
    assert metrics["false_triggers"] == 1
    assert metrics["stream_recall"] == 1.0
    assert metrics["stream_precision"] == 0.75
    assert metrics["false_triggers_per_min"] == 1.0
    assert metrics["mean_latency_s"] == pytest.approx(round((2.2 + 2.5 + 2.3) / 3, 3))
    assert metrics["per_word"]["ok"]["false_triggers"] == 1
    assert metrics["per_word"]["salam"]["recall"] == 1.0


def test_missed_segments_and_tolerance():
    ev = load_eval_module()
    segments = [ev.Segment("salam", 5.0, 7.0), ev.Segment("no", 20.0, 22.0)]

    missed = ev.compute_metrics([ev.Detection("salam", 7.1, 0.9)], segments, duration_s=120.0)
    assert missed["stream_recall"] == 0.5
    assert missed["false_triggers_per_min"] == 0.0

    late = ev.compute_metrics(
        [ev.Detection("no", 24.0, 0.9)], segments, duration_s=120.0, tolerance_s=0.5
    )
    assert late["stream_recall"] == 0.0
    assert late["false_triggers"] == 1
    assert late["false_triggers_per_min"] == pytest.approx(0.5)


def test_synthetic_stream_runs_end_to_end(tmp_path):
    ev = load_eval_module()
    words = ["salam", "thank_you", "no"]
    stream = ev.build_synthetic_stream(words=words, fps=30.0, repetitions=2)
    estimator = ev.build_prototype_estimator(words=words, fps=30.0)

    detections = ev.run_stream(stream.frames, estimator, fps=stream.fps)
    metrics = ev.compute_metrics(
        detections,
        stream.segments,
        duration_s=len(stream.frames) / stream.fps,
        tolerance_s=1.5,
    )

    assert len(stream.segments) == 6
    assert metrics["stream_recall"] >= 0.8
    assert metrics["false_triggers_per_min"] <= 4.0
    assert metrics["mean_latency_s"] is not None
    assert set(metrics["per_word"]) == set(words)

    json_path, md_path = ev.write_reports(metrics, tmp_path, tag="pytest", source="synthetic")
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["stream_recall"] == metrics["stream_recall"]
    assert "Stream recall" in md_path.read_text(encoding="utf-8")


def test_cli_synthetic_mode_writes_reports(tmp_path):
    ev = load_eval_module()

    exit_code = ev.main(
        ["--synthetic", "--words", "salam,no", "--repetitions", "1", "--out-dir", str(tmp_path)]
    )

    assert exit_code == 0
    reports = sorted(tmp_path.glob("realtime_eval_synthetic_*.json"))
    assert reports
    payload = json.loads(reports[-1].read_text(encoding="utf-8"))
    assert payload["segments"] == 2
    assert payload["stream_recall"] >= 0.5


def test_timings_loader_reads_the_documented_format(tmp_path):
    ev = load_eval_module()
    path = tmp_path / "timings.json"
    path.write_text(
        json.dumps([{"word": "salam", "start_s": 5.0, "end_s": 7.2}]), encoding="utf-8"
    )

    segments = ev.load_timings(path)

    assert segments == [ev.Segment("salam", 5.0, 7.2)]

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([{"word": "salam", "start_s": 7.0, "end_s": 5.0}]), encoding="utf-8")
    with pytest.raises(ValueError):
        ev.load_timings(bad)
