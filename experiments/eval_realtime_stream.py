"""
experiments/eval_realtime_stream.py
===================================
تقييم واقعي للبث المستمر (Real-World Stream Evaluation) — المرحلة الخامسة.

The tracker and the words model are scored the way the app uses them: one long
stream fed frame by frame, not a folder of clean 30-frame clips. A timing file
marks where each signed word really happened, and the script reports recall,
precision, false triggers per minute and latency.

Run:

    python experiments/eval_realtime_stream.py --synthetic
    python experiments/eval_realtime_stream.py --npy stream.npy --timings stream.json --fps 30
    python experiments/eval_realtime_stream.py --video clip.mp4 --timings clip.json

Reports are written to ``experiments/reports/`` (generated output, not source).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import (  # noqa: E402
    WORD_FEATURE_DIM,
    WORDS_MODEL_PATH,
    WORD_TO_ARABIC,
)
from src.engine.word_tracker import WordWindowTracker  # noqa: E402
from src.models.word_classifier import WordSignClassifier  # noqa: E402

DEFAULT_OUTPUT_DIR = ROOT_DIR / "experiments" / "reports"
DEFAULT_FPS = 30.0
DEFAULT_TOLERANCE_S = 1.5
DEFAULT_WORDS = ("salam", "thank_you", "good_morning", "my_name", "no", "ok")
SYNTHETIC_SEED = 2026
SYNTHETIC_SIGN_SECONDS = 2.2
SYNTHETIC_GAP_SECONDS = 1.2
SYNTHETIC_BURST_SECONDS = 1.5
SYNTHETIC_BURSTS = 3


# =====================================
# 1. Data structures
# =====================================


@dataclass(frozen=True)
class Segment:
    """Ground truth: the word was signed between ``start_s`` and ``end_s``."""

    word: str
    start_s: float
    end_s: float


@dataclass(frozen=True)
class Detection:
    """One trigger from the tracker during the stream."""

    word: str
    time_s: float
    confidence: float = 0.0


@dataclass(frozen=True)
class StreamMatch:
    segment_index: int
    detection_index: int
    latency_s: float


@dataclass
class SyntheticStream:
    frames: np.ndarray
    segments: list[Segment]
    fps: float


# =====================================
# 2. Loading a stream and its timings
# =====================================


def load_timings(path: str | Path) -> list[Segment]:
    """Read ``[{"word": "salam", "start_s": 5.0, "end_s": 7.2}, ...]``."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("Timings file must contain a list of segments.")

    segments: list[Segment] = []
    for item in raw:
        word = str(item["word"]).strip()
        start_s = float(item["start_s"])
        end_s = float(item["end_s"])
        if not word:
            raise ValueError("Every timing segment needs a word.")
        if end_s <= start_s:
            raise ValueError(f"Segment '{word}' ends before it starts.")
        segments.append(Segment(word=word, start_s=start_s, end_s=end_s))
    return segments


def load_npy_stream(path: str | Path) -> np.ndarray:
    """Read a long (T, 65) frame stream recorded earlier."""
    frames = np.load(path, allow_pickle=False)
    if frames.ndim != 2 or frames.shape[1] != WORD_FEATURE_DIM:
        raise ValueError(
            f"Expected a (T, {WORD_FEATURE_DIM}) stream, got {frames.shape}."
        )
    return frames.astype(np.float32, copy=False)


def load_video_stream(path: str | Path) -> tuple[list[np.ndarray | None], float]:
    """Extract one (65,) vector per video frame; ``None`` where no hand was found."""
    import cv2

    from src.vision.hand_extractor import HandExtractor

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {path}")

    fps = float(capture.get(cv2.CAP_PROP_FPS) or DEFAULT_FPS)
    frames: list[np.ndarray | None] = []
    try:
        with HandExtractor(static_mode=False) as extractor:
            while True:
                ok, frame = capture.read()
                if not ok or frame is None:
                    break
                frames.append(extractor.extract_word_frame(frame))
    finally:
        capture.release()
    return frames, fps


def load_words_estimator(path: str | Path = WORDS_MODEL_PATH) -> WordSignClassifier:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Words model not found: {path}")
    return WordSignClassifier.load(path)


# =====================================
# 3. Running the stream through the tracker
# =====================================


def run_stream(
    frames: Sequence[np.ndarray | None],
    estimator: Any,
    fps: float = DEFAULT_FPS,
    tracker: WordWindowTracker | None = None,
) -> list[Detection]:
    """Feed a whole stream frame by frame and collect every trigger."""
    tracker = tracker if tracker is not None else WordWindowTracker()
    tracker.set_fps(fps)

    detections: list[Detection] = []
    for index, frame in enumerate(frames):
        vector = None if frame is None else np.asarray(frame, dtype=np.float32).reshape(-1)
        label, _arabic, confidence, triggered = tracker.push_and_maybe_predict(
            vector, estimator
        )
        if triggered and label:
            detections.append(
                Detection(word=label, time_s=index / fps, confidence=float(confidence))
            )
    return detections


# =====================================
# 4. Metrics
# =====================================


def match_segments(
    detections: Sequence[Detection],
    segments: Sequence[Segment],
    tolerance_s: float = DEFAULT_TOLERANCE_S,
) -> tuple[list[StreamMatch], list[int]]:
    """Pair each ground-truth segment with its earliest unused matching trigger.

    A trigger counts for a segment when the word matches and it lands inside the
    segment plus/minus ``tolerance_s`` (the allowance for a late detection).
    """
    used: set[int] = set()
    matches: list[StreamMatch] = []

    for segment_index, segment in enumerate(segments):
        candidates = [
            index
            for index, detection in enumerate(detections)
            if index not in used
            and detection.word == segment.word
            and segment.start_s - tolerance_s <= detection.time_s <= segment.end_s + tolerance_s
        ]
        if not candidates:
            continue
        best = min(candidates, key=lambda index: detections[index].time_s)
        used.add(best)
        matches.append(
            StreamMatch(
                segment_index=segment_index,
                detection_index=best,
                latency_s=detections[best].time_s - segment.start_s,
            )
        )

    unmatched = [index for index in range(len(detections)) if index not in used]
    return matches, unmatched


def compute_metrics(
    detections: Sequence[Detection],
    segments: Sequence[Segment],
    duration_s: float,
    tolerance_s: float = DEFAULT_TOLERANCE_S,
) -> dict:
    """Recall, precision, false triggers per minute, latency, and per-word detail."""
    matches, unmatched = match_segments(detections, segments, tolerance_s)
    matched_segment_indexes = {match.segment_index for match in matches}
    unmatched_set = set(unmatched)

    minutes = max(float(duration_s) / 60.0, 1e-9)
    latencies = [match.latency_s for match in matches]

    words = sorted({segment.word for segment in segments} | {det.word for det in detections})
    per_word: dict[str, dict] = {}
    for word in words:
        word_segments = [i for i, seg in enumerate(segments) if seg.word == word]
        word_matched = [i for i in word_segments if i in matched_segment_indexes]
        word_detections = [i for i, det in enumerate(detections) if det.word == word]
        word_false = [i for i in word_detections if i in unmatched_set]
        word_latencies = [
            match.latency_s for match in matches if segments[match.segment_index].word == word
        ]
        per_word[word] = {
            "arabic": WORD_TO_ARABIC.get(word, word),
            "segments": len(word_segments),
            "matched": len(word_matched),
            "recall": round(len(word_matched) / len(word_segments), 3)
            if word_segments
            else 0.0,
            "detections": len(word_detections),
            "false_triggers": len(word_false),
            "mean_latency_s": round(float(np.mean(word_latencies)), 3)
            if word_latencies
            else None,
        }

    return {
        "stream_duration_s": round(float(duration_s), 2),
        "tolerance_s": float(tolerance_s),
        "segments": len(segments),
        "detections": len(detections),
        "matched": len(matches),
        "missed": len(segments) - len(matches),
        "false_triggers": len(unmatched),
        "false_triggers_per_min": round(len(unmatched) / minutes, 3),
        "stream_recall": round(len(matches) / len(segments), 3) if segments else 0.0,
        "stream_precision": round(len(matches) / len(detections), 3)
        if detections
        else 0.0,
        "mean_latency_s": round(float(np.mean(latencies)), 3) if latencies else None,
        "per_word": per_word,
    }


# =====================================
# 5. Synthetic stream (no video needed)
# =====================================


def _word_template(word: str, frames: int, rng: np.random.Generator) -> np.ndarray:
    """A smooth, word-specific hand trajectory: animated shape plus a wrist path."""
    t = np.linspace(0.0, 1.0, frames)

    shape_base = rng.normal(0.0, 0.35, size=(1, WORD_FEATURE_DIM - 2))
    shape_wave = rng.normal(0.0, 0.05, size=(1, WORD_FEATURE_DIM - 2))
    shape_turns = 1.0 + rng.integers(0, 3)
    shape = shape_base + shape_wave * np.sin(
        2.0 * np.pi * shape_turns * t[:, None] + rng.uniform(0.0, 2.0 * np.pi)
    )

    phase = rng.uniform(0.0, 2.0 * np.pi)
    turns = 1.0 + 0.5 * rng.integers(0, 3)
    radius = 0.18 + 0.06 * rng.random()
    wrist_x = 0.5 + radius * np.sin(2.0 * np.pi * turns * t + phase)
    wrist_y = 0.5 + radius * np.cos(2.0 * np.pi * turns * t + phase)
    wrist = np.stack([wrist_x, wrist_y], axis=1)
    return np.concatenate([shape, wrist], axis=1).astype(np.float32)


def _synthetic_templates(
    words: Sequence[str], frames: int, seed: int
) -> dict[str, np.ndarray]:
    """The clean trajectory of each word, built once so clips and prototypes agree."""
    rng = np.random.default_rng(seed)
    return {word: _word_template(word, frames, rng) for word in words}


def _silence(frames: int, anchor: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Static frames with the same pose plus a little camera jitter."""
    jitter = rng.normal(0.0, 0.0005, size=(frames, WORD_FEATURE_DIM)).astype(np.float32)
    return np.repeat(anchor[None, :], frames, axis=0) + jitter


def build_synthetic_stream(
    words: Sequence[str] = DEFAULT_WORDS,
    fps: float = DEFAULT_FPS,
    repetitions: int = 2,
    seed: int = SYNTHETIC_SEED,
) -> SyntheticStream:
    """Signals + silence + unlabelled random motion, for a quick end-to-end check."""
    rng = np.random.default_rng(seed)
    sign_frames = int(SYNTHETIC_SIGN_SECONDS * fps)
    gap_frames = int(SYNTHETIC_GAP_SECONDS * fps)
    burst_frames = int(SYNTHETIC_BURST_SECONDS * fps)

    templates = _synthetic_templates(words, sign_frames, seed)
    rest_pose = np.concatenate(
        [np.zeros(WORD_FEATURE_DIM - 2, dtype=np.float32), np.array([0.5, 0.5], np.float32)]
    )

    chunks: list[np.ndarray] = []
    segments: list[Segment] = []
    cursor = 0

    def append(chunk: np.ndarray) -> None:
        nonlocal cursor
        chunks.append(chunk)
        cursor += chunk.shape[0]

    append(_silence(gap_frames, rest_pose, rng))

    for _ in range(max(1, repetitions)):
        for word in words:
            start_frame = cursor
            clip = templates[word] + rng.normal(
                0.0, 0.03, size=templates[word].shape
            ).astype(np.float32)
            append(clip)
            segments.append(
                Segment(
                    word=word,
                    start_s=start_frame / fps,
                    end_s=cursor / fps,
                )
            )
            append(_silence(gap_frames, templates[word][-1], rng))

    for _ in range(SYNTHETIC_BURSTS):
        # Random motion is intentionally not labelled: it should not trigger.
        append(_word_template("__burst__", burst_frames, rng))
        append(_silence(gap_frames, rest_pose, rng))

    return SyntheticStream(
        frames=np.concatenate(chunks, axis=0).astype(np.float32),
        segments=segments,
        fps=fps,
    )


class PrototypeEstimator:
    """Nearest-prototype classifier for the synthetic stream (NumPy only)."""

    def __init__(self, prototypes: dict[str, np.ndarray], temperature: float = 0.12):
        self.classes_ = np.array(sorted(prototypes))
        self._prototypes = np.stack([prototypes[word] for word in self.classes_])
        self.temperature = float(temperature)

    def predict_proba(self, batch: np.ndarray) -> np.ndarray:
        rows = []
        for sample in np.asarray(batch, dtype=np.float64):
            distances = np.array(
                [np.mean(np.abs(sample - prototype)) for prototype in self._prototypes]
            )
            logits = -distances / self.temperature
            logits -= logits.max()
            weights = np.exp(logits)
            rows.append(weights / weights.sum())
        return np.array(rows)

    def predict(self, batch: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(batch), axis=1)]


def build_prototype_estimator(
    words: Sequence[str] = DEFAULT_WORDS,
    fps: float = DEFAULT_FPS,
    seed: int = SYNTHETIC_SEED,
) -> PrototypeEstimator:
    """One clean template per word, built the same way as the synthetic clips."""
    from src.vision.sequence_preprocessor import process_sequence

    rng = np.random.default_rng(seed + 1)
    sign_frames = int(SYNTHETIC_SIGN_SECONDS * fps)
    prototypes = {}
    for word, template in _synthetic_templates(words, sign_frames, seed).items():
        noisy = template + rng.normal(0.0, 0.02, size=template.shape).astype(np.float32)
        prototypes[word] = process_sequence(noisy)
    return PrototypeEstimator(prototypes)


# =====================================
# 6. Reports
# =====================================


def write_reports(
    metrics: dict,
    out_dir: str | Path = DEFAULT_OUTPUT_DIR,
    tag: str = "synthetic",
    source: str = "synthetic",
) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    payload = {"source": source, "tag": tag, "generated_at": datetime.now().isoformat(), **metrics}
    json_path = out_dir / f"realtime_eval_{tag}_{stamp}.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    latency = metrics.get("mean_latency_s")
    lines = [
        f"# Real-world stream evaluation — {tag}",
        "",
        f"- Generated: {payload['generated_at']}",
        f"- Source: {source}",
        f"- Stream: {metrics['stream_duration_s']} s, {metrics['segments']} signed segments",
        f"- Matching tolerance: ±{metrics['tolerance_s']} s",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Stream recall | {metrics['stream_recall']:.3f} |",
        f"| Stream precision | {metrics['stream_precision']:.3f} |",
        f"| False triggers per minute | {metrics['false_triggers_per_min']:.3f} |",
        f"| Mean latency (s) | {'-' if latency is None else f'{latency:.3f}'} |",
        f"| Matched / missed | {metrics['matched']} / {metrics['missed']} |",
        f"| Detections / false triggers | {metrics['detections']} / {metrics['false_triggers']} |",
        "",
        "| Word | Segments | Matched | Recall | Detections | False triggers | Mean latency (s) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for word, row in sorted(metrics["per_word"].items()):
        row_latency = row["mean_latency_s"]
        lines.append(
            f"| {word} | {row['segments']} | {row['matched']} | {row['recall']:.3f} | "
            f"{row['detections']} | {row['false_triggers']} | "
            f"{'-' if row_latency is None else f'{row_latency:.3f}'} |"
        )

    md_path = out_dir / f"realtime_eval_{tag}_{stamp}.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path


# =====================================
# 7. CLI
# =====================================


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate WordWindowTracker on a continuous sign stream."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic", action="store_true", help="generate a synthetic stream")
    source.add_argument("--npy", type=str, help="long (T, 65) frame stream")
    source.add_argument("--video", type=str, help="video file to extract hand frames from")

    parser.add_argument("--timings", type=str, help="JSON ground truth for --npy / --video")
    parser.add_argument("--fps", type=float, default=DEFAULT_FPS)
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE_S)
    parser.add_argument("--words", type=str, default=",".join(DEFAULT_WORDS))
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--tag", type=str, default="")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if args.synthetic:
        words = [word.strip() for word in args.words.split(",") if word.strip()]
        stream = build_synthetic_stream(
            words=words, fps=args.fps, repetitions=args.repetitions
        )
        estimator = build_prototype_estimator(words=words, fps=args.fps)
        frames: Sequence[np.ndarray | None] = list(stream.frames)
        segments = stream.segments
        fps = stream.fps
        source = f"synthetic ({len(words)} words, seed {SYNTHETIC_SEED})"
        tag = args.tag or "synthetic"
    elif args.npy:
        if not args.timings:
            raise SystemExit("--npy needs --timings with the ground-truth segments.")
        frames = list(load_npy_stream(args.npy))
        segments = load_timings(args.timings)
        estimator = load_words_estimator()
        fps = args.fps
        source = f"npy {args.npy}"
        tag = args.tag or "npy"
    else:
        if not args.timings:
            raise SystemExit("--video needs --timings with the ground-truth segments.")
        video_frames, video_fps = load_video_stream(args.video)
        frames = video_frames
        segments = load_timings(args.timings)
        estimator = load_words_estimator()
        fps = args.fps if args.fps != DEFAULT_FPS else video_fps
        source = f"video {args.video}"
        tag = args.tag or "video"

    detections = run_stream(frames, estimator, fps=fps)
    duration_s = len(frames) / fps if fps > 0 else 0.0
    metrics = compute_metrics(
        detections, segments, duration_s=duration_s, tolerance_s=args.tolerance
    )
    json_path, md_path = write_reports(metrics, args.out_dir, tag=tag, source=source)

    print(f"Stream : {metrics['stream_duration_s']} s @ {fps:.1f} fps ({source})")
    print(f"Recall : {metrics['stream_recall']:.3f}")
    print(f"Precision : {metrics['stream_precision']:.3f}")
    print(f"False triggers / min : {metrics['false_triggers_per_min']:.3f}")
    print(f"Mean latency : {metrics['mean_latency_s']} s")
    print(f"Report : {json_path}")
    print(f"Report : {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
