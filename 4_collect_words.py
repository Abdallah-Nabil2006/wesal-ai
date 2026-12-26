import argparse
import re
import time
from pathlib import Path

import cv2
import numpy as np

from src.config import WORD_FEATURE_DIM, WORD_TO_ARABIC, WORDS_RAW_DIR
from src.data.quality_gate import (
    ACCEPT,
    REVIEW,
    QualityGate,
    QualityVerdict,
    save_reference,
)
from src.vision.hand_extractor import HandExtractor

OFFICIAL_WORDS: dict[str, str] = dict(WORD_TO_ARABIC)

DEFAULT_OUTPUT_ROOT = WORDS_RAW_DIR
DEFAULT_REPS = 10
MIN_REPS = 8
MAX_REPS = 10
MIN_VALID_FRAMES = 10
MAX_RECORDING_SECONDS = 3.5


def sanitize_subject_id(value: str) -> str:
    """Validate and normalize subject identifier for safe filenames."""
    cleaned = value.strip().lower().replace(" ", "_")
    if not cleaned or not re.fullmatch(r"[a-z0-9_-]+", cleaned):
        raise ValueError(
            f"Invalid subject ID '{value}'. Use English letters, digits, '_' or '-'."
        )
    return cleaned


def parse_official_words(raw_words: str) -> list[str]:
    """Parse one or more official word keys (comma-separated) or 'all'."""
    cleaned = raw_words.strip().lower()
    if not cleaned:
        raise ValueError("Please enter at least one official word or 'all'.")

    if cleaned == "all":
        return list(OFFICIAL_WORDS.keys())

    selected: list[str] = []
    for part in cleaned.split(","):
        word = part.strip()
        if not word:
            continue
        if word not in OFFICIAL_WORDS:
            valid_list = ", ".join(OFFICIAL_WORDS.keys())
            raise ValueError(
                f"Unknown word '{word}'. Official words are: {valid_list}"
            )
        if word not in selected:
            selected.append(word)

    if not selected:
        raise ValueError("Please enter at least one official word.")
    return selected


def validate_word_sequence(
    frames: list[np.ndarray],
    expected_dim: int = WORD_FEATURE_DIM,
    min_frames: int = MIN_VALID_FRAMES,
) -> np.ndarray | None:
    """
    Validate a list of (65,) frame vectors and stack them into a 2D float32
    array of shape (T, 65) with at least min_frames and no NaN/Inf values.
    """
    if not frames or len(frames) < min_frames:
        return None

    valid_rows: list[np.ndarray] = []
    for vec in frames:
        if vec is None:
            continue
        arr = np.asarray(vec, dtype=np.float32)
        if arr.shape != (expected_dim,) or not np.all(np.isfinite(arr)):
            return None
        valid_rows.append(arr)

    if len(valid_rows) < min_frames:
        return None

    sequence = np.stack(valid_rows, axis=0).astype(np.float32, copy=False)
    if sequence.ndim != 2 or sequence.shape[1] != expected_dim:
        return None
    if not np.all(np.isfinite(sequence)):
        return None

    return sequence


def save_word_repetition(
    sequence: np.ndarray,
    output_root: Path,
    word: str,
    subject_id: str,
    rep_index: int,
) -> Path:
    """Save a validated (T, 65) repetition to data/words/raw/<word>/<subject>_<rep:02d>.npy."""
    if word not in OFFICIAL_WORDS:
        raise ValueError(f"Unsupported word '{word}'.")

    if (
        sequence is None
        or not isinstance(sequence, np.ndarray)
        or sequence.ndim != 2
        or sequence.shape[0] < MIN_VALID_FRAMES
        or sequence.shape[1] != WORD_FEATURE_DIM
        or not np.all(np.isfinite(sequence))
    ):
        raise ValueError("Refusing to save empty, short, or malformed sequence.")

    word_dir = Path(output_root) / word
    word_dir.mkdir(parents=True, exist_ok=True)
    file_path = word_dir / f"{subject_id}_{rep_index:02d}.npy"
    np.save(file_path, sequence.astype(np.float32, copy=False))
    return file_path


def find_next_rep_index(output_root: Path, word: str, subject_id: str) -> int:
    """Return the next available 1-based repetition index for subject and word."""
    word_dir = Path(output_root) / word
    if not word_dir.exists():
        return 1

    rep = 1
    while (word_dir / f"{subject_id}_{rep:02d}.npy").exists():
        rep += 1
    return rep


def review_quality_verdict(verdict: QualityVerdict, ask=input) -> bool:
    """Print a quality verdict and decide whether the repetition gets saved."""
    if verdict.status == ACCEPT:
        print(f"[Gate] ACCEPT | score {verdict.score:.1f}/100")
        return True

    detail = " | ".join(verdict.reasons)
    if verdict.status == REVIEW:
        print(f"[Gate] REVIEW | score {verdict.score:.1f}/100 | {detail}")
        answer = ask("Save this repetition anyway? [y/N]: ")
        return str(answer).strip().lower() in {"y", "yes"}

    print(f"[Gate] REJECT | {detail}")
    return False


def draw_clean_hud(
    frame: np.ndarray,
    word: str,
    rep_num: int,
    target_reps: int,
    state: str,
    frame_count: int,
    hand_detected: bool,
    elapsed_sec: float = 0.0,
) -> None:
    """Render a clean, non-overlapping OpenCV HUD without any trackbars or sliders."""
    h, w = frame.shape[:2]
    header_h = 118
    cv2.rectangle(frame, (0, 0), (w, header_h), (22, 22, 22), -1)

    hand_label = "HAND: OK" if hand_detected else "HAND: MISSING"
    hand_color = (0, 220, 0) if hand_detected else (0, 0, 255)
    (badge_w, _), _ = cv2.getTextSize(hand_label, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
    cv2.putText(
        frame,
        hand_label,
        (max(15, w - badge_w - 15), 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        hand_color,
        2,
    )

    cv2.putText(
        frame,
        f"Word: {word} | Rep: {rep_num}/{target_reps}",
        (15, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
    )

    if state == "RECORDING":
        state_color = (50, 50, 255)
        status_line = (
            f"Status: RECORDING ({elapsed_sec:.1f}/{MAX_RECORDING_SECONDS:.1f}s) "
            f"| Frames: {frame_count}"
        )
    else:
        state_color = (0, 230, 180)
        status_line = f"Status: READY | Frames: {frame_count}"

    cv2.putText(
        frame,
        status_line,
        (15, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        state_color,
        2,
    )

    cv2.putText(
        frame,
        "[SPACE] Start/Stop   [D] Delete & Redo Last   [Q] Quit",
        (15, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (210, 210, 210),
        1,
    )

    border_color = (50, 50, 255) if state == "RECORDING" else hand_color
    cv2.rectangle(frame, (0, header_h), (w - 1, h - 1), border_color, 3)


def collect_words(
    words: list[str],
    subject_id: str,
    reps_per_word: int = DEFAULT_REPS,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    camera_index: int = 0,
    max_duration_sec: float = MAX_RECORDING_SECONDS,
    quality_gate: QualityGate | None = None,
    save_references: bool = False,
    ask=input,
) -> list[Path]:
    """
    Interactively collect 8-10 repetitions per official word and save each
    repetition as an independent (T, 65) float32 .npy array.

    With ``quality_gate`` set, every repetition is judged before it is saved;
    with ``save_references`` the accepted ones also join the golden reference bank.
    """
    if not (MIN_REPS <= reps_per_word <= MAX_REPS):
        raise ValueError(
            f"reps_per_word must be between {MIN_REPS} and {MAX_REPS}, got {reps_per_word}."
        )

    for word in words:
        if word not in OFFICIAL_WORDS:
            raise ValueError(f"Unsupported official word: '{word}'.")

    saved_files: list[Path] = []

    with HandExtractor(static_mode=False) as extractor:
        cap = cv2.VideoCapture(camera_index)
        try:
            if not cap.isOpened():
                raise RuntimeError(
                    f"Unable to open camera (index={camera_index}). Check camera connection."
                )

            for word in words:
                base_rep_index = find_next_rep_index(output_root, word, subject_id)
                rep = 1
                state = "READY"
                record_start = 0.0
                frame_buffer: list[np.ndarray] = []
                word_saved_paths: list[Path] = []
                captured_frames = 0

                def finish_rep(sequence: np.ndarray, captured: int) -> Path | None:
                    """Run the quality gate, then save the repetition if it survives."""
                    if quality_gate is not None:
                        verdict = quality_gate.evaluate(
                            word, sequence, total_frames=captured
                        )
                        if not review_quality_verdict(verdict, ask=ask):
                            print(f"[Gate] Rep {rep} not saved. Please repeat the sign.")
                            return None

                    out_path = save_word_repetition(
                        sequence=sequence,
                        output_root=output_root,
                        word=word,
                        subject_id=subject_id,
                        rep_index=base_rep_index + rep - 1,
                    )
                    print(f"[Saved] {out_path} | shape={sequence.shape}")

                    if save_references:
                        ref_path = save_reference(sequence, word, subject_id)
                        print(f"[Reference] {ref_path}")
                        if quality_gate is not None:
                            quality_gate.reload()
                    return out_path

                print(
                    f"\n--- Word: {word} ({OFFICIAL_WORDS[word]}) | Target: {reps_per_word} reps ---"
                )

                while rep <= reps_per_word:
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        raise RuntimeError("Failed to read frame from camera stream.")

                    if camera_index == 0:
                        frame = cv2.flip(frame, 1)

                    features = extractor.extract_word_frame(frame)
                    hand_detected = features is not None
                    now = time.monotonic()
                    elapsed = (now - record_start) if state == "RECORDING" else 0.0

                    if state == "RECORDING":
                        captured_frames += 1
                        if hand_detected:
                            frame_buffer.append(features)

                        if elapsed >= max_duration_sec:
                            seq = validate_word_sequence(frame_buffer)
                            if seq is None:
                                print(
                                    f"[Warning] Rep {rep} had too few valid hand frames "
                                    f"({len(frame_buffer)} < {MIN_VALID_FRAMES}). Please repeat."
                                )
                            else:
                                out_path = finish_rep(seq, captured_frames)
                                if out_path is not None:
                                    saved_files.append(out_path)
                                    word_saved_paths.append(out_path)
                                    rep += 1
                            state = "READY"
                            frame_buffer = []
                            captured_frames = 0
                            elapsed = 0.0

                    draw_clean_hud(
                        frame=frame,
                        word=word,
                        rep_num=base_rep_index + rep - 1,
                        target_reps=reps_per_word,
                        state=state,
                        frame_count=len(frame_buffer),
                        hand_detected=hand_detected,
                        elapsed_sec=elapsed,
                    )
                    cv2.imshow("Wesal AI - Word Data Collector", frame)

                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        print("[Quit] Safely exiting word collector.")
                        return saved_files

                    elif key == ord(" "):
                        if state == "READY":
                            if not hand_detected:
                                print(
                                    "[Warning] Hand not detected. Show your hand clearly before starting."
                                )
                            else:
                                state = "RECORDING"
                                record_start = now
                                frame_buffer = [features]
                                captured_frames = 1
                        elif state == "RECORDING":
                            seq = validate_word_sequence(frame_buffer)
                            if seq is None:
                                print(
                                    f"[Warning] Rep {rep} invalid or too short "
                                    f"({len(frame_buffer)} < {MIN_VALID_FRAMES} frames). Please repeat."
                                )
                            else:
                                out_path = finish_rep(seq, captured_frames)
                                if out_path is not None:
                                    saved_files.append(out_path)
                                    word_saved_paths.append(out_path)
                                    rep += 1
                            state = "READY"
                            frame_buffer = []
                            captured_frames = 0

                    elif key in (ord("d"), ord("D")):
                        if state == "RECORDING":
                            frame_buffer = []
                            state = "READY"
                            print(f"[Reset] Discarded active recording for rep {rep}.")
                        elif word_saved_paths and rep > 1:
                            last_file = word_saved_paths.pop()
                            if last_file in saved_files:
                                saved_files.remove(last_file)
                            if last_file.exists():
                                last_file.unlink()
                            rep -= 1
                            print(f"[Deleted] Removed {last_file}. Ready to redo rep {rep}.")
                        else:
                            print("[Info] No previous repetition to delete for this word.")
        finally:
            cap.release()
            cv2.destroyAllWindows()

    return saved_files


def build_arg_parser() -> argparse.ArgumentParser:
    """Optional flags; anything left out is still asked interactively."""
    parser = argparse.ArgumentParser(
        description="Collect word sign repetitions for Wesal AI."
    )
    parser.add_argument("--subject", help="subject id (English letters, digits, _ or -)")
    parser.add_argument("--words", help="comma-separated word keys, or 'all'")
    parser.add_argument(
        "--reps",
        type=int,
        default=None,
        help=f"repetitions per word [{MIN_REPS}-{MAX_REPS}]",
    )
    parser.add_argument("--camera", type=int, default=0, help="camera index")
    parser.add_argument(
        "--quality-gate",
        action="store_true",
        help="judge every repetition before saving it",
    )
    parser.add_argument(
        "--save-reference",
        action="store_true",
        help="also store accepted repetitions as golden references (turns the gate on)",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)

    print("=== Wesal AI - Dynamic Word Data Collector ===")
    print("Official words:")
    for key, arabic in OFFICIAL_WORDS.items():
        print(f"  - {key:<14} : {arabic}")

    try:
        if args.subject:
            subject_id = sanitize_subject_id(args.subject)
        else:
            subject_id = sanitize_subject_id(
                input("\n1. Enter subject ID in English (e.g., mohamed, abdallah): ")
            )

        if args.words:
            words = parse_official_words(args.words)
        else:
            words = parse_official_words(
                input(
                    "2. Enter word key(s) comma-separated, or 'all' (e.g., salam, thank_you): "
                )
            )

        if args.reps is not None:
            reps = args.reps
        else:
            raw_reps = input(
                f"3. Repetitions per word [{MIN_REPS}-{MAX_REPS}] (default {DEFAULT_REPS}): "
            ).strip()
            reps = int(raw_reps) if raw_reps else DEFAULT_REPS

        gate = None
        if args.quality_gate or args.save_reference:
            gate = QualityGate()
            print(f"[Gate] on | references: {gate.references_dir}")
            if not gate.bank:
                print(
                    "[Gate] no golden references yet: fast checks only until some are saved."
                )
            if args.save_reference:
                print("[Gate] accepted repetitions also become golden references.")

        saved = collect_words(
            words=words,
            subject_id=subject_id,
            reps_per_word=reps,
            camera_index=args.camera,
            quality_gate=gate,
            save_references=args.save_reference,
        )
        print(f"\nCompleted. Total valid repetitions saved: {len(saved)}")
    except (ValueError, RuntimeError) as err:
        print(f"[Error] {err}")


if __name__ == "__main__":
    main()
