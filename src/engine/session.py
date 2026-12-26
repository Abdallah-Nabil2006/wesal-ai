"""
src/engine/session.py
=====================
المحرك الأساسي ``WesalEngine`` — يغلّف تحميل النماذج، استخراج اليد، تتبع
الحروف والكلمات، وخدمات الصوت (TTS / STT) بدون أي اعتماد على نوافذ OpenCV
أو إدخال المستخدم.
"""

from __future__ import annotations

import time
from typing import Any

from sklearn.ensemble import ExtraTreesClassifier

from src.audio.stt import ArabicSTT, STTResult
from src.audio.tts import ArabicTTS
from src.config import ARABIC_TO_FOLDER, FOLDER_TO_ARABIC, IDLE_LABELS
from src.engine.readiness import LETTERS_MODEL_PATH, WORDS_MODEL_PATH
from src.engine.state import AppState, FrameSnapshot
from src.engine.word_tracker import WordWindowTracker, _build_word_frame_features
from src.models.static_classifier import StaticSignClassifier
from src.models.word_classifier import WordSignClassifier
from src.nlp.deduplicator import Deduplicator
from src.nlp.spell_corrector import ArabicSpellCorrector
from src.vision.hand_extractor import HandExtractor

_UNSET: Any = object()


def make_stt_callback(state: AppState):
    """إنشاء callback آمن للخيوط لتحديث حالة STT عند وصول نتيجة أو خطأ."""

    def on_stt_result(result: STTResult) -> None:
        if result.success and result.text:
            state.set_stt_result(
                text=result.text,
                status=f"[STT {result.confidence:.0%}] المتحدث: {result.text}",
                is_error=False,
            )
        else:
            err_msg = result.error or "[STT] لم يتم التعرف على الكلام."
            state.set_stt_result(text=None, status=err_msg, is_error=True)

    return on_stt_result


class WesalEngine:
    """واجهة تشغيل مستقلة للمحرك الأساسي لـ Wesal AI.

    تدعم حقن التبعيات الاختياري (Dependency Injection) في ``__init__``
    لتسهيل الاختبار دون كاميرا أو نماذج حقيقية، وإعادة الاستخدام مع أي واجهة
    (OpenCV، Gradio، إلخ).
    """

    def __init__(
        self,
        model_path: str = LETTERS_MODEL_PATH,
        words_model_path: str = WORDS_MODEL_PATH,
        *,
        clf: Any = _UNSET,
        words_estimator: Any = _UNSET,
        extractor: Any = _UNSET,
        dedup: Deduplicator | None = None,
        word_tracker: WordWindowTracker | None = None,
        enable_spell_corrector: bool = False,
        spell_corrector: ArabicSpellCorrector | None = None,
        state: AppState | None = None,
        tts: Any = _UNSET,
        stt: Any = _UNSET,
        classifier_cls: Any = StaticSignClassifier,
        extractor_cls: Any = HandExtractor,
        tts_cls: Any = ArabicTTS,
        stt_cls: Any = ArabicSTT,
    ) -> None:
        self.model_path = model_path
        self.words_model_path = words_model_path

        # 1) نموذج الحروف
        if clf is _UNSET:
            loaded_clf = classifier_cls()
            loaded_clf.model = classifier_cls.load(model_path)
            self.clf = loaded_clf
        else:
            self.clf = clf

        # 2) نموذج الكلمات (اختياري)
        if words_estimator is _UNSET:
            try:
                classifier = WordSignClassifier.load(words_model_path)
                model = classifier.model
                forest = getattr(model, "named_steps", {}).get("clf", model)
                if isinstance(forest, ExtraTreesClassifier):
                    forest.n_jobs = 1
                self.words_estimator = classifier
            except FileNotFoundError:
                print(f"[Info] وضع الكلمات غير نشط لعدم توفر ({words_model_path}).")
                self.words_estimator = None
            except Exception as exc:
                print(
                    f"[Warning] تعذر تحميل نموذج الكلمات ({words_model_path}): {exc}"
                )
                self.words_estimator = None
        else:
            self.words_estimator = words_estimator

        # 3) مستخرج اليد
        if extractor is _UNSET:
            self.extractor = extractor_cls(static_mode=False)
        else:
            self.extractor = extractor

        self._extractor_entered = False
        self._closed = False
        if (
            self.extractor is not None
            and hasattr(self.extractor, "__enter__")
            and hasattr(self.extractor, "__exit__")
        ):
            self.extractor.__enter__()
            self._extractor_entered = True

        # 4) الحالة ومكوّنات التتبع وإزالة التكرار
        self.state = state if state is not None else AppState()
        self.dedup = (
            dedup
            if dedup is not None
            else Deduplicator(
                stability_threshold=10,
                release_threshold=5,
                confidence_threshold=0.65,
                repeat_delay=0.5,
            )
        )
        self.word_tracker = (
            word_tracker if word_tracker is not None else WordWindowTracker()
        )
        # التصحيح الإملائي اختياري ومغلق افتراضيًا حتى لا يغيّر سلوك المرحلة الثالثة
        if spell_corrector is not None:
            self.spell_corrector = spell_corrector
        elif enable_spell_corrector:
            self.spell_corrector = ArabicSpellCorrector()
        else:
            self.spell_corrector = None

        # 5) خدمة TTS
        if tts is _UNSET:
            try:
                self.tts = tts_cls(
                    voice="ar-EG-SalmaNeural", auto_speak=self.state.tts_enabled
                )
            except Exception as exc:
                print(f"[Warning] TTS غير متاح: {exc}")
                self.tts = None
        else:
            self.tts = tts

        # 6) خدمة STT
        self.stt_available = False
        if stt is _UNSET:
            try:
                self.stt = stt_cls(
                    language="ar-EG",
                    energy_threshold=300,
                    pause_threshold=0.8,
                    timeout=None,
                    phrase_time_limit=12.0,
                    on_result=make_stt_callback(self.state),
                    cloud_consent=False,
                )
                self.stt_available = True
            except Exception as exc:
                print(f"[Warning] STT غير متاح: {exc}")
                self.stt = None
                self.stt_available = False
        else:
            self.stt = stt
            self.stt_available = stt is not None

        self._spoken_word_count = 0
        self._fps_window_start = time.monotonic()
        self._fps_window_frames = 0

    def __enter__(self) -> "WesalEngine":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        self.close()
        return False

    def process_frame(self, frame, *, active: bool = True) -> FrameSnapshot:
        """يعالج إطاراً واحداً ويعيد ``FrameSnapshot`` بالحالة والنتيجة الحالية."""
        now = time.monotonic()
        if not active:
            self._fps_window_frames = 0
            self._fps_window_start = now
            stt_text, stt_status, stt_has_error = self.state.get_stt_snapshot()
            return FrameSnapshot(
                arabic_text=self.state.get_sign_text(),
                mode=self.state.get_mode(),
                tts_enabled=bool(self.state.tts_enabled),
                stt_available=self.stt_available,
                stt_listening=bool(getattr(self.stt, "is_listening", False)),
                stt_text=stt_text,
                stt_status=stt_status,
                stt_has_error=stt_has_error,
                stt_state=self._stt_state(),
            )

        # Measure only active frames, without time spent on the start screen.
        self._fps_window_frames += 1
        fps_elapsed = now - self._fps_window_start
        if fps_elapsed >= 1.0:
            self.word_tracker.set_fps(self._fps_window_frames / fps_elapsed)
            self._fps_window_frames = 0
            self._fps_window_start = now

        current_mode = self.state.get_mode()
        if current_mode == "words":
            # نموذج الكلمات متدرب على 65 قيمة: شكل اليد + إحداثيات
            # الرسغ في الصورة، ودي اللي extract_word_frame بيرجّعها
            features = self.extractor.extract_word_frame(frame)
        else:
            features = self.extractor.extract_normalized(frame)

        hand_status = "NO HAND"
        pred_label = ""
        conf = 0.0
        new_word = ""

        if current_mode == "words":
            if self.words_estimator is None:
                hand_status = "UNCERTAIN"
                pred_label = "no_words_model"
            else:
                word_feat = _build_word_frame_features(features)
                label, arabic_word, word_conf, triggered = (
                    self.word_tracker.push_and_maybe_predict(
                        word_feat, self.words_estimator
                    )
                )
                # idle / no_sign: مفيش إشارة، فمفيش نص ولا نطق
                if label in IDLE_LABELS:
                    label, arabic_word, triggered = "", "", False
                pred_label = label
                conf = word_conf
                if word_feat is None:
                    hand_status = "NO HAND"
                elif getattr(self.word_tracker, "status_note", "") == "IDLE":
                    hand_status = "IDLE"
                elif label:
                    hand_status = "HAND DETECTED"
                else:
                    hand_status = "UNCERTAIN"

                if triggered and arabic_word:
                    self.state.set_sign_text(arabic_word)
                    new_word = arabic_word

            current_text = self.state.get_sign_text()
            english_seq = pred_label
        else:
            if features is not None:
                pred_label, conf = self.clf.predict_with_confidence(features)
                arabic_char = FOLDER_TO_ARABIC.get(pred_label, pred_label)
                self.dedup.update(arabic_char, conf)

                if conf >= self.dedup.confidence_threshold:
                    hand_status = "HAND DETECTED"
                else:
                    hand_status = "UNCERTAIN"
            else:
                self.dedup.update(None)

            current_text = self.dedup.get_text()
            self.state.set_sign_text(current_text)

            english_seq = " ".join(
                ARABIC_TO_FOLDER.get(ch, ch) for ch in current_text
            )

        stt_text, stt_status, stt_has_error = self.state.get_stt_snapshot()

        # النطق: أحدث كلمة فوراً بلا طابور —
        # والكلمة الجديدة تلغي ما قبلها وتوقف ما يُنطق الآن.
        spoken_unit = ""
        if self.tts is not None and self.tts.auto_speak:
            unit = ""
            if current_mode == "words":
                unit = new_word
            elif current_text != current_text.rstrip():
                parts = current_text.split()
                if len(parts) > self._spoken_word_count:
                    unit = parts[-1]
                    self._spoken_word_count = len(parts)
            if unit:
                self.tts.speak_latest(unit)
                spoken_unit = unit

        return FrameSnapshot(
            hand_status=hand_status,
            prediction=pred_label,
            confidence=float(conf),
            arabic_text=current_text,
            text_sequence=english_seq,
            mode=current_mode,
            speaking=bool(self.tts is not None and self.tts.is_speaking()),
            tts_enabled=bool(self.state.tts_enabled),
            stt_available=bool(self.stt_available and self.stt is not None),
            stt_listening=bool(
                self.stt is not None and getattr(self.stt, "is_listening", False)
            ),
            stt_text=stt_text,
            stt_status=stt_status,
            stt_has_error=stt_has_error,
            stt_state=self._stt_state(),
            new_word=new_word,
            spoken_unit=spoken_unit,
        )

    def _correct_last_word(self, text: str) -> str:
        """يصحّح آخر كلمة مكتملة بعد المسافة، ويرجع النص كما هو لو لم يجد بديلاً."""
        words = text.split()
        if not words:
            return text
        corrected, _confidence, _candidates = self.spell_corrector.correct(words[-1])
        if not corrected:
            return text
        return " ".join(words[:-1] + [corrected]) + " "

    def _stt_state(self) -> str:
        """حالة الميكروفون المعروضة على الشاشة (idle / listening / error)."""
        if self.stt is None:
            return "unavailable"
        state = getattr(self.stt, "state", None)
        if isinstance(state, str) and state:
            return state
        return "listening" if getattr(self.stt, "is_listening", False) else "idle"

    def handle_action(self, action: str) -> Any:
        """ينفّذ أمر تحكم على الجلسة الحالية.

        الأوامر المدعومة:
          ``toggle_mode``, ``clear``, ``add_space``, ``backspace``,
          ``toggle_tts``, ``toggle_stt``, ``toggle_spell_corrector``,
          ``speak_current``.
        """
        if action == "toggle_mode":
            next_mode = "words" if self.state.get_mode() == "letters" else "letters"
            self.state.set_mode(next_mode)
            self.word_tracker.reset()
            return next_mode

        if action == "clear":
            self.dedup.clear()
            self.word_tracker.reset()
            self._spoken_word_count = 0
            self.state.set_sign_text("")
            return ""

        if action == "add_space":
            if self.state.get_mode() == "letters":
                text = self.dedup.add_space()
                if self.spell_corrector is not None:
                    text = self.dedup.set_text(self._correct_last_word(text))
                self.state.set_sign_text(text)
                return text
            return self.state.get_sign_text()

        if action == "backspace":
            if self.state.get_mode() == "letters":
                text = self.dedup.backspace()
                self._spoken_word_count = len(text.split())
                self.state.set_sign_text(text)
                return text
            return self.state.get_sign_text()

        if action == "toggle_tts":
            if self.tts is not None:
                self.tts.toggle_auto_speak()
                self.state.tts_enabled = bool(self.tts.auto_speak)
                return self.state.tts_enabled
            return None

        if action == "toggle_stt":
            if not self.stt_available or self.stt is None:
                return None
            if self.stt.is_listening:
                self.stt.stop_listening()
                self.state.clear_stt_status()
                return False
            self.stt.set_cloud_consent(True)
            return bool(self.stt.start_listening())

        if action == "toggle_spell_corrector":
            if self.spell_corrector is None:
                self.spell_corrector = ArabicSpellCorrector()
            else:
                self.spell_corrector = None
            return self.spell_corrector is not None

        if action == "speak_current":
            sign_sentence = self.state.get_sign_text().strip()
            if self.tts is not None and sign_sentence:
                self.tts.speak_latest(sign_sentence, force=True)
                return sign_sentence
            return None

        raise ValueError(f"Unknown engine action: {action!r}")

    def close(self) -> None:
        """يحرّر جميع موارد المحرك بأمان حتى لو رمى أحدها استثناءً."""
        if self._closed:
            return
        self._closed = True

        if self.extractor is not None:
            try:
                if self._extractor_entered and hasattr(self.extractor, "__exit__"):
                    self.extractor.__exit__(None, None, None)
                elif hasattr(self.extractor, "close"):
                    self.extractor.close()
            except Exception:
                pass
            finally:
                self._extractor_entered = False

        if self.stt is not None:
            try:
                self.stt.stop_listening()
            except Exception:
                pass

        if self.tts is not None:
            try:
                self.tts.stop(wait_for_queue=False)
            except Exception:
                pass
