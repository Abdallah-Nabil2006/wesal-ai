"""
src/ui/opencv_app.py
====================
حلقة التشغيل التفاعلية بالكاميرا ومفاتيح التحكم باستخدام ``WesalEngine``
و``opencv_renderer`` (طبقة الـ CLI/UI).
"""

from __future__ import annotations

import os
import sys

import cv2

from src.audio.stt import ArabicSTT
from src.audio.tts import ArabicTTS
from src.config import PROJECT_ROOT as _CONFIG_PROJECT_ROOT
from src.engine.readiness import (
    HAND_LANDMARKER_PATH,
    MODEL_PATH,
    TRAIN_COMMAND,
    WORDS_MODEL_PATH,
    check_system_readiness,
    print_readiness_screen,
)
from src.engine.session import WesalEngine
from src.engine.word_tracker import _extract_model_estimator, _load_words_artifact
from src.models.static_classifier import StaticSignClassifier
from src.ui.opencv_renderer import (
    STAGE_LIVE,
    STAGE_START,
    WINDOW_NAME,
    _compose_display,
    _create_app_window,
    _default_window_size,
    _render_overlay_preview,
)
from src.vision.hand_extractor import HandExtractor

PROJECT_ROOT = str(_CONFIG_PROJECT_ROOT)


def run_realtime(
    model_path: str = MODEL_PATH,
    landmarker_path: str = HAND_LANDMARKER_PATH,
    camera_index: int = 0,
    words_model_path: str = WORDS_MODEL_PATH,
    *,
    check_readiness_fn=None,
    print_readiness_fn=None,
    classifier_cls=None,
    load_words_artifact_fn=None,
    extract_model_estimator_fn=None,
    extractor_cls=None,
    tts_cls=None,
    stt_cls=None,
    default_window_size_fn=None,
) -> None:
    """يشغّل التطبيق الكامل مع فحص الحالة وإعادة المحاولة وإغلاق آمن."""
    check_fn = check_readiness_fn or check_system_readiness
    print_fn = print_readiness_fn or print_readiness_screen
    clf_cls = classifier_cls or StaticSignClassifier
    words_loader = load_words_artifact_fn or _load_words_artifact
    estimator_extractor = extract_model_estimator_fn or _extract_model_estimator
    ext_cls = extractor_cls or HandExtractor
    tts_factory = tts_cls or ArabicTTS
    stt_factory = stt_cls or ArabicSTT
    win_size_fn = default_window_size_fn or _default_window_size

    while True:
        report = check_fn(
            model_path=model_path,
            landmarker_path=landmarker_path,
            camera_index=camera_index,
            probe_camera=False,
            words_model_path=words_model_path,
        )
        print_fn(report)

        if not report.model_ready:
            print(f"\n[Action Required] لتجهيز الموديل، شغّل: {TRAIN_COMMAND}")
            choice = input(
                "هل تريد إعادة الفحص بعد تشغيل التدريب؟ (r = إعادة فحص / أي مفتاح آخر = خروج): "
            ).strip().lower()
            if choice == "r":
                continue
            return

        if not report.hand_landmarker_ready:
            print(f"[Action Required] تأكد من وجود ملف MediaPipe في: {landmarker_path}")
            choice = input(
                "هل تريد إعادة الفحص؟ (r = إعادة فحص / أي مفتاح آخر = خروج): "
            ).strip().lower()
            if choice == "r":
                continue
            return

        clf = clf_cls()
        try:
            clf.model = clf_cls.load(model_path)
        except Exception as exc:
            print(f"[Error] تعذر تحميل نموذج الحروف ({model_path}): {exc}")
            print(f"[Action Required] جرّب إعادة التدريب عبر: {TRAIN_COMMAND}")
            return

        words_estimator = None
        try:
            words_artifact = words_loader(words_model_path)
            words_estimator = estimator_extractor(words_artifact)
            if words_estimator is None:
                print(f"[Info] وضع الكلمات غير نشط لعدم توفر ({words_model_path}).")
        except Exception as exc:
            print(f"[Warning] تعذر تحميل نموذج الكلمات ({words_model_path}): {exc}")
            words_estimator = None

        try:
            extractor = ext_cls(static_mode=False)
        except Exception as error:
            print(f"[Error] تعذر تشغيل وحدة الرؤية (MediaPipe): {error}")
            return

        engine = WesalEngine(
            model_path=model_path,
            words_model_path=words_model_path,
            clf=clf,
            words_estimator=words_estimator,
            extractor=extractor,
            tts_cls=tts_factory,
            stt_cls=stt_factory,
        )
        cap = None
        window_created = False
        retry_requested = False

        try:
            cap = cv2.VideoCapture(camera_index)
            if not cap.isOpened():
                print(f"[Error] تعذر فتح الكاميرا (index={camera_index}).")
                choice = input(
                    "هل تريد إعادة محاولة فتح الكاميرا؟ (r = إعادة محاولة / أي مفتاح آخر = خروج): "
                ).strip().lower()
                if choice == "r":
                    retry_requested = True
                    continue
                return

            _create_app_window(window_size_fn=win_size_fn)
            window_created = True

            print("=" * 62)
            print("       Wesal AI — تواصل ثنائي الاتجاه (جاهز للتشغيل)")
            print("=" * 62)
            print("Q: خروج | M: تبديل الوضع | C: مسح | F: ملء الشاشة | Space: مسافة | Backspace: حذف")
            print("T: TTS | S: STT | R: قراءة")
            print("=" * 62)

            last_printed_text = ""
            last_logged_label = ""
            started = False
            # العرض يبدأ بملء الشاشة، فالمفتاح F هو الذي يرجع لنافذة عادية
            fullscreen = True
            last_printed_stt_status = ""
            failed_reads = 0

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret or frame is None:
                    failed_reads += 1
                    if failed_reads >= 10:
                        print("\n[Warning] انقطع البث من الكاميرا أو تعذر قراءة الإطارات.")
                        choice = input(
                            "إعادة تشغيل الجلسة؟ (r = إعادة محاولة / أي مفتاح آخر = خروج): "
                        ).strip().lower()
                        if choice == "r":
                            retry_requested = True
                        break
                    continue

                failed_reads = 0
                frame = cv2.flip(frame, 1)

                snapshot = engine.process_frame(frame, active=started)

                if snapshot.arabic_text != last_printed_text:
                    print(
                        f"\rالنص المتكوّن: {snapshot.arabic_text}       ",
                        end="",
                        flush=True,
                    )
                    last_printed_text = snapshot.arabic_text

                if snapshot.stt_status and snapshot.stt_status != last_printed_stt_status:
                    print(f"\n{snapshot.stt_status}", flush=True)
                    last_printed_stt_status = snapshot.stt_status

                if snapshot.prediction and snapshot.prediction != last_logged_label:
                    print(
                        f"\n[Model] {snapshot.prediction} — confidence {snapshot.confidence:.2f}",
                        flush=True,
                    )
                    last_logged_label = snapshot.prediction

                if snapshot.spoken_unit:
                    print(f"\n[TTS] ينطق: {snapshot.spoken_unit}")

                cv2.imshow(
                    WINDOW_NAME,
                    _compose_display(
                        frame,
                        stage=STAGE_LIVE if started else STAGE_START,
                        hand_status=snapshot.hand_status,
                        prediction=snapshot.prediction,
                        text_sequence=snapshot.text_sequence,
                        arabic_text=snapshot.arabic_text,
                        mode=snapshot.mode,
                        speaking=snapshot.speaking,
                        speech_text=snapshot.stt_text,
                    ),
                )

                key = cv2.waitKey(1) & 0xFF

                if not started:
                    if key == ord(" "):
                        started = True
                        print("\n[App] بدأ التشغيل — وجّه الكاميرا نحو الناطق.")
                    elif key == ord("q"):
                        break
                    elif key == ord("f"):
                        fullscreen = not fullscreen
                        cv2.setWindowProperty(
                            WINDOW_NAME,
                            cv2.WND_PROP_FULLSCREEN,
                            cv2.WINDOW_FULLSCREEN
                            if fullscreen
                            else cv2.WINDOW_NORMAL,
                        )
                    continue

                if key == ord("q"):
                    break

                elif key == ord("m"):
                    next_mode = engine.handle_action("toggle_mode")
                    print(f"\n[Mode] تم التبديل إلى وضع: {next_mode.upper()}")

                elif key == ord("f"):
                    fullscreen = not fullscreen
                    cv2.setWindowProperty(
                        WINDOW_NAME,
                        cv2.WND_PROP_FULLSCREEN,
                        cv2.WINDOW_FULLSCREEN
                        if fullscreen
                        else cv2.WINDOW_NORMAL,
                    )
                    print(
                        f"\n[Display] {'ملء الشاشة' if fullscreen else 'نافذة عادية'}"
                    )

                elif key == ord("c"):
                    engine.handle_action("clear")
                    last_printed_text = ""
                    print("\rتم مسح النص بالكامل!             ", end="", flush=True)

                elif key == ord(" "):
                    engine.handle_action("add_space")

                elif key in (8, 127):
                    engine.handle_action("backspace")

                elif key == ord("t"):
                    if engine.handle_action("toggle_tts") is None:
                        print("\n[Warning] TTS غير متاح.")

                elif key == ord("s"):
                    if not engine.stt_available or engine.stt is None:
                        print(
                            "\n[Warning] STT غير متاح — تأكد من تثبيت SpeechRecognition و pyaudio."
                        )
                    else:
                        was_listening = bool(engine.stt.is_listening)
                        result = engine.handle_action("toggle_stt")
                        if was_listening:
                            print("\n[STT] تم إيقاف الاستماع.")
                        elif result:
                            print("\n[STT] بدأ الاستماع من الميكروفون (Google STT)...")

                elif key == ord("r"):
                    spoken = engine.handle_action("speak_current")
                    if spoken:
                        print(f"\n[TTS] ينطق الإشارة: {spoken}")
                    elif not engine.state.get_sign_text().strip():
                        print("\n[Info] لا يوجد نص إشارة لنطقه بعد.")
        except Exception as exc:
            print(f"\n[Error] حدث خطأ غير متوقع أثناء التشغيل: {exc}")
            choice = input(
                "هل تريد إعادة المحاولة؟ (r = إعادة محاولة / أي مفتاح آخر = خروج): "
            ).strip().lower()
            if choice == "r":
                retry_requested = True
        finally:
            print("\n[App] جارٍ الإغلاق وتنظيف الموارد...")
            engine.close()

            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass

            if window_created:
                try:
                    cv2.destroyAllWindows()
                except Exception:
                    pass

        final_stt, _, _ = engine.state.get_stt_snapshot()
        print(f"\nنص الإشارة النهائي : {engine.state.get_sign_text()}")
        print(f"آخر جملة STT       : {final_stt}")

        if not retry_requested:
            return


def main(argv: list[str] | None = None) -> None:
    """نقطة دخول سطر الأوامر مع دعم خيار ``--preview``."""
    args = sys.argv if argv is None else argv
    if "--preview" in args:
        index = args.index("--preview")
        output_path = (
            args[index + 1]
            if len(args) > index + 1
            else os.path.join(PROJECT_ROOT, "ui_preview.png")
        )
        stage = STAGE_LIVE
        speaking = False
        extra = {}
        for flag, key in (
            ("--arabic-text", "arabic_text"),
            ("--speech-text", "speech_text"),
            ("--prediction", "prediction"),
            ("--mode", "mode"),
            ("--width", "width"),
            ("--height", "height"),
        ):
            if flag in args and len(args) > args.index(flag) + 1:
                value = args[args.index(flag) + 1]
                extra[key] = int(value) if key in ("width", "height") else value
        if "--stage" in args and len(args) > args.index("--stage") + 1:
            stage_name = args[args.index("--stage") + 1]
            if stage_name == "start":
                stage = STAGE_START
            elif stage_name == "speaking":
                speaking = True
        saved_path = _render_overlay_preview(
            output_path, stage=stage, speaking=speaking, **extra
        )
        print(f"[Preview] تم حفظ صورة الواجهة في: {saved_path}")
    else:
        run_realtime()
