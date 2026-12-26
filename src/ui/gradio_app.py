"""
src/ui/gradio_app.py
====================
واجهة Gradio اختيارية فوق ``WesalEngine``.

كل منطق الذكاء الاصطناعي في المحرك نفسه (``process_frame`` و``handle_action``
و``close``)؛ الطبقة دي بتعرض النتائج وتمرّر الأزرار للمحرك. استيراد ``gradio``
داخلي (lazy) فاختبارات pytest تشتغل من غيره، ورسالة الخطأ بتقول إزاي تثبّته.
"""

from __future__ import annotations

import numpy as np

from src.engine.session import WesalEngine

GRADIO_MISSING_MESSAGE = (
    "واجهة Gradio غير متاحة لأن حزمة gradio غير مثبتة. "
    "ثبّتها بالأمر: python -m pip install -r requirements-ui.txt"
)

# أزرار الواجهة -> أوامر المحرك
ACTION_BUTTONS: tuple[tuple[str, str], ...] = (
    ("تبديل الوضع", "toggle_mode"),
    ("مسافة", "add_space"),
    ("مسح حرف", "backspace"),
    ("مسح الكل", "clear"),
    ("نطق النص", "speak_current"),
    ("تشغيل/إيقاف النطق", "toggle_tts"),
    ("تشغيل/إيقاف الميكروفون", "toggle_stt"),
    ("تشغيل/إيقاف التصحيح الإملائي", "toggle_spell_corrector"),
)


def gradio_available() -> bool:
    """هل حزمة gradio مثبتة في البيئة الحالية؟"""
    try:
        import gradio  # noqa: F401
    except ImportError:
        return False
    return True


def require_gradio():
    """يرجّع وحدة gradio، أو يرمي رسالة واضحة بدل Traceback غامض."""
    try:
        import gradio
    except ImportError as exc:
        raise RuntimeError(GRADIO_MISSING_MESSAGE) from exc
    return gradio


def state_labels(engine) -> tuple[str, str, str, str]:
    """(الوضع، النطق، التصحيح الإملائي، الميكروفون) كنصوص للعرض."""
    mode = engine.state.get_mode()
    tts = getattr(engine, "tts", None)
    tts_on = bool(tts is not None and getattr(tts, "auto_speak", False))
    spell_on = getattr(engine, "spell_corrector", None) is not None
    stt = getattr(engine, "stt", None)
    if stt is None:
        stt_label = "الميكروفون: غير متاح"
    elif getattr(stt, "is_listening", False):
        stt_label = "الميكروفون: يستمع"
    else:
        stt_label = "الميكروفون: متوقف"
    return (
        "الوضع: كلمات" if mode == "words" else "الوضع: حروف",
        "النطق: يعمل" if tts_on else "النطق: متوقف",
        "التصحيح الإملائي: مفعّل" if spell_on else "التصحيح الإملائي: متوقف",
        stt_label,
    )


def to_bgr(frame):
    """Gradio بيبعت الإطار RGB، والمحرك وMediaPipe متوقعين BGR."""
    array = np.asarray(frame)
    if array.ndim == 3 and array.shape[2] >= 3:
        return np.ascontiguousarray(array[:, :, 2::-1])
    return array


def process_frame(engine, frame):
    """يعالج إطار كاميرا ويعيد قيم الواجهة: صورة، نص، تنبؤ، حالة، وتسميات."""
    snapshot = engine.process_frame(to_bgr(frame))
    prediction = (
        f"{snapshot.prediction} · {snapshot.confidence:.0%}"
        if snapshot.prediction
        else ""
    )
    status = snapshot.stt_status or snapshot.hand_status
    return (frame, snapshot.arabic_text, prediction, status, *state_labels(engine))


def run_action(engine, action: str):
    """ينفّذ زر تحكم عبر المحرك ويرجّع قيم الواجهة بعد التنفيذ."""
    engine.handle_action(action)
    text = engine.state.get_sign_text()
    return (text, "", "", *state_labels(engine))


def build_ui(engine=None, engine_factory=WesalEngine):
    """يبني واجهة Gradio. بترمي RuntimeError واضح لو gradio مش مثبتة."""
    gr = require_gradio()
    engine = engine if engine is not None else engine_factory()

    with gr.Blocks(title="Wesal AI") as demo:
        gr.Markdown("## وصال — تواصل ثنائي الاتجاه")
        with gr.Row():
            camera = gr.Image(
                sources=["webcam"], streaming=True, type="numpy", label="الكاميرا"
            )
            with gr.Column():
                text_box = gr.Textbox(label="النص المجمّع", lines=3)
                prediction_box = gr.Textbox(label="التنبؤ الحالي")
                status_box = gr.Textbox(label="الحالة")
                mode_box = gr.Textbox(label="الوضع")
                tts_box = gr.Textbox(label="النطق")
                spell_box = gr.Textbox(label="التصحيح الإملائي")
                stt_box = gr.Textbox(label="الميكروفون")

        with gr.Row():
            buttons = [gr.Button(label) for label, _ in ACTION_BUTTONS]

        frame_outputs = [
            camera, text_box, prediction_box, status_box,
            mode_box, tts_box, spell_box, stt_box,
        ]
        action_outputs = [
            text_box, prediction_box, status_box,
            mode_box, tts_box, spell_box, stt_box,
        ]

        camera.stream(
            lambda frame: process_frame(engine, frame),
            inputs=[camera],
            outputs=frame_outputs,
            show_progress="hidden",
        )
        for button, (_, action) in zip(buttons, ACTION_BUTTONS):
            button.click(
                lambda _action=action: run_action(engine, _action),
                inputs=None,
                outputs=action_outputs,
            )
    return demo


def main(argv: list[str] | None = None) -> None:
    """يشغّل واجهة Gradio ويغلق المحرك عند الخروج."""
    require_gradio()
    engine = WesalEngine()
    try:
        build_ui(engine).launch()
    finally:
        engine.close()
