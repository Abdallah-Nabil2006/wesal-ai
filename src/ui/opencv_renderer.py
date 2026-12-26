"""
src/ui/opencv_renderer.py
=========================
دوال تخطيط ورسم واجهة OpenCV، إدارة أبعاد النافذة، ومعاينة ``--preview``.
"""

from __future__ import annotations

import cv2
import numpy as np

from src.ui.arabic_text import (
    _draw_arabic_paragraph,
    _draw_arabic_text,
    _wrap_arabic_lines,
)

WINDOW_NAME = "Wesal AI | Live Sign Language"

# المفاتيح ووظائفها كما تُعرض على الشاشة (بلغة واضحة)
CONTROL_LEGEND = (
    ("SPACE", "Space between words"),
    ("R", "Speak the sentence"),
    ("C", "Clear and start again"),
    ("M", "Letters / words mode"),
    ("BACKSPACE", "Delete last letter"),
    ("T", "Auto-speak on / off"),
    ("S", "Microphone on / off"),
    ("F", "Fullscreen on / off"),
    ("Q", "Quit"),
)

# ألوان الواجهة (BGR) — هادئة، وكل النصوص على لوحات غامقة لتظل مقروءة فوق أي خلفية
COLOR_PANEL = (34, 28, 24)
COLOR_TEXT = (242, 242, 238)
COLOR_TEXT_DIM = (170, 170, 166)
COLOR_ACCENT = (41, 107, 232)
COLOR_OK = (120, 205, 130)
COLOR_WARN = (60, 180, 235)
COLOR_BAD = (96, 96, 220)
COLOR_HINT = (120, 118, 114)
COLOR_CHIP = (52, 46, 42)
# بطاقة الكلام المسموع: خلفية أفتح قليلًا من اللوحة ولون مميز لها
COLOR_CARD = (44, 38, 34)
COLOR_SPEECH = (150, 176, 90)

# نسبة عرض لوحة الواجهة عندما لا تكون أبعاد صورة الكاميرا معروفة بعد
PANEL_WIDTH_RATIO = 0.34
# أقل عرض مسموح للوحة من عرض النافذة: تحته تصبح الجملة والدليل مضغوطين
MIN_PANEL_WIDTH_RATIO = 0.25
# أقصى نسبة من عرض صورة الكاميرا يمكن قصّها لتغطية المنطقة بلا فراغ ميت
MAX_CAMERA_CROP_RATIO = 0.08

# حدود مقياس الواجهة: العناصر تبقى بحجم مقروء على أي شاشة
# بدل أن تتضخم كلما زادت دقة الشاشة
MIN_UI_SCALE = 0.62
MAX_UI_SCALE = 1.35

STAGE_START = "start"
STAGE_LIVE = "live"

# ملصق قناة الكلام المسموع، وقناة لغة الإشارة، وعدد أسطر النص المسموع الظاهرة
SPEECH_LABEL = "SPOKEN"
SIGN_LABEL = "SIGN LANGUAGE"
SPEECH_MAX_LINES = 3
STATUS_COLORS = {
    "HAND DETECTED": COLOR_OK,
    "UNCERTAIN": COLOR_WARN,
    "NO HAND": COLOR_BAD,
}


def _fit_overlay_text(
    text: str,
    max_width: int,
    font_scale: float,
    thickness: int,
    from_end: bool = False,
) -> str:
    """Keep overlay text within the frame while preserving useful context."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    if cv2.getTextSize(text, font, font_scale, thickness)[0][0] <= max_width:
        return text

    ellipsis = "..."
    prefix = ""
    if from_end and ": " in text:
        label, text = text.split(": ", 1)
        prefix = label + ": "
        prefix_width = cv2.getTextSize(prefix, font, font_scale, thickness)[0][0]
        max_width -= prefix_width
        if max_width <= cv2.getTextSize(ellipsis, font, font_scale, thickness)[0][0]:
            return _fit_overlay_text(
                prefix, max_width + prefix_width, font_scale, thickness
            )

    low, high = 0, len(text)
    while low < high:
        middle = (low + high + 1) // 2
        candidate = (
            ellipsis + text[-middle:]
            if from_end
            else text[:middle] + ellipsis
        )
        if cv2.getTextSize(candidate, font, font_scale, thickness)[0][0] <= max_width:
            low = middle
        else:
            high = middle - 1

    if low == 0:
        fitted = ellipsis
    else:
        fitted = ellipsis + text[-low:] if from_end else text[:low] + ellipsis
    return prefix + fitted


def _ui_scale(width: int, height: int) -> float:
    """مقياس واحد لكل عناصر الواجهة، يتكيّف مع مقاس الشاشة داخل حدود مقروءة.

    الأساس 1280x720 (مقياس 1.0). الشاشات الأكبر تكبّر النص حتى ``MAX_UI_SCALE``
    فقط، فالمساحة الزائدة تذهب إلى الجملة وصورة الكاميرا بدل أن تصبح كل
    الكلمات عملاقة، والشاشات الأصغر تصغّر حتى ``MIN_UI_SCALE``.
    """
    if width <= 0 or height <= 0:
        return 1.0
    raw = min(width / 1280.0, height / 720.0)
    return max(MIN_UI_SCALE, min(MAX_UI_SCALE, raw))


def _panel_bounds(
    width: int, height: int = 0, frame_aspect: float = 0.0
) -> tuple[int, int]:
    """حدود لوحة الواجهة على يمين الإطار: (البداية، النهاية).

    منطقة الكاميرا تأخذ أكبر مساحة ممكنة دون فراغ ميت: عرضها يُحسب من أبعاد
    صورة الكاميرا الحقيقية (``frame_aspect`` = العرض/الطول) بدل نسبة ثابتة،
    فتملأ الصورة ارتفاع النافذة كله بلا أشرطة سوداء فوقها أو تحتها. ولو كان
    ذلك سيضغط اللوحة تحت حدها الأدنى، تُثبَّت اللوحة عنده.
    """
    if height > 0 and frame_aspect > 0:
        ideal_camera = round(height * frame_aspect)
        min_panel = max(1, round(width * MIN_PANEL_WIDTH_RATIO))
        camera_width = min(ideal_camera, width - min_panel)
    else:
        camera_width = round(width * (1.0 - PANEL_WIDTH_RATIO))
    camera_width = max(1, min(width - 1, camera_width))
    return camera_width, width


def _draw_start_screen(frame) -> None:
    """شاشة البداية: الاسم، سطر واحد يشرح الخدمة، وإجراء واحد واضح."""
    height, width = frame.shape[:2]
    if height < 2 or width < 2:
        return

    frame[:] = COLOR_PANEL
    scale = _ui_scale(width, height)
    font = cv2.FONT_HERSHEY_SIMPLEX
    centre_x = width // 2

    def px(value: float) -> int:
        return max(1, round(value * scale))

    def centred_text(text: str, y: int, size: float, color, weight: int) -> None:
        text_w = cv2.getTextSize(text, font, size, weight)[0][0]
        cv2.putText(
            frame,
            text,
            (max(0, centre_x - text_w // 2), max(1, min(height - 1, y))),
            font,
            size,
            color,
            weight,
            cv2.LINE_AA,
        )

    centred_text("WESAL AI", round(height * 0.30), 1.7 * scale, COLOR_ACCENT, max(2, px(4)))
    rule_half = px(90)
    cv2.rectangle(
        frame,
        (centre_x - rule_half, round(height * 0.30) + px(16)),
        (centre_x + rule_half, round(height * 0.30) + px(20)),
        COLOR_ACCENT,
        -1,
    )
    centred_text(
        "Sign language, written and spoken for the person in front of you.",
        round(height * 0.42),
        0.66 * scale,
        COLOR_TEXT,
        max(1, px(2)),
    )
    centred_text(
        "Start the camera when you are ready. Nothing is recorded.",
        round(height * 0.48),
        0.52 * scale,
        COLOR_HINT,
        max(1, px(1)),
    )

    button_text = "Press SPACE to start"
    button_size = 0.78 * scale
    button_weight = max(1, px(2))
    button_w = cv2.getTextSize(button_text, font, button_size, button_weight)[0][0]
    button_pad_x = px(34)
    button_pad_y = px(22)
    button_center_y = round(height * 0.64)
    cv2.rectangle(
        frame,
        (centre_x - button_w // 2 - button_pad_x, button_center_y - button_pad_y),
        (centre_x + button_w // 2 + button_pad_x, button_center_y + px(10)),
        COLOR_ACCENT,
        -1,
    )
    centred_text(button_text, button_center_y, button_size, COLOR_TEXT, button_weight)

    centred_text(
        "F fullscreen    Q quit",
        round(height * 0.86),
        0.44 * scale,
        COLOR_HINT,
        max(1, px(1)),
    )


def _draw_legend(
    frame,
    left: int,
    right: int,
    top: int,
    bottom: int,
    scale: float,
    active: tuple = (),
    primary: tuple = (),
) -> None:
    """دليل المفاتيح: كل مفتاح داخل شريحة صغيرة ووصفه بجانبه.

    ``active`` هي المفاتيح المتاحة الآن (نص أوضح)، و``primary`` هي الإجراء
    الأساسي وحده الذي يأخذ لون التمييز.
    """
    rows = len(CONTROL_LEGEND)
    line_height = max(10, (bottom - top) // max(1, rows))
    font = cv2.FONT_HERSHEY_SIMPLEX
    chip_pad = max(3, round(line_height * 0.16))
    gap = max(6, round(line_height * 0.5))

    # حجم الخط يتبع مقياس الواجهة، وينزل تدريجيًا حتى يدخل أطول وصف بجانب
    # مفتاحه، فيظل الدليل كاملًا ومرئيًا على أي عرض شاشة.
    available = max(40, right - left)
    size = max(0.26, min(0.46 * scale, line_height / 74.0))
    while True:
        weight = max(1, round(size * 2.4))
        key_width = max(
            cv2.getTextSize(key, font, size, weight)[0][0]
            for key, _ in CONTROL_LEGEND
        )
        widest = max(
            cv2.getTextSize(action, font, size, weight)[0][0]
            for _, action in CONTROL_LEGEND
        )
        if size <= 0.26 or key_width + chip_pad * 2 + gap + widest <= available:
            break
        size = round(size - 0.02, 2)

    weight = max(1, round(size * 2.4))
    chip_width = key_width + chip_pad * 2
    description_x = left + chip_width + gap

    for index, (key, action) in enumerate(CONTROL_LEGEND):
        row_top = top + index * line_height
        baseline = row_top + line_height - max(2, round(line_height * 0.22))
        text_h = cv2.getTextSize(key, font, size, weight)[0][1]
        is_active = key in active or key in primary
        cv2.rectangle(
            frame,
            (left, baseline - text_h - chip_pad),
            (left + chip_width, baseline + chip_pad),
            COLOR_ACCENT if key in primary else COLOR_CHIP,
            -1,
        )
        cv2.putText(
            frame,
            key,
            (left + chip_pad, baseline),
            font,
            size,
            COLOR_TEXT,
            weight,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            action,
            (min(description_x, max(left, right - 4)), baseline),
            font,
            size,
            COLOR_TEXT if is_active else COLOR_HINT,
            weight,
            cv2.LINE_AA,
        )


def _panel_bands(height: int, scale: float, panel_width: int, sentence_top: int) -> dict:
    """توزيع المساحة الرأسية في اللوحة: الجملة، آخر إشارة، الكلام المسموع، الدليل.

    كل الحدود محسوبة من اللي قبلها، فالترتيب والمسافات واحدة على أي شاشة،
    وصندوق الجملة يبقى الأكبر فيبقى النص الأكبر على الشاشة.
    """

    def px(value: float) -> int:
        return max(1, round(value * scale))

    sentence_bottom = min(
        round(height * 0.38), sentence_top + round(panel_width * 0.70)
    )
    sentence_bottom = max(sentence_bottom, sentence_top + px(40))
    sign_y = sentence_bottom + px(30)
    speech_top = sign_y + px(26)
    speech_bottom = max(speech_top + px(64), round(height * 0.60))
    legend_top = max(speech_bottom + px(24), round(height * 0.62))
    return {
        "sentence": (sentence_top, sentence_bottom),
        "sign_y": sign_y,
        "speech": (speech_top, speech_bottom),
        "legend": (legend_top, height - px(20)),
    }


def _draw_speech_card(
    frame,
    text: str,
    left: int,
    right: int,
    top: int,
    bottom: int,
    scale: float,
    mic_state: str = "",
) -> None:
    """بطاقة الكلام المسموع، مميزة بنيتها لا لونها فقط.

    خلفية أفتح من اللوحة، شريط جانبي على جهة بداية القراءة العربية، ملصق
    SPOKEN بنقطة ملوّنة، والنص محاذى لليمين ومقسّم على أسطر بمقاس ثابت.

    مقاس الخط يُحسب من ارتفاع المنطقة الكامل، فمقاس النص ما يتغيرش لو طال
    الكلام؛ البطاقة نفسها تطول لتحت بس، والمساحة المحجوزة في اللوحة ثابتة
    فالواجهة ما بتتحركش مع كل كلمة.
    """
    height, width = frame.shape[:2]
    x1, y1 = max(0, left), max(0, top)
    x2, y2 = min(width, right), min(height, bottom)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return

    def px(value: float) -> int:
        return max(1, round(value * scale))

    font = cv2.FONT_HERSHEY_SIMPLEX
    label_size = 0.36 * scale
    label_weight = max(1, px(1))
    label_y = y1 + px(16)
    text_left = x1 + px(10)
    text_right = x2 - px(12)
    text_top = label_y + px(8)
    text_bottom = y2 - px(8)
    if text_bottom - text_top < 12 or text_right - text_left < 12:
        return

    line_height = max(12, (text_bottom - text_top) // SPEECH_MAX_LINES)
    font_size = max(12, round(line_height * 0.82))
    lines = (
        _wrap_arabic_lines(
            text.strip(), text_right - text_left, font_size, SPEECH_MAX_LINES
        )
        if text.strip()
        else ()
    )

    # البطاقة على قدر الكلام المكتوب حاليًا، في حدود المساحة المحجوزة
    used_lines = max(1, len(lines))
    card_bottom = min(y2, text_top + used_lines * line_height + px(8))
    cv2.rectangle(frame, (x1, y1), (x2, card_bottom), COLOR_CARD, -1)
    cv2.rectangle(frame, (x2 - px(3), y1), (x2, card_bottom), COLOR_SPEECH, -1)

    cv2.putText(
        frame,
        SPEECH_LABEL,
        (x1 + px(10), label_y),
        font,
        label_size,
        COLOR_SPEECH,
        label_weight,
        cv2.LINE_AA,
    )
    label_width = cv2.getTextSize(SPEECH_LABEL, font, label_size, label_weight)[0][0]
    cv2.circle(
        frame,
        (x1 + px(10) + label_width + px(7), label_y - px(4)),
        max(2, px(3)),
        COLOR_SPEECH,
        -1,
    )

    # حالة الميكروفون على الشاشة، فالمستخدم ما يحتاجش يبص على الطرفية
    if mic_state:
        mic_label = f"MIC: {mic_state.upper()}"
        mic_size = 0.34 * scale
        mic_weight = max(1, px(1))
        mic_color = COLOR_WARN if mic_state == "error" else COLOR_TEXT_DIM
        mic_width = cv2.getTextSize(mic_label, font, mic_size, mic_weight)[0][0]
        cv2.putText(
            frame,
            mic_label,
            (max(x1 + px(10), text_right - mic_width), label_y),
            font,
            mic_size,
            mic_color,
            mic_weight,
            cv2.LINE_AA,
        )

    if not lines:
        placeholder = "--"
        placeholder_width = cv2.getTextSize(
            placeholder, font, 0.5 * scale, max(1, px(1))
        )[0][0]
        cv2.putText(
            frame,
            placeholder,
            (max(x1 + px(12), text_right - placeholder_width), text_top + line_height - px(4)),
            font,
            0.5 * scale,
            COLOR_HINT,
            max(1, px(1)),
            cv2.LINE_AA,
        )
        return

    drew = False
    for index, line in enumerate(lines):
        line_top = text_top + index * line_height
        drew = _draw_arabic_text(
            frame,
            line,
            text_left,
            line_top,
            text_right,
            line_top + line_height,
            align="right",
            font_size=font_size,
        ) or drew
    if not drew:
        plain_text = " ".join(lines).encode("ascii", "ignore").decode().strip()
        cv2.putText(
            frame,
            _fit_overlay_text(plain_text or "Arabic text unavailable", text_right - text_left, 0.5 * scale, 1),
            (x1 + px(12), text_top + line_height - px(4)),
            font,
            0.5 * scale,
            COLOR_TEXT,
            max(1, px(1)),
            cv2.LINE_AA,
        )


def _draw_realtime_overlay(
    frame,
    hand_status: str,
    prediction: str,
    text_sequence: str,
    arabic_text: str,
    mode: str = "letters",
    speaking: bool = False,
    frame_aspect: float = 0.0,
    speech_text: str = "",
    mic_state: str = "",
) -> None:
    """يرسم لوحة الخدمة على يمين الإطار، ولا يلمس بكسلات الكاميرا إطلاقًا.

    الترتيب: العلامة وحالة اليد، الوضع، جملة لغة الإشارة (العنصر الأكبر لأن
    الشخص المقابل هو من يقرأها)، آخر إشارة كتغذية راجعة للناطق، كلام الشخص
    السامع، ثم دليل المفاتيح. القناتان ملصقتان (SIGN LANGUAGE / SPOKEN) فتعرف
    من يتكلم من نظرة واحدة.
    """
    height, width = frame.shape[:2]
    if height < 2 or width < 2:
        return

    panel_left, panel_right = _panel_bounds(width, height, frame_aspect)
    panel_width = panel_right - panel_left
    if panel_width <= 4:
        return

    frame[:, panel_left:panel_right] = COLOR_PANEL

    scale = _ui_scale(width, height)
    font = cv2.FONT_HERSHEY_SIMPLEX
    pad = max(6, round(20 * scale))

    def px(value: float) -> int:
        return max(1, round(value * scale))

    def text_width(text: str, size: float, weight: int) -> int:
        return cv2.getTextSize(text, font, size, weight)[0][0]

    def put_text(text: str, x: int, y: int, size: float, color, weight: int) -> None:
        cv2.putText(
            frame,
            text,
            (max(panel_left + 2, x), max(1, min(height - 1, y))),
            font,
            size,
            color,
            weight,
            cv2.LINE_AA,
        )

    content_left = panel_left + pad
    content_right = panel_right - pad

    # 1) العلامة وحالة اليد
    brand_y = pad + px(18)
    put_text("WESAL AI", content_left, brand_y, 0.58 * scale, COLOR_ACCENT, max(1, px(2)))
    cv2.rectangle(
        frame,
        (content_left, brand_y + px(7)),
        (content_left + px(48), brand_y + px(9)),
        COLOR_ACCENT,
        -1,
    )

    status = hand_status or "NO HAND"
    status_color = STATUS_COLORS.get(status, COLOR_TEXT)
    status_size = 0.42 * scale
    status_weight = max(1, px(1))
    status_x = content_right - text_width(status, status_size, status_weight)
    cv2.circle(
        frame,
        (max(content_left, status_x - px(10)), brand_y - px(4)),
        max(2, px(4)),
        status_color,
        -1,
    )
    put_text(status, status_x, brand_y, status_size, status_color, status_weight)

    # 2) الوضع + مؤشر النطق
    mode_label = "WORDS MODE" if mode == "words" else "LETTERS MODE"
    mode_y = brand_y + px(34)
    put_text(mode_label, content_left, mode_y, 0.44 * scale, COLOR_TEXT_DIM, max(1, px(1)))
    if speaking:
        speaking_text = "SPEAKING"
        put_text(
            speaking_text,
            content_right - text_width(speaking_text, 0.42 * scale, max(1, px(1))),
            mode_y,
            0.42 * scale,
            COLOR_ACCENT,
            max(1, px(1)),
        )

    # 3) الجملة — العنصر الأكبر، لأن الشخص المقابل هو من يقرأها.
    # ارتفاعها محكوم كذلك بعرض اللوحة، فلا تتضخم على الشاشات العالية
    # حتى تبدو الكاميرا بجانبها صورة مصغّرة.
    put_text(
        SIGN_LABEL,
        content_left,
        mode_y + px(30),
        0.36 * scale,
        COLOR_TEXT_DIM,
        max(1, px(1)),
    )
    bands = _panel_bands(height, scale, panel_width, mode_y + px(48))
    sentence_top, sentence_bottom = bands["sentence"]
    if arabic_text.strip():
        if not _draw_arabic_paragraph(
            frame, arabic_text, content_left, sentence_top, content_right, sentence_bottom
        ):
            fallback = _fit_overlay_text(
                f"TEXT (FALLBACK): {text_sequence or '--'}",
                content_right - content_left,
                0.5 * scale,
                max(1, px(1)),
                from_end=True,
            )
            put_text(
                fallback,
                content_left,
                sentence_bottom - px(6),
                0.5 * scale,
                COLOR_WARN,
                max(1, px(1)),
            )
    else:
        put_text(
            "TEXT: --",
            content_left,
            sentence_bottom - px(10),
            0.62 * scale,
            COLOR_HINT,
            max(1, px(1)),
        )

    # 4) آخر إشارة — تغذية راجعة للناطق نفسه
    sign_y = bands["sign_y"]
    put_text("SIGN", content_left, sign_y, 0.44 * scale, COLOR_TEXT_DIM, max(1, px(1)))
    last_sign = (prediction or "--").upper()
    sign_size = 0.62 * scale
    sign_weight = max(1, px(2))
    while sign_size > 0.3 and text_width(last_sign, sign_size, sign_weight) > panel_width - px(110):
        sign_size -= 0.04
    put_text(
        last_sign,
        content_left + px(72),
        sign_y,
        sign_size,
        COLOR_TEXT,
        sign_weight,
    )

    # 5) كلام الشخص السامع — قناة تانية على الشاشة، بتعامل مختلف عن لغة الإشارة
    speech_top, speech_bottom = bands["speech"]
    _draw_speech_card(
        frame,
        speech_text,
        content_left,
        content_right,
        speech_top,
        speech_bottom,
        scale,
        mic_state=mic_state,
    )

    # 6) دليل المفاتيح
    legend_top, legend_bottom = bands["legend"]
    _draw_legend(
        frame,
        content_left,
        content_right,
        legend_top,
        legend_bottom,
        scale,
        active=("R", "C") if arabic_text.strip() else ("SPACE",),
        primary=("R",) if arabic_text.strip() else (),
    )


def _compose_display(camera_frame, display_size=None, stage=STAGE_LIVE, **ui) -> np.ndarray:
    """شاشة البداية كاملة، أو الكاميرا يسارًا ولوحة الخدمة يمينًا في التشغيل."""
    if display_size:
        width, height = display_size
    else:
        width, height = _window_size()
        if width <= 0 or height <= 0:
            height, width = camera_frame.shape[:2]

    if stage == STAGE_START:
        canvas = np.empty((height, width, 3), dtype=np.uint8)
        _draw_start_screen(canvas)
        return canvas

    canvas = np.empty((height, width, 3), dtype=np.uint8)
    canvas[:] = COLOR_PANEL

    frame_height, frame_width = camera_frame.shape[:2]
    frame_aspect = frame_width / frame_height if frame_height > 0 else 0.0
    panel_left, _ = _panel_bounds(width, height, frame_aspect)
    if panel_left > 0:
        canvas[:, :panel_left] = _fit_camera_to_pane(
            camera_frame, panel_left, height
        )

    _draw_realtime_overlay(canvas, frame_aspect=frame_aspect, **ui)
    return canvas


def _render_overlay_preview(
    output_path: str,
    width: int = 1280,
    height: int = 720,
    stage: str = STAGE_LIVE,
    speaking: bool = False,
    arabic_text: str = "مرحبا",
    prediction: str = "baa",
    mode: str = "letters",
    speech_text: str = "",
    mic_state: str = "idle",
) -> str:
    """يرسم شاشة من شاشات الخدمة على إطار اختباري (بدون كاميرا) ويحفظها PNG."""
    # إطار اختباري بنسبة 4:3، نفس نسبة معظم كاميرات اللابتوب
    frame = np.zeros((720, 960, 3), dtype=np.uint8)
    for y in range(720):
        ratio = y / 719
        frame[y, :] = (
            int(36 + 24 * ratio),
            int(40 + 28 * ratio),
            int(46 + 30 * ratio),
        )

    display = _compose_display(
        frame,
        display_size=(width, height),
        stage=stage,
        hand_status="HAND DETECTED",
        prediction=prediction,
        text_sequence="baa alef lam meem",
        arabic_text=arabic_text,
        mode=mode,
        speaking=speaking,
        speech_text=speech_text,
        mic_state=mic_state,
    )
    cv2.imwrite(output_path, display)
    return output_path


def _screen_size() -> tuple[int, int]:
    """مقاس الشاشة بالبكسل إن أمكن قراءته، وإلا (0, 0)."""
    try:
        import tkinter

        root = tkinter.Tk()
        root.withdraw()
        size = (root.winfo_screenwidth(), root.winfo_screenheight())
        root.destroy()
        return size
    except Exception:
        return 0, 0


def _default_window_size() -> tuple[int, int]:
    """مقاس النافذة العادية: الشاشة ناقص هامش شريط العنوان وشريط المهام.

    التطبيق يبدأ بملء الشاشة، وهذا هو المقاس الذي يعود إليه المفتاح F.
    الهامش ثابت بالبكسل لا بالنسبة، فتكبر النافذة مع الشاشة
    وتبقى مقروءة على الشاشات الصغيرة دون أن تخرج عنها.
    """
    screen_width, screen_height = _screen_size()
    if screen_width <= 0 or screen_height <= 0:
        return 1280, 720

    margin_x = max(48, round(screen_width * 0.03))
    margin_y = max(96, round(screen_height * 0.10))
    width = max(640, min(screen_width - margin_x, screen_width))
    height = max(480, min(screen_height - margin_y, screen_height))
    return width, height


def _create_app_window(window_size_fn=None) -> None:
    """Open the display fullscreen, whatever the screen size is.

    The windowed size is set first (screen minus the title and task bars), so
    pressing F has a sensible window to fall back to, then the window is put
    into fullscreen so the first frame already fills the whole screen.
    """
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    size_fn = window_size_fn if window_size_fn is not None else _default_window_size
    width, height = size_fn()
    cv2.resizeWindow(WINDOW_NAME, width, height)
    cv2.setWindowProperty(
        WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN
    )


def _window_size() -> tuple[int, int]:
    """مقاس منطقة الرسم في النافذة الحالية، أو (0, 0) لو تعذّرت قراءته."""
    try:
        _, _, window_width, window_height = cv2.getWindowImageRect(WINDOW_NAME)
    except Exception:
        return 0, 0
    if window_width <= 0 or window_height <= 0:
        return 0, 0
    return window_width, window_height


def _resize_frame(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    """يغيّر مقاس الإطار بأفضل طريقة: تنعيم عند التصغير وحدّة عند التكبير.

    صورة الكاميرا تُكبَّر لتملأ منطقتها، فالتكبير بالـ CUBIC يطلع أنقى من
    الـ AREA (تكلفته حوالي 0.1 مللي ثانية على 640x480).
    """
    frame_height, frame_width = frame.shape[:2]
    shrinking = width < frame_width or height < frame_height
    interpolation = cv2.INTER_AREA if shrinking else cv2.INTER_CUBIC
    return cv2.resize(frame, (width, height), interpolation=interpolation)


def _fit_frame(
    frame: np.ndarray,
    target_width: int,
    target_height: int,
    fill: tuple | None = None,
) -> np.ndarray:
    """يحوّل الإطار لمقاس الهدف مع الحفاظ على النسبة (أشرطة سوداء عند اللزوم)."""
    frame_height, frame_width = frame.shape[:2]
    scale = min(target_width / frame_width, target_height / frame_height)
    new_width = max(1, round(frame_width * scale))
    new_height = max(1, round(frame_height * scale))
    resized = _resize_frame(frame, new_width, new_height)

    if fill is None:
        canvas = np.zeros((target_height, target_width, 3), dtype=np.uint8)
    else:
        canvas = np.empty((target_height, target_width, 3), dtype=np.uint8)
        canvas[:] = fill
    left = (target_width - new_width) // 2
    top = (target_height - new_height) // 2
    canvas[top:top + new_height, left:left + new_width] = resized
    return canvas


def _fill_frame(frame: np.ndarray, target_width: int, target_height: int) -> np.ndarray:
    """يكبّر الإطار ليغطي المنطقة بالكامل ثم يقص الفائض من الجانبين."""
    frame_height, frame_width = frame.shape[:2]
    scale = max(target_width / frame_width, target_height / frame_height)
    new_width = max(target_width, round(frame_width * scale))
    new_height = max(target_height, round(frame_height * scale))
    resized = _resize_frame(frame, new_width, new_height)
    left = (new_width - target_width) // 2
    top = (new_height - target_height) // 2
    return resized[top:top + target_height, left:left + target_width].copy()


def _fit_camera_to_pane(
    frame: np.ndarray, pane_width: int, pane_height: int
) -> np.ndarray:
    """يضع صورة الكاميرا في منطقة الكاميرا بأكبر حجم وأقل قصّ ممكن.

    لما تكون المنطقة بنفس أبعاد الصورة تملاها بالكامل: لا فراغ ميت ولا قصّ.
    ولو كانت أضيق نقصّ من الجانبين بشرط ألا يتجاوز القصّ الحد المسموح، وإلا
    نعرض الصورة كاملة مع أشرطة صغيرة بدل أن تُقطع يد الناطق من الحافة.
    """
    frame_height, frame_width = frame.shape[:2]
    if frame_width <= 0 or frame_height <= 0 or pane_width <= 0 or pane_height <= 0:
        return frame

    # نسبة القصّ لو غطّت الصورة المنطقة بالكامل، في البعدين
    scale = max(pane_width / frame_width, pane_height / frame_height)
    crop_x = max(0.0, 1.0 - pane_width / (frame_width * scale))
    crop_y = max(0.0, 1.0 - pane_height / (frame_height * scale))
    if max(crop_x, crop_y) <= MAX_CAMERA_CROP_RATIO + 1e-6:
        return _fill_frame(frame, pane_width, pane_height)
    return _fit_frame(frame, pane_width, pane_height, fill=COLOR_PANEL)


def _letterbox_for_window(frame: np.ndarray) -> np.ndarray:
    """Fit the camera frame inside the current window without stretching it."""
    window_width, window_height = _window_size()
    if window_width <= 0 or window_height <= 0:
        return frame
    return _fit_frame(frame, window_width, window_height)
