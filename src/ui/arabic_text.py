"""
src/ui/arabic_text.py
=====================
تحميل الخط العربي المرفق بالمشروع، تشكيل ورسم النص العربي، وتغليف الأسطر.
"""

from __future__ import annotations

from functools import lru_cache
import os

import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
    from PIL import features as pil_features
    import arabic_reshaper
    from bidi.algorithm import get_display

    _ARABIC_RENDERING_AVAILABLE = True
    # Pillow المبني مع libraqm يقوم بالتشكيل وترتيب الاتجاهين بنفسه.
    _RAQM_AVAILABLE = bool(pil_features.check("raqm"))
except ImportError:
    Image = ImageDraw = ImageFont = None
    pil_features = None
    arabic_reshaper = None
    get_display = None
    _ARABIC_RENDERING_AVAILABLE = False
    _RAQM_AVAILABLE = False

from src.config import FONT_DIR as _CONFIG_FONT_DIR

FONT_DIR = str(_CONFIG_FONT_DIR)
ARABIC_FONT_FILES = ("IBMPlexSansArabic-Regular.ttf", "IBMPlexSansArabic-Bold.ttf")
# لون النص (BGR) المقابل لـ RGB (245, 248, 250)
TEXT_COLOR_BGR = (250, 248, 245)

_FONT_FALLBACK_WARNED = False


@lru_cache(maxsize=32)
def _load_arabic_font(font_size: int):
    """تحميل الخط العربي المرفق بالمشروع مرة واحدة وتخزينه في الذاكرة.

    المسار يُحسب من جذر المشروع لا من مجلد التشغيل، فالتطبيق يعمل من أي مكان.
    لو الملف غير موجود نرجع للخط الافتراضي ونطبع تحذيرًا مرة واحدة.
    """
    global _FONT_FALLBACK_WARNED

    for file_name in ARABIC_FONT_FILES:
        font_path = os.path.join(FONT_DIR, file_name)
        if os.path.isfile(font_path):
            try:
                return ImageFont.truetype(font_path, font_size)
            except OSError:
                continue

    if not _FONT_FALLBACK_WARNED:
        print(
            f"[Warning] لم يتم العثور على الخط العربي في {FONT_DIR} "
            "— سيتم استخدام الخط الافتراضي (قد لا يظهر التشكيل العربي صحيحًا)."
        )
        _FONT_FALLBACK_WARNED = True
    return ImageFont.load_default()


@lru_cache(maxsize=64)
def _arabic_text_mask(text: str, font_size: int):
    """قصاصة شفافة (mask) للنص العربي، مقصوصة على حدود الحبر الحقيقية.

    مع libraqm نرسم النص المنطقي كما هو وPillow يتولى التشكيل وترتيب الاتجاهين.
    بدونه نشكّل الحروف يدويًا ثم نرتّبها بـ get_display قبل الرسم.
    """
    font = _load_arabic_font(font_size)
    canvas_width = min(4096, max(64, font_size * (len(text) + 4)))
    canvas_height = max(32, font_size * 3)
    probe = Image.new("L", (canvas_width, canvas_height), 0)
    draw = ImageDraw.Draw(probe)
    if _RAQM_AVAILABLE:
        draw.text(
            (font_size, font_size),
            text,
            font=font,
            fill=255,
            direction="rtl",
            language="ar",
        )
    else:
        draw.text(
            (font_size, font_size),
            get_display(arabic_reshaper.reshape(text)),
            font=font,
            fill=255,
        )
    ink_box = probe.getbbox()
    if ink_box is None:
        return None
    return probe.crop(ink_box)


@lru_cache(maxsize=64)
def _fit_arabic_font_size(
    text: str, box_width: int, box_height: int, height_factor: float
) -> int:
    """أكبر حجم خط يجعل النص يدخل بالكامل داخل الصندوق."""
    font_size = max(12, round(box_height * height_factor))
    while font_size > 12:
        mask = _arabic_text_mask(text, font_size)
        if (
            mask is not None
            and mask.width <= box_width - 16
            and mask.height <= box_height - 8
        ):
            return font_size
        font_size -= 2
    return 12


@lru_cache(maxsize=32)
def _layout_arabic_lines(
    text: str, box_width: int, box_height: int, max_lines: int
) -> tuple:
    """يقسّم النص على سطر أو سطرين بأكبر حجم خط يدخل في الصندوق.

    يُجرّب كل عدد أسطر مسموح ويأخذ أكبر حجم بينها،
    لأن السطرين بحجم أكبر يُقرأان من بعيد أفضل من سطر واحد صغير.
    """
    words = text.split()
    if not words or box_width <= 16 or box_height <= 16:
        return 12, ()

    max_width = box_width - 16

    def fits(line: str, font_size: int, max_height: int) -> bool:
        mask = _arabic_text_mask(line, font_size)
        if mask is None:
            return False
        return mask.width <= max_width and mask.height <= max_height

    def wrap(font_size: int, max_height: int) -> list:
        lines = []
        current = []
        for word in words:
            candidate = " ".join(current + [word])
            if current and not fits(candidate, font_size, max_height):
                lines.append(" ".join(current))
                current = [word]
            else:
                current.append(word)
        if current:
            lines.append(" ".join(current))
        return lines

    best_size, best_lines = 0, ()
    for line_count in range(1, max_lines + 1):
        line_height = box_height / line_count
        for font_size in range(max(12, round(line_height * 0.9)), 11, -2):
            lines = wrap(font_size, line_height)
            if len(lines) <= line_count and all(
                fits(line, font_size, line_height) for line in lines
            ):
                if font_size > best_size:
                    best_size, best_lines = font_size, tuple(lines)
                break

    if best_size:
        return best_size, best_lines
    return 12, (" ".join(words),)


@lru_cache(maxsize=64)
def _wrap_arabic_lines(
    text: str, box_width: int, font_size: int, max_lines: int
) -> tuple:
    """يقسّم النص العربي على أسطر بمقاس خط ثابت ويحتفظ بآخر الأسطر فقط.

    في الكلام الحي أهم جزء هو آخر ما قيل، فلو طال النص يخرج الأقدم من أعلى
    ويبقى صندوق البطاقة ثابتًا فلا تتحرك الواجهة مع كل كلمة جديدة.
    """
    words = text.split()
    if not words or max_lines <= 0:
        return ()
    if not _ARABIC_RENDERING_AVAILABLE:
        return (" ".join(words),)

    lines = []
    current = []
    for word in words:
        candidate = " ".join(current + [word])
        mask = _arabic_text_mask(candidate, font_size)
        if current and (mask is None or mask.width > box_width):
            lines.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        lines.append(" ".join(current))
    return tuple(lines[-max_lines:])


def _draw_arabic_paragraph(
    frame,
    text: str,
    box_left: int,
    box_top: int,
    box_right: int,
    box_bottom: int,
    max_lines: int = 2,
) -> bool:
    """يرسم جملة عربية كاملة على سطر أو سطرين، متمركزة، بأكبر حجم ممكن."""
    if not _ARABIC_RENDERING_AVAILABLE:
        return False

    box_width = max(1, box_right - box_left)
    box_height = max(1, box_bottom - box_top)
    font_size, lines = _layout_arabic_lines(text, box_width, box_height, max_lines)
    if not lines:
        return False

    line_height = box_height // max(1, len(lines))
    drew = False
    for index, line in enumerate(lines):
        top = box_top + index * line_height
        drew = _draw_arabic_text(
            frame,
            line,
            box_left,
            top,
            box_right,
            top + line_height,
            align="center",
            height_factor=0.95,
            font_size=font_size,
        ) or drew
    return drew


def _draw_arabic_text(
    frame,
    text: str,
    box_left: int,
    box_top: int,
    box_right: int,
    box_bottom: int,
    align: str = "right",
    height_factor: float = 0.62,
    font_size: int | None = None,
) -> bool:
    """يرسم النص العربي المُشكَّل داخل منطقة محددة (ROI) بأداء عالٍ.

    ``align="right"`` لسطر النص المتكوّن، و``align="center"`` للحرف/الكلمة الكبيرة.
    """
    if not _ARABIC_RENDERING_AVAILABLE or not text:
        return False

    height, width = frame.shape[:2]
    x1, y1 = max(0, box_left), max(0, box_top)
    x2, y2 = min(width, box_right), min(height, box_bottom)
    box_width = x2 - x1
    box_height = y2 - y1
    if box_width <= 1 or box_height <= 1:
        return False

    if font_size is None:
        font_size = _fit_arabic_font_size(
            text, box_width, box_height, height_factor
        )
    mask = _arabic_text_mask(text, font_size)
    if mask is None:
        return False

    text_width, text_height = mask.size
    if align == "center":
        text_x = max(4, (box_width - text_width) // 2)
    elif align == "left":
        text_x = 4
    else:
        text_x = max(4, box_width - text_width - 8)
    text_y = max(0, (box_height - text_height) // 2)

    region = frame[y1:y2, x1:x2]
    # نلزق قناع النص على منطقة النص فقط بدمج ألفا متجهي، بدل تحويل
    # الإطار كله بين OpenCV وPIL. نفس النتيجة البصرية بخطوة أسرع.
    draw_width = min(text_width, box_width - text_x)
    draw_height = min(text_height, box_height - text_y)
    if draw_width <= 0 or draw_height <= 0:
        return False

    alpha = (
        np.asarray(mask, dtype=np.float32)[:draw_height, :draw_width, None] / 255.0
    )
    target = region[text_y : text_y + draw_height, text_x : text_x + draw_width]
    blended = (
        target.astype(np.float32) * (1.0 - alpha)
        + np.asarray(TEXT_COLOR_BGR, dtype=np.float32) * alpha
    )
    target[:] = blended.astype(np.uint8)
    return True
