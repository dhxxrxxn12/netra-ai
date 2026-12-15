"""Indian currency note identification (estimate, not a guarantee).

Strategy: EasyOCR reads the big denomination numeral ("500", "₹200" ...).
The largest printed denomination number dominates a note's OCR blocks, so we
score candidate values by text height/area/frequency and use the note's
dominant colour only as a small tie-breaker. No training dataset needed.

Always present the result as an estimate - lighting, folds, the reverse
side, and other printed numbers (serial numbers, years) can mislead OCR.
"""

import colorsys
import re

DENOMINATIONS = [10, 20, 50, 100, 200, 500]
_VALUE_RE = re.compile(r"(?<!\d)(2000|1000|500|200|100|50|20|10)(?!\d)")
_RUPEE_HINT_RE = re.compile(r"(₹|rs\.?|rupees?|hund|fifty|twenty)", re.IGNORECASE)


def color_name_from_rgb(rgb) -> str:
    r, g, b = [min(max(c, 0), 255) / 255 for c in rgb]
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    hue = h * 360
    if s < 0.18:
        return "grey"
    if hue < 15 or hue >= 345:
        return "red"
    if hue < 40:
        return "brown" if v < 0.65 else "orange"
    if hue < 70:
        return "yellow"
    if hue < 160:
        return "green"
    if hue < 200:
        return "cyan/blue-green"
    if hue < 290:
        return "purple/lavender"
    return "pink/magenta"


def _color_matches(rgb, denomination) -> bool:
    if rgb is None:
        return False
    r, g, b = [min(max(c, 0), 255) / 255 for c in rgb]
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    hue = h * 360
    if denomination == 10:    # chocolate brown
        return 15 <= hue < 40 and v < 0.65 and s > 0.2
    if denomination == 20:    # greenish-yellow
        return 35 <= hue < 90 and s > 0.25
    if denomination == 50:    # cyan / blue-green
        return 150 <= hue < 205 and s > 0.2
    if denomination == 100:   # lavender / purple
        return 240 <= hue < 295
    if denomination == 200:   # bright yellow-orange
        return 35 <= hue < 70 and v > 0.55 and s > 0.4
    if denomination == 500:   # steel grey / grey-green
        return s < 0.28
    return False


def choose_best_currency(blocks, avg_rgb=None):
    """Pure scoring logic (unit-testable without any models).

    blocks: [{'text', 'confidence', 'area_ratio', 'height_ratio'}, ...] from OCR.
    Returns {'denomination': int|None, 'level': 'high'|'medium'|'low'|'none',
             'score': float, 'candidates': {denom: score}}
    """
    scores = {}
    counts = {}
    has_rupee_hint = any(_RUPEE_HINT_RE.search(str(b.get("text", ""))) for b in blocks or [])
    for block in blocks or []:
        text = str(block.get("text", "")).replace(",", "")
        for raw in _VALUE_RE.findall(text):
            value = int(raw)
            if value not in DENOMINATIONS:
                continue
            counts[value] = counts.get(value, 0) + 1
            score = scores.get(value, 0.0)
            score += float(block.get("height_ratio", 0.0)) * 10.0
            score += float(block.get("area_ratio", 0.0)) * 5.0
            score += float(block.get("confidence", 0.5))
            if _RUPEE_HINT_RE.search(text):
                score += 1.5
            scores[value] = score

    for value in scores:
        scores[value] += (counts[value] - 1) * 0.75  # repeated mentions help a little
        if has_rupee_hint:
            scores[value] += 0.5
        if _color_matches(avg_rgb, value):
            scores[value] += 0.75

    if not scores:
        return {"denomination": None, "level": "none", "score": 0.0, "candidates": {}}

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    best_value, best_score = ranked[0]
    margin = best_score - (ranked[1][1] if len(ranked) > 1 else 0.0)
    if best_score >= 3.0 and margin >= 1.5:
        level = "high"
    elif best_score >= 1.5:
        level = "medium"
    else:
        level = "low"
    return {
        "denomination": best_value,
        "level": level,
        "score": round(best_score, 2),
        "candidates": {k: round(v, 2) for k, v in ranked},
    }


def average_rgb(image):
    """Average RGB of an image (PIL, file path, or numpy array)."""
    from PIL import Image

    if isinstance(image, (str, bytes)):
        with Image.open(image) as im:
            image = im.convert("RGB").copy()
    elif not isinstance(image, Image.Image):
        image = Image.fromarray(image)
    img = image.convert("RGB").resize((80, 80))
    pixels = [p for p in img.getdata() if not (p[0] > 240 and p[1] > 240 and p[2] > 240)]
    if not pixels:
        pixels = list(img.getdata())
    n = len(pixels)
    return tuple(sum(p[i] for p in pixels) / n for i in range(3))


def analyze_currency(image, blocks):
    """Combine OCR blocks (already extracted) with colour to guess the note."""
    rgb = average_rgb(image)
    result = choose_best_currency(blocks, avg_rgb=rgb)
    result["color_hint"] = color_name_from_rgb(rgb)
    return result


# ---------------- Phase 4: trained YOLO classifier (optional) ----------------
# Trained by train_currency.py. If weights exist they are preferred; the
# OCR+colour heuristic above remains the fallback.
import os

_CURRENCY_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "outputs", "currency_train", "weights", "best.pt"
)
_classifier = None
_classifier_failed = False


def classifier_model_exists():
    return os.path.exists(_CURRENCY_MODEL_PATH)


def classify_currency_image(image, min_prob=0.5):
    """Run the trained classifier. Returns result dict or None if unavailable/low confidence."""
    global _classifier, _classifier_failed
    if _classifier_failed or not classifier_model_exists():
        return None
    try:
        if _classifier is None:
            from ultralytics import YOLO

            _classifier = YOLO(_CURRENCY_MODEL_PATH)
        results = _classifier.predict(source=image, verbose=False)
        probs = results[0].probs
        idx = int(probs.top1)
        prob = float(probs.top1conf)
        label = str(results[0].names.get(idx, ""))
        denomination = int(label) if label.isdigit() else None
        if denomination is None or prob < min_prob:
            return None
        level = "high" if prob >= 0.8 else ("medium" if prob >= 0.65 else "low")
        return {"denomination": denomination, "level": level, "score": round(prob, 3),
                "probability": round(prob, 3), "source": "trained classifier",
                "candidates": {denomination: round(prob, 3)}}
    except Exception:
        _classifier_failed = True
        return None


def cross_check_warning(classifier_result, heuristic_result):
    """Warn when the trained classifier and OCR heuristic disagree confidently.

    Returns a warning string or None. Pure logic, unit-testable.
    """
    if not classifier_result or not heuristic_result:
        return None
    c_denom = classifier_result.get("denomination")
    h_denom = heuristic_result.get("denomination")
    if c_denom and h_denom and c_denom != h_denom and heuristic_result.get("level") in ("high", "medium"):
        return (f"Classifier says ₹{c_denom} but the OCR heuristic says ₹{h_denom} "
                f"({heuristic_result.get('level')} confidence). Verify carefully by touch or with help.")
    return None


def detect_currency(image, min_confidence=0.3):
    """Full path: run OCR on the image, then analyze."""
    from ocr_reader import extract_text_blocks

    blocks = extract_text_blocks(image, min_confidence=min_confidence)
    return analyze_currency(image, blocks)
