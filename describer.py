"""Turn raw OCR + detection results into a spoken-friendly description.

This module has no heavy dependencies, so it can be unit-tested anywhere.
"""


def _article(word: str) -> str:
    return "an" if word[:1].lower() in "aeiou" else "a"


def position_from_x(x_center_norm: float) -> str:
    """Map a normalized x-centre (0..1 across the image) to a spoken position."""
    if x_center_norm < 0.33:
        return "on your left"
    if x_center_norm <= 0.66:
        return "in front of you"
    return "on your right"


def closeness_from_area(area_ratio: float) -> str:
    """Estimate closeness from bounding-box area relative to the whole image."""
    if area_ratio > 0.35:
        return ", very close to you"
    if area_ratio > 0.15:
        return ", close to you"
    if area_ratio > 0.05:
        return ", a little away from you"
    return ", a little far away"


def _clean_texts(texts):
    cleaned = []
    seen = set()
    for text in texts or []:
        text = " ".join(str(text).split()).strip()
        key = text.lower()
        if text and key not in seen:
            seen.add(key)
            cleaned.append(text)
    return cleaned


def build_description(texts, detections, mode="full", scene=None, faces=None, currency=None,
                      quality=None, colors=None, qr_texts=None, info=None):
    """Build the final description that will be shown and spoken.

    texts: list[str] from OCR
    detections: list[dict] with keys label, confidence, x_center_norm, area_ratio
    mode: "full" | "text_only" | "objects_only"
    scene: optional one-line BLIP caption (used in full/objects modes)
    faces: optional [{'name', 'known', 'x_center_norm'}, ...] from faces.py
    currency: optional result dict from currency.py (None = check not run)
    quality: optional {'warnings': [...]} from quality.py (safety tips first)
    colors: optional [{'name', 'percent'}, ...] dominant centre colours
    qr_texts: optional list of decoded QR/barcode strings
    info: optional {'expiry','dates','amounts','phones'} from info_finder.py
    """
    parts = []

    # Safety first: a large object dead-centre is likely an obstacle in the path.
    if mode in ("full", "objects_only"):
        for det in sorted(detections or [], key=lambda d: d.get("confidence", 0), reverse=True):
            x = float(det.get("x_center_norm", 0.5))
            if 0.33 <= x <= 0.66 and float(det.get("area_ratio", 0)) >= 0.15:
                label = str(det.get("label", "object")).replace("_", " ")
                parts.append(f"Caution: {_article(label)} {label} is very close in front of you.")
                break

    if quality and quality.get("warnings"):
        parts.append(" ".join(quality["warnings"]))

    if mode in ("full", "objects_only") and scene:
        scene_text = " ".join(str(scene).split()).strip().rstrip(".")
        if scene_text:
            parts.append(f"Scene: {scene_text}.")

    if mode in ("full", "text_only"):
        clean = _clean_texts(texts)
        if clean:
            joined = "; ".join(clean[:20])
            parts.append(f"Text found in the image: {joined}.")
        elif mode == "text_only":
            parts.append("I could not clearly read any text in this image. "
                         "Please try again with better light and a closer photo.")

    if mode in ("full", "objects_only"):
        ordered = sorted(detections or [], key=lambda d: d.get("confidence", 0), reverse=True)
        if ordered:
            sentences = []
            for det in ordered[:8]:
                label = str(det.get("label", "object")).replace("_", " ")
                pos = position_from_x(float(det.get("x_center_norm", 0.5)))
                close = closeness_from_area(float(det.get("area_ratio", 0.0)))
                sentences.append(f"{_article(label)} {label} {pos}{close}")
            parts.append("Objects detected: " + "; ".join(sentences) + ".")
        elif mode == "objects_only":
            parts.append("I could not clearly detect any objects in this image.")

    if mode in ("full", "objects_only") and faces:
        sentences = []
        for face in faces:
            pos = position_from_x(float(face.get("x_center_norm", 0.5)))
            if face.get("known"):
                sentences.append(f"{face.get('name', 'A known person')} is {pos}")
            else:
                sentences.append(f"An unknown person is {pos}")
        parts.append("People detected: " + "; ".join(sentences) + ".")

    if currency is not None:
        denom = currency.get("denomination")
        if denom:
            parts.append(
                f"Currency check: this may be a {denom} rupee note "
                f"({currency.get('level', 'low')} confidence). Please verify by touch "
                f"or with help, because a camera can be misled by light and folds."
            )
        else:
            parts.append("Currency check: I could not identify a currency note in this image.")

    if mode in ("full", "objects_only") and colors:
        top = ", ".join(f"{c.get('name')} ({c.get('percent')}%)" for c in colors[:3])
        parts.append(f"Main colours in the centre of the image: {top}.")

    if qr_texts:
        for text in qr_texts[:2]:
            shown = str(text)[:160]
            parts.append(f"QR or barcode found: {shown}")

    if mode in ("full", "text_only") and info:
        bits = []
        if info.get("expiry"):
            bits.append("Possible expiry date: " + ", ".join(info["expiry"]))
        if info.get("amounts"):
            bits.append("Amounts found: " + ", ".join(info["amounts"]))
        if info.get("dates"):
            bits.append("Dates found: " + ", ".join(info["dates"]))
        if info.get("phones"):
            bits.append("Phone numbers found: " + ", ".join(info["phones"]))
        if bits:
            parts.append("Important information. " + "; ".join(bits) + ".")

    if not parts:
        if mode == "full":
            return ("I could not read any text and could not detect any objects in this image. "
                    "Please try again: add more light, hold the camera steady, "
                    "and get closer to the shop board, book page, or objects.")
        return ("I could not clearly understand this image. "
                "Please try again with better light and a closer photo.")

    return " ".join(parts)
