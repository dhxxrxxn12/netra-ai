"""OCR with EasyOCR. Loaded lazily so the app still opens without it installed."""

_readers = {}


def get_reader(languages=("en",)):
    key = tuple(languages)
    if key not in _readers:
        import easyocr  # heavy import, done only on first use

        _readers[key] = easyocr.Reader(list(key), gpu=False, verbose=False)
    return _readers[key]


def _image_size(image):
    """Best-effort (width, height) for a PIL image, path, or numpy array."""
    try:
        from PIL import Image

        if isinstance(image, Image.Image):
            return image.size
        if isinstance(image, (str, bytes)):
            with Image.open(image) as im:
                return im.size
        shape = image.shape  # numpy array
        return int(shape[1]), int(shape[0])
    except Exception:
        return 1, 1


def extract_text_blocks(image, min_confidence=0.3, languages=("en",)):
    """Return OCR blocks with text, confidence and normalized geometry.

    Geometry (width_ratio/height_ratio/area_ratio) lets other modules judge
    how prominent a piece of text is - e.g. the big denomination numeral on
    a currency note vs. small serial numbers.
    """
    width, height = _image_size(image)
    # EasyOCR rejects PIL images ("Invalid input type") - normalize to ndarray.
    # (The Streamlit app passes PIL images; CLI tests used file paths.)
    try:
        from PIL import Image as PILImage

        if isinstance(image, PILImage.Image):
            import numpy as np

            image = np.asarray(image.convert("RGB"))
    except Exception:
        pass
    reader = get_reader(languages)
    results = reader.readtext(image)
    blocks = []
    for bbox, text, prob in results:
        text = " ".join(str(text).split()).strip()
        if not text or float(prob) < min_confidence:
            continue
        xs = [float(p[0]) for p in bbox]
        ys = [float(p[1]) for p in bbox]
        bw, bh = max(xs) - min(xs), max(ys) - min(ys)
        blocks.append({
            "text": text,
            "confidence": round(float(prob), 3),
            "x_center_norm": round(((min(xs) + max(xs)) / 2) / max(width, 1), 3),
            "y_center_norm": round(((min(ys) + max(ys)) / 2) / max(height, 1), 3),
            "width_ratio": round(bw / max(width, 1), 4),
            "height_ratio": round(bh / max(height, 1), 4),
            "area_ratio": round((bw * bh) / max(width * height, 1), 4),
        })
    return sort_blocks(blocks)


def sort_blocks(blocks):
    """Reading order: top-to-bottom rows (bucketed by y), left-to-right in a row.

    EasyOCR returns blocks in detection order, which scrambles multi-line
    documents - a blind listener hears the page in the wrong order.
    """
    def key(b):
        y = float(b.get("y_center_norm", 0.5))
        return (round(y * 12), float(b.get("x_center_norm", 0.5)))

    return sorted(blocks or [], key=key)


def extract_texts(image, min_confidence=0.3, languages=("en",)):
    return [b["text"] for b in extract_text_blocks(image, min_confidence, languages)]
