"""QR code and barcode reading (UPI codes, tickets, product codes).

Uses OpenCV's built-in detectors - no extra models or API keys.
"""

import cv2
import numpy as np
from PIL import Image


def _to_array(image):
    if isinstance(image, Image.Image):
        return np.array(image.convert("RGB"))
    if isinstance(image, (str, bytes)):
        return np.array(Image.open(image).convert("RGB"))
    return np.asarray(image)


def decode_qr(image):
    """Return a list of decoded QR/barcode strings found in the image."""
    img = _to_array(image)
    results = []

    try:
        detector = cv2.QRCodeDetector()
        ok, decoded_info, _points, _straight = detector.detectAndDecodeMulti(img)
        if ok:
            results.extend(t for t in decoded_info if t)
        if not results:
            data, _points, _straight = detector.detectAndDecode(img)
            if data:
                results.append(data)
    except Exception:
        pass

    try:
        if hasattr(cv2, "barcode"):
            barcode = cv2.barcode.BarcodeDetector()
            ok, decoded_info, _types, _points = barcode.detectAndDecodeWithType(img)
            if ok:
                results.extend(t for t in decoded_info if t)
    except Exception:
        pass

    seen, out = set(), []
    for text in results:
        text = str(text).strip()
        if text and text not in seen:
            seen.add(text)
            out.append(text)
    return out
