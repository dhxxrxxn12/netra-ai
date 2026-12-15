"""Image-quality guidance for blind photographers.

A blind user cannot see if their photo is dark, washed out, or blurry.
This module measures brightness and sharpness and turns them into spoken
tips *before* the description, so the user can re-take the photo.
"""

import cv2
import numpy as np
from PIL import Image


def _to_gray(image):
    if isinstance(image, Image.Image):
        return np.array(image.convert("L"))
    if isinstance(image, (str, bytes)):
        return np.array(Image.open(image).convert("L"))
    arr = np.asarray(image)
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    return arr


def assess_image(image):
    """Return {'brightness': 0-255, 'blur': Laplacian variance, 'warnings': [...]}."""
    gray = _to_gray(image)
    brightness = float(gray.mean()) if gray.size else 0.0
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var()) if gray.size else 0.0

    warnings = []
    if brightness < 50:
        warnings.append("Warning: this photo is very dark. Please add more light, "
                        "for example face a window or switch on a light, then try again.")
    elif brightness > 215:
        warnings.append("Warning: this photo is washed out by bright light. "
                        "Please reduce the light or move away from the direct source.")
    if blur < 60:
        warnings.append("Warning: this photo is blurry. Please hold the camera steady "
                        "with both hands, wait a moment, and get a little closer.")
    return {"brightness": round(brightness, 1), "blur": round(blur, 1), "warnings": warnings}
