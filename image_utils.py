"""Image preprocessing helpers (pure Pillow, unit-testable)."""

from PIL import Image


def resize_for_processing(image, max_dim=1600):
    """Downscale an image so its longest side is at most `max_dim` pixels.

    Phone photos are often 4000px - OCR/detection on them is slow and no
    more accurate. Returns a new image; never upscales.
    """
    img = image.convert("RGB") if isinstance(image, Image.Image) else image
    width, height = img.size
    longest = max(width, height)
    if longest <= max_dim:
        return img
    scale = max_dim / longest
    return img.resize((round(width * scale), round(height * scale)), Image.LANCZOS)
