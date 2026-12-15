"""Colour identification: main colours of the image centre (what the user
is pointing the camera at - clothes, fruit, objects held in hand).

Uses PIL median-cut quantization to find dominant colours, then names them
with a simple HSV mapping.
"""

import colorsys

from PIL import Image


def name_color(rgb):
    """Map an (r, g, b) 0-255 tuple to a basic colour name."""
    r, g, b = [min(max(c, 0), 255) / 255 for c in rgb]
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    hue = h * 360
    if v < 0.12:
        return "black"
    if s < 0.12:
        return "white" if v > 0.85 else ("light grey" if v > 0.55 else "dark grey")
    if hue < 15 or hue >= 345:
        return "red"
    if hue < 45:
        return "brown" if v < 0.55 else "orange"
    if hue < 70:
        return "yellow"
    if hue < 160:
        return "green"
    if hue < 200:
        return "cyan"
    if hue < 260:
        return "blue"
    if hue < 290:
        return "purple"
    return "pink"


def _to_pil(image):
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, (str, bytes)):
        return Image.open(image).convert("RGB")
    return Image.fromarray(image).convert("RGB")


def dominant_colors(image, top_n=3, center=True):
    """Return [{'name', 'rgb', 'percent'}, ...] for the centre region (or whole image)."""
    img = _to_pil(image)
    if center:  # the user points the camera at the subject of interest
        w, h = img.size
        img = img.crop((w // 4, h // 4, 3 * w // 4, 3 * h // 4))
    small = img.resize((100, 100))
    quantized = small.quantize(colors=8, method=Image.MEDIANCUT)
    palette = quantized.getpalette()
    counts = sorted(quantized.getcolors() or [], reverse=True)
    total = sum(c for c, _idx in counts) or 1
    results = []
    seen_names = set()
    for count, idx in counts:
        rgb = tuple(palette[idx * 3: idx * 3 + 3])
        name = name_color(rgb)
        if name in seen_names:
            continue
        seen_names.add(name)
        results.append({"name": name, "rgb": rgb, "percent": round(100 * count / total)})
        if len(results) >= top_n:
            break
    return results
