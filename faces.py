"""Known-person alerts: enroll faces (with consent) and identify them later.

Backend: OpenCV Haar detection + LBPH recognizer (opencv-contrib, cv2.face).
Data lives in outputs/enrolled_faces/: dataset/<person>/*.npy crops + model.yml.

Only enroll people who have explicitly agreed to be enrolled.
"""

import json
import os
import re

import cv2
import numpy as np
from PIL import Image

BASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "enrolled_faces")
FACE_SIZE = (200, 200)
# LBPH "confidence" is a distance: 0 = perfect match, larger = worse.
# Tuned on the Olivetti faces dataset (see README); raise/lower if needed.
DEFAULT_THRESHOLD = 70.0

_cascade = None


def _safe_name(name: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9]+", "_", str(name).strip()).strip("_")
    if not safe:
        raise ValueError("Name must contain letters or numbers.")
    return safe


def _to_gray(image) -> np.ndarray:
    if isinstance(image, Image.Image):
        return np.array(image.convert("L"))
    arr = np.asarray(image)
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)  # ndarray input = OpenCV/BGR convention
    return arr


def _get_cascade():
    global _cascade
    if _cascade is None:
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        _cascade = cv2.CascadeClassifier(path)
        if _cascade.empty():
            raise RuntimeError(f"Could not load face cascade from {path}. "
                               "Install opencv-contrib-python-headless.")
    return _cascade


def detect_face_boxes(image):
    """Return [{'x','y','w','h','x_center_norm','area_ratio'}, ...] largest first."""
    gray = _to_gray(image)
    h, w = gray.shape[:2]
    scale = 1.0
    work = gray
    if min(h, w) < 200:  # tiny images (e.g. dataset crops) detect poorly; upscale first
        scale = 256 / max(min(h, w), 1)
        work = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    faces = _get_cascade().detectMultiScale(work, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    if len(faces) == 0:
        # Tight face crops (face fills the frame) often miss Haar detection.
        # Retry with a replicated border around the image, then map back.
        pad = max(int(min(work.shape[:2]) * 0.15), 10)
        padded = cv2.copyMakeBorder(work, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        retry = _get_cascade().detectMultiScale(padded, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
        faces = []
        for x, y, fw, fh in retry:
            faces.append([max(x - pad, 0), max(y - pad, 0), fw, fh])
    boxes = []
    for x, y, fw, fh in faces:
        x, y, fw, fh = float(x) / scale, float(y) / scale, float(fw) / scale, float(fh) / scale
        x1, y1 = max(x, 0.0), max(y, 0.0)
        x2, y2 = min(x + fw, float(w)), min(y + fh, float(h))  # clip padded boxes to image
        cw, ch = max(x2 - x1, 0.0), max(y2 - y1, 0.0)
        boxes.append({
            "x": int(x1), "y": int(y1), "w": int(cw), "h": int(ch),
            "x_center_norm": round(float((x1 + cw / 2) / max(w, 1)), 3),
            "area_ratio": round(float((cw * ch) / max(w * h, 1)), 4),
        })
    boxes.sort(key=lambda b: b["w"] * b["h"], reverse=True)
    return boxes


def _face_crop(gray, box):
    # Expand the box by a consistent margin so enrollment crops (often tight
    # photos) and scene-photo crops (smaller faces) are framed similarly.
    # LBPH is sensitive to framing differences.
    x, y, fw, fh = box["x"], box["y"], box["w"], box["h"]
    mx, my = int(fw * 0.25), int(fh * 0.25)
    crop = gray[max(y - my, 0):y + fh + my, max(x - mx, 0):x + fw + mx]
    if crop.size == 0:
        return None
    return cv2.resize(crop, FACE_SIZE, interpolation=cv2.INTER_AREA)


def _dataset_dir(base_dir):
    return os.path.join(base_dir, "dataset")


def enrolled_people(base_dir=BASE_DIR):
    d = _dataset_dir(base_dir)
    if not os.path.isdir(d):
        return []
    return sorted(p.replace("_", " ") for p in os.listdir(d)
                  if os.path.isdir(os.path.join(d, p)) and os.listdir(os.path.join(d, p)))


def _train(base_dir=BASE_DIR):
    d = _dataset_dir(base_dir)
    people = sorted(p for p in os.listdir(d) if os.path.isdir(os.path.join(d, p)))
    faces, labels = [], []
    for idx, slug in enumerate(people):
        pdir = os.path.join(d, slug)
        for fname in sorted(os.listdir(pdir)):
            if fname.endswith(".npy"):
                faces.append(np.load(os.path.join(pdir, fname)))
                labels.append(idx)
    if not faces:
        raise RuntimeError("No enrolled face samples to train on.")
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(labels))
    os.makedirs(base_dir, exist_ok=True)
    recognizer.save(os.path.join(base_dir, "model.yml"))
    with open(os.path.join(base_dir, "labels.json"), "w", encoding="utf-8") as f:
        json.dump({str(i): slug.replace("_", " ") for i, slug in enumerate(people)}, f)
    return [slug.replace("_", " ") for slug in people]


def model_exists(base_dir=BASE_DIR):
    return os.path.exists(os.path.join(base_dir, "model.yml"))


def enroll_person(name, images, base_dir=BASE_DIR):
    """Enroll one person from photos. Uses the largest face in each photo.

    Returns {'name', 'added', 'skipped', 'people'}.
    """
    slug = _safe_name(name)
    pdir = os.path.join(_dataset_dir(base_dir), slug)
    os.makedirs(pdir, exist_ok=True)
    existing = len([f for f in os.listdir(pdir) if f.endswith(".npy")])
    added = skipped = 0
    for image in images:
        boxes = detect_face_boxes(image)
        if not boxes:
            skipped += 1
            continue
        crop = _face_crop(_to_gray(image), boxes[0])
        if crop is None:
            skipped += 1
            continue
        np.save(os.path.join(pdir, f"{slug}_{existing + added:03d}.npy"), crop)
        added += 1
    if added == 0:
        raise ValueError("No face found in any uploaded photo. "
                         "Use clear, front-facing photos with good light.")
    people = _train(base_dir)
    return {"name": str(name).strip(), "added": added, "skipped": skipped, "people": people}


def identify_faces(image, threshold=DEFAULT_THRESHOLD, base_dir=BASE_DIR):
    """Return [{'name', 'known', 'distance', 'x_center_norm', 'area_ratio'}, ...]."""
    if not model_exists(base_dir):
        return []
    with open(os.path.join(base_dir, "labels.json"), encoding="utf-8") as f:
        labels = json.load(f)
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(os.path.join(base_dir, "model.yml"))

    gray = _to_gray(image)
    results = []
    for box in detect_face_boxes(image):
        crop = _face_crop(gray, box)
        if crop is None:
            continue
        label, distance = recognizer.predict(crop)
        known = float(distance) <= threshold
        results.append({
            "name": labels.get(str(int(label)), "Unknown person") if known else "Unknown person",
            "known": bool(known),
            "distance": round(float(distance), 1),
            "x_center_norm": box["x_center_norm"],
            "area_ratio": box["area_ratio"],
        })
    return results
