"""Known-person alerts: enroll faces (with consent) and identify them later.

Two backends:
- Phase 3: Haar detection + LBPH recognizer (opencv-contrib cv2.face).
- Phase 4: YuNet detection + SFace embeddings (OpenCV DNN models in models/).
  SFace is far more robust to framing/scale, so it is used whenever enrolled
  SFace embeddings exist; LBPH remains as a fallback.

Data lives in outputs/enrolled_faces/ (LBPH) and
outputs/enrolled_faces_sface/embeddings.json (SFace).

Only enroll people who have explicitly agreed to be enrolled.
"""

import json
import os
import re
import urllib.request

import cv2
import numpy as np
from PIL import Image

BASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "enrolled_faces")
SFACE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "enrolled_faces_sface")
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
FACE_SIZE = (200, 200)
# LBPH "confidence" is a distance: 0 = perfect match, larger = worse.
DEFAULT_THRESHOLD = 70.0
# SFace cosine-similarity threshold. OpenCV suggests ~0.363, but measured on
# Olivetti with small enrollments: same-person held-outs scored 0.65-0.72,
# impostors 0.40-0.42 - so 0.50 separates them cleanly here.
SFACE_THRESHOLD = 0.50

YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
             "face_detection_yunet/face_detection_yunet_2023mar.onnx")
SFACE_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
             "face_recognition_sface/face_recognition_sface_2021dec.onnx")
YUNET_PATH = os.path.join(MODELS_DIR, "face_detection_yunet_2023mar.onnx")
SFACE_PATH = os.path.join(MODELS_DIR, "face_recognition_sface_2021dec.onnx")

_cascade = None
_sface = None


def _safe_name(name: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9]+", "_", str(name).strip()).strip("_")
    if not safe:
        raise ValueError("Name must contain letters or numbers.")
    return safe


def _to_gray(image) -> np.ndarray:
    if isinstance(image, Image.Image):
        return np.array(image.convert("L"))
    if isinstance(image, (str, bytes)):
        return np.array(Image.open(image).convert("L"))
    arr = np.asarray(image)
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)  # ndarray input = OpenCV/BGR convention
    return arr


def _to_rgb(image) -> np.ndarray:
    if isinstance(image, Image.Image):
        return np.array(image.convert("RGB"))
    if isinstance(image, (str, bytes)):
        return np.array(Image.open(image).convert("RGB"))
    arr = np.asarray(image)
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    return arr


# ---------------- Phase 3 backend: Haar + LBPH ----------------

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


def enrolled_people(base_dir=BASE_DIR, sface_dir=SFACE_DIR):
    people = set()
    d = _dataset_dir(base_dir)
    if os.path.isdir(d):
        people.update(p.replace("_", " ") for p in os.listdir(d)
                      if os.path.isdir(os.path.join(d, p)) and os.listdir(os.path.join(d, p)))
    store = _load_sface_store(sface_dir)
    people.update(store.keys())
    return sorted(people)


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


def _identify_lbph(image, threshold=DEFAULT_THRESHOLD, base_dir=BASE_DIR):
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


# ---------------- Phase 4 backend: YuNet + SFace ----------------

def _ensure_sface_models():
    os.makedirs(MODELS_DIR, exist_ok=True)
    for url, path in ((YUNET_URL, YUNET_PATH), (SFACE_URL, SFACE_PATH)):
        if not os.path.exists(path):
            print(f"Downloading {os.path.basename(path)} ...")
            urllib.request.urlretrieve(url, path)
    return YUNET_PATH, SFACE_PATH


def _get_sface():
    global _sface
    if _sface is None:
        _ensure_sface_models()
        _sface = cv2.FaceRecognizerSF_create(SFACE_PATH, "")
    return _sface


def _detect_yunet(img_rgb):
    """Return YuNet face rows (15 values each) for an RGB numpy image."""
    _ensure_sface_models()
    h, w = img_rgb.shape[:2]
    detector = cv2.FaceDetectorYN_create(YUNET_PATH, "", (w, h), 0.6, 0.3, 5000)
    detector.setInputSize((w, h))
    _ok, faces = detector.detect(img_rgb)
    if faces is None:
        return []
    return [row for row in faces]


def _sface_embedding(img_rgb, face_row):
    sface = _get_sface()
    aligned = sface.alignCrop(img_rgb, face_row)
    feat = sface.feature(aligned).flatten().astype(float)
    norm = np.linalg.norm(feat)
    return feat / norm if norm > 0 else feat


def _load_sface_store(sface_dir=SFACE_DIR):
    path = os.path.join(sface_dir, "embeddings.json")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _save_sface_store(store, sface_dir=SFACE_DIR):
    os.makedirs(sface_dir, exist_ok=True)
    with open(os.path.join(sface_dir, "embeddings.json"), "w", encoding="utf-8") as f:
        json.dump(store, f)


def enroll_sface_person(name, images, sface_dir=SFACE_DIR):
    """Enroll SFace embeddings. Returns (added, skipped). Largest face per photo."""
    store = _load_sface_store(sface_dir)
    display = str(name).strip()
    added = skipped = 0
    for image in images:
        img = _to_rgb(image)
        rows = _detect_yunet(img)
        if not rows:
            skipped += 1
            continue
        best = max(rows, key=lambda r: float(r[2]) * float(r[3]))
        emb = _sface_embedding(img, best)
        store.setdefault(display, []).append([round(float(v), 5) for v in emb])
        added += 1
    if added:
        _save_sface_store(store, sface_dir)
    return added, skipped


def identify_sface(image, threshold=SFACE_THRESHOLD, sface_dir=SFACE_DIR):
    """Return SFace results, or None if no SFace enrollment exists (use LBPH)."""
    store = _load_sface_store(sface_dir)
    if not store:
        return None
    img = _to_rgb(image)
    h, w = img.shape[:2]
    known_embeddings = [(name, np.array(emb, dtype=float))
                             for name, embs in store.items() for emb in embs]
    results = []
    for row in _detect_yunet(img):
        emb = _sface_embedding(img, row)
        best_name, best_sim = None, -1.0
        for name, ref in known_embeddings:
            sim = float(np.dot(emb, ref))
            if sim > best_sim:
                best_name, best_sim = name, sim
        known = best_sim >= threshold
        x, y, fw, fh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
        results.append({
            "name": best_name if known else "Unknown person",
            "known": bool(known),
            "distance": round((1.0 - best_sim) * 100, 1),
            "similarity": round(best_sim, 3),
            "x_center_norm": round((x + fw / 2) / max(w, 1), 3),
            "area_ratio": round((fw * fh) / max(w * h, 1), 4),
        })
    results.sort(key=lambda r: r["x_center_norm"])
    return results


# ---------------- Unified public API (used by app + live mode) ----------------

def enroll_person(name, images, base_dir=BASE_DIR, sface_dir=SFACE_DIR):
    """Enroll one person into both backends. Returns summary dict."""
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
    if added:
        _train(base_dir)

    sface_added = 0
    try:
        sface_added, _sf_skipped = enroll_sface_person(name, images, sface_dir=sface_dir)
    except Exception:
        sface_added = 0  # LBPH enrollment still valid; SFace is an upgrade path

    if added == 0 and sface_added == 0:
        raise ValueError("No face found in any uploaded photo. "
                         "Use clear, front-facing photos with good light.")
    return {"name": str(name).strip(), "added": added, "skipped": skipped,
            "sface_added": sface_added, "people": enrolled_people(base_dir, sface_dir)}


def identify_faces(image, threshold=DEFAULT_THRESHOLD, base_dir=BASE_DIR, sface_dir=SFACE_DIR):
    """Prefer SFace (robust) when enrolled; fall back to LBPH (threshold is LBPH's)."""
    try:
        res = identify_sface(image, sface_dir=sface_dir)
        if res is not None:
            return res
    except Exception:
        pass
    return _identify_lbph(image, threshold=threshold, base_dir=base_dir)
