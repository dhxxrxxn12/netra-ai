"""Object detection with pretrained YOLOv8 (nano). Loaded lazily."""

_model = None


def get_model(model_name="yolov8n.pt"):
    global _model
    if _model is None:
        from ultralytics import YOLO  # heavy import, done only on first use

        _model = YOLO(model_name)  # weights auto-download on first run
    return _model


def detect_objects(image, confidence=0.25, model_name="yolov8n.pt"):
    """Return (detections, annotated_image_rgb_or_None).

    detections: [{'label', 'confidence', 'x_center_norm', 'y_center_norm',
                  'area_ratio', 'bbox'}, ...]
    """
    model = get_model(model_name)
    results = model.predict(source=image, conf=confidence, verbose=False)
    result = results[0]
    height, width = result.orig_shape
    image_area = max(width * height, 1)

    detections = []
    for box in result.boxes:
        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
        detections.append({
            "label": result.names[int(box.cls[0])],
            "confidence": round(float(box.conf[0]), 3),
            "x_center_norm": round(((x1 + x2) / 2) / width, 3),
            "y_center_norm": round(((y1 + y2) / 2) / height, 3),
            "area_ratio": round(((x2 - x1) * (y2 - y1)) / image_area, 4),
            "bbox": [round(x1), round(y1), round(x2), round(y2)],
        })

    annotated_rgb = None
    try:
        import cv2

        annotated_bgr = result.plot()
        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    except Exception:
        annotated_rgb = None

    return detections, annotated_rgb
