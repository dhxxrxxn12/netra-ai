"""Netra AI - Phase 3: photo -> OCR + YOLO + BLIP scene + faces + currency -> speech.

Continuous live webcam narration runs from live_webcam.py (OpenCV CLI);
in this web app the Camera tab is a snapshot/live-capture mode.
"""

import csv
import io
import os
from datetime import datetime

import streamlit as st
from PIL import Image

from describer import build_description, closeness_from_area, position_from_x
from image_utils import resize_for_processing
from info_finder import find_important_info
from qr_reader import decode_qr
from quality import assess_image
from speech import synthesize_mp3

# Phase 4: optional live WebRTC video (pip install -r requirements-webrtc.txt).
# Guarded so the photo app keeps working if the extra deps are absent.
try:
    import av
    import cv2 as _cv2
    from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

    WEBRTC_OK = True
except Exception:
    WEBRTC_OK = False

if WEBRTC_OK:
    class NetraLiveProcessor(VideoProcessorBase):
        """Annotate webcam frames with YOLO boxes (runs detection every 10th frame)."""

        def __init__(self):
            self.counter = 0
            self.boxes = []

        def recv(self, frame):
            img = frame.to_ndarray(format="bgr24")
            self.counter += 1
            if self.counter % 10 == 0:
                try:
                    from detector import detect_objects

                    detections, _annotated = detect_objects(img, confidence=0.40)
                    self.boxes = detections
                except Exception:
                    self.boxes = []
            for det in self.boxes:
                x1, y1, x2, y2 = [int(v) for v in det.get("bbox", [0, 0, 0, 0])]
                _cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                _cv2.putText(img, str(det.get("label", "")), (x1, max(y1 - 8, 12)),
                             _cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            return av.VideoFrame.from_ndarray(img, format="bgr24")

st.set_page_config(page_title="Netra AI", page_icon="👁", layout="wide")

st.markdown(
    """
    <style>
    .big-title {font-size: 2.6rem; font-weight: 800;}
    .big-text {font-size: 1.35rem; line-height: 1.6;}
    .stButton button {font-size: 1.25rem; padding: 0.8rem 1.6rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div class="big-title">Netra AI - Vision Assistant</div>', unsafe_allow_html=True)
st.markdown("Upload or take a photo. Netra AI will read the text, find objects, describe the scene, "
            "recognize known people and currency notes, and speak it all.")

MODES = {
    "Full Describe": "full",
    "Read Text Only": "text_only",
    "Describe Objects Only": "objects_only",
}

# label -> (EasyOCR languages, gTTS language)
LANGUAGE_PACKS = {
    "English": (("en",), "en"),
    "Hindi + English": (("hi", "en"), "hi"),
    "Tamil + English": (("ta", "en"), "ta"),
}

DEMO_TEXTS = ["Fresh Mart", "Open", "Milk Rs 30"]
DEMO_DETECTIONS = [
    {"label": "person", "confidence": 0.92, "x_center_norm": 0.20, "area_ratio": 0.30},
    {"label": "bicycle", "confidence": 0.81, "x_center_norm": 0.50, "area_ratio": 0.12},
    {"label": "car", "confidence": 0.74, "x_center_norm": 0.85, "area_ratio": 0.20},
]
DEMO_SCENE = "A busy street market with people and vehicles"
DEMO_FACES = [
    {"name": "Rahul", "known": True, "distance": 42.0, "x_center_norm": 0.50, "area_ratio": 0.12},
    {"name": "Unknown person", "known": False, "distance": 95.0, "x_center_norm": 0.15, "area_ratio": 0.08},
]
DEMO_CURRENCY = {"denomination": 500, "level": "medium", "score": 3.2,
                 "candidates": {500: 3.2}, "color_hint": "grey"}

HISTORY_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs", "history.csv")


def save_history(mode, description, texts, detections, scene, faces, currency):
    """Append every description to outputs/history.csv for later review."""
    os.makedirs(os.path.dirname(HISTORY_PATH), exist_ok=True)
    header = ["timestamp", "mode", "scene", "texts", "objects",
              "people", "currency", "description"]
    if os.path.exists(HISTORY_PATH):  # migrate Phase 2 (6-column) logs
        with open(HISTORY_PATH, encoding="utf-8") as f:
            first = next(csv.reader(f), [])
        if first != header:
            os.rename(HISTORY_PATH, HISTORY_PATH.replace(".csv", "_phase2.csv"))
    new_file = not os.path.exists(HISTORY_PATH)
    with open(HISTORY_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(header)
        writer.writerow([
            datetime.now().isoformat(timespec="seconds"),
            mode,
            scene or "",
            "; ".join(texts),
            "; ".join(d["label"] for d in detections),
            "; ".join(f["name"] for f in (faces or [])),
            (currency or {}).get("denomination") or "",
            description,
        ])


def _voice_command():
    """Record a spoken command (callback: runs before rerun, may set widget state).

    Hands-free loop: a capture intent ("take a photo", "what do you see")
    grabs a webcam frame, stores it, and flags auto-describe so the main
    script processes + speaks it without any further clicks.
    """
    try:
        from voice_input import capture_camera_frame, listen, parse_voice_command

        transcript = listen(seconds=6)
        parsed = parse_voice_command(transcript)
        st.session_state["voice_transcript"] = transcript
        st.session_state["voice_error"] = ""
        if parsed["describe"]:
            st.session_state["mode_label"] = parsed["mode_label"]
            if parsed["scene"]:
                st.session_state["scene_opt"] = True
            if parsed["currency"]:
                st.session_state["currency_opt"] = True
            if parsed.get("colors"):
                st.session_state["colors_opt"] = True
            if parsed["faces"]:
                st.session_state["faces_opt"] = True
            if parsed.get("capture"):
                st.session_state["voice_image"] = capture_camera_frame()
                st.session_state["voice_auto"] = True
    except Exception as exc:
        st.session_state["voice_transcript"] = ""
        st.session_state["voice_error"] = f"{type(exc).__name__}: {exc}"


with st.sidebar:
    st.header("Settings")
    mode_label = st.selectbox("What should Netra do?", list(MODES.keys()), key="mode_label")
    mode = MODES[mode_label]
    object_conf = st.slider("Object detection sensitivity", 0.25, 0.90, 0.40, 0.05)
    ocr_conf = st.slider("Text reading sensitivity", 0.10, 0.90, 0.30, 0.05)
    lang_label = st.selectbox("Language (reading + voice)", list(LANGUAGE_PACKS.keys()))
    ocr_langs, tts_lang = LANGUAGE_PACKS[lang_label]
    enable_scene = st.checkbox(
        "Enable Scene Summary (BLIP - slower, first run downloads the model)",
        value=False, key="scene_opt",
    )
    enable_currency = st.checkbox("Check Indian currency note (estimate only)", value=False, key="currency_opt")
    enable_colors = st.checkbox("Identify main colours (centre of image)", value=False, key="colors_opt")
    enable_faces = st.checkbox("Identify known people (face alerts)", value=False, key="faces_opt")

    st.markdown("---")
    st.header("🎤 Voice Commands")
    st.button("Speak a Command", on_click=_voice_command,
              help="Records 6 seconds. Examples: 'read only the text', "
                   "'check this currency note', 'who is in front of me', "
                   "'take a photo and describe this' (captures + auto-describes)")
    if st.session_state.get("voice_transcript"):
        st.success(f"Heard: “{st.session_state['voice_transcript']}” — settings updated below.")
    if st.session_state.get("voice_error"):
        st.error(f"Voice command failed: {st.session_state['voice_error']}")
    st.caption("Hands-free control for blind users. First use downloads the Whisper-tiny model (~75 MB), "
               "then works offline. Needs microphone permission for the terminal running Streamlit.")
    demo_mode = st.checkbox("Demo Mode (no model download needed)", value=False)
    st.caption(
        "First real run downloads YOLOv8 + EasyOCR models (and BLIP if Scene Summary is on). "
        "Keep Demo Mode ON until `pip install -r requirements.txt` is finished."
    )

    with st.expander("👤 Enroll a known person (consent required)"):
        st.write("Upload 3–5 clear, front-facing photos of ONE person who has agreed to be enrolled.")
        person_name = st.text_input("Person's name", key="enroll_name")
        person_photos = st.file_uploader(
            "Photos of this person", type=["png", "jpg", "jpeg"],
            accept_multiple_files=True, key="enroll_photos",
        )
        if st.button("Enroll Person"):
            if not person_name.strip():
                st.warning("Type the person's name first.")
            elif not person_photos:
                st.warning("Upload at least one clear photo.")
            else:
                try:
                    from faces import enroll_person

                    images = [Image.open(io.BytesIO(p.getvalue())).convert("RGB") for p in person_photos]
                    result = enroll_person(person_name, images)
                    st.success(f"Enrolled {result['name']}: {result['added']} LBPH sample(s) + "
                               f"{result.get('sface_added', 0)} SFace embedding(s) added, "
                               f"{result['skipped']} photo(s) skipped (no face found).")
                except Exception as exc:
                    st.error(f"Enrollment failed ({type(exc).__name__}: {exc}). "
                             "Face recognition needs opencv-contrib-python-headless — "
                             "see README Phase 3 note.")

app_mode = st.sidebar.radio("App mode", ["Photo Describe", "Live Webcam (WebRTC)"])

if app_mode == "Live Webcam (WebRTC)":
    st.header("Live Webcam")
    st.write("Continuous annotated video in the browser. For spoken narration of the "
             "live scene, use the terminal program: `python live_webcam.py --faces`")
    if not WEBRTC_OK:
        st.warning("WebRTC support is not installed. Run: `pip install -r requirements-webrtc.txt`, "
                   "then restart the app.")
    else:
        webrtc_streamer(
            key="netra-live",
            mode=WebRtcMode.SENDRECV,
            video_processor_factory=NetraLiveProcessor,
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )
    st.stop()

tab_upload, tab_camera = st.tabs(["Upload Photo", "Take Photo / Live Snapshot"])
image = None
with tab_upload:
    uploaded = st.file_uploader("Choose an image", type=["png", "jpg", "jpeg"])
    if uploaded:
        image = Image.open(io.BytesIO(uploaded.read())).convert("RGB")
with tab_camera:
    shot = st.camera_input("Take a photo with your camera")
    if shot:
        image = Image.open(io.BytesIO(shot.getvalue())).convert("RGB")
    st.caption("Tip: for CONTINUOUS live narration from your webcam, run "
               "`python live_webcam.py` in a terminal (see README).")

if st.session_state.get("voice_image") is not None:
    image = st.session_state["voice_image"]
    st.caption("📷 Photo captured by voice command")

if image is not None:
    image = resize_for_processing(image)  # cap phone-photo size for faster OCR/YOLO
    st.image(image, caption="Your photo", use_container_width=True)

# ?autodemo=1 in the URL auto-runs Demo Mode (used for screenshots / demo video)
_autodemo = bool(st.query_params.get("autodemo"))
if _autodemo:
    demo_mode = True

_voice_auto = bool(st.session_state.get("voice_auto"))

if _autodemo or _voice_auto or st.button("🔊 Describe This Image", type="primary", disabled=image is None and not demo_mode):
    st.session_state["voice_auto"] = False  # hands-free run fires exactly once
    texts, detections, annotated, scene = [], [], None, None
    faces_list, currency = None, None
    currency_warning = None
    ocr_blocks = []
    quality_result, colors_list, qr_texts, info_result = None, None, None, None

    if demo_mode:
        texts, detections = DEMO_TEXTS, DEMO_DETECTIONS
        if enable_scene and mode != "text_only":
            scene = DEMO_SCENE
        if enable_faces:
            faces_list = DEMO_FACES
        if enable_currency:
            currency = DEMO_CURRENCY
        quality_result = {"warnings": []}
        if enable_colors:
            colors_list = [{"name": "red", "percent": 40}, {"name": "white", "percent": 35}]
        if mode in ("full", "objects_only"):
            qr_texts = ["https://example.com/netra-demo"]
        info_result = find_important_info(DEMO_TEXTS)
        st.info("Demo Mode: showing sample results so you can test the UI, describer and voice.")
    else:
        try:
            quality_result = assess_image(image)
        except Exception:
            quality_result = None
        try:
            qr_texts = decode_qr(image)
        except Exception:
            qr_texts = None
        if enable_colors:
            try:
                from colors import dominant_colors

                colors_list = dominant_colors(image)
            except Exception as exc:
                st.warning(f"Colour identification failed ({type(exc).__name__}: {exc}).")
        need_ocr = mode in ("full", "text_only") or enable_currency
        if need_ocr:
            try:
                from ocr_reader import extract_text_blocks

                with st.spinner("Reading text in the image..."):
                    ocr_blocks = extract_text_blocks(image, min_confidence=ocr_conf, languages=ocr_langs)
                    texts = [b["text"] for b in ocr_blocks]
            except Exception as exc:
                st.error(f"OCR failed ({type(exc).__name__}: {exc}). Is easyocr installed?")
        if ocr_blocks:
            try:
                info_result = find_important_info(ocr_blocks)
            except Exception:
                info_result = None
        if mode in ("full", "objects_only"):
            try:
                from detector import detect_objects

                with st.spinner("Finding objects in the image..."):
                    detections, annotated = detect_objects(image, confidence=object_conf)
            except Exception as exc:
                st.error(f"Object detection failed ({type(exc).__name__}: {exc}). Is ultralytics installed?")
            if enable_scene:
                try:
                    from captioner import caption_image

                    with st.spinner("Summarizing the scene (BLIP)..."):
                        scene = caption_image(image)
                except Exception as exc:
                    st.warning(f"Scene summary failed ({type(exc).__name__}: {exc}). "
                               "Object and text results are unaffected.")
        if enable_faces:
            try:
                from faces import enrolled_people, identify_faces

                if not enrolled_people():
                    st.warning("Face alerts are ON but nobody is enrolled yet — "
                               "use 'Enroll a known person' in the sidebar.")
                else:
                    with st.spinner("Checking for known people..."):
                        faces_list = identify_faces(image)
            except Exception as exc:
                st.warning(f"Face alerts failed ({type(exc).__name__}: {exc}). "
                           "See the opencv-contrib note in the README.")
        if enable_currency:
            try:
                from currency import analyze_currency, classify_currency_image, cross_check_warning

                with st.spinner("Checking currency note..."):
                    heuristic = analyze_currency(image, ocr_blocks)
                    currency = classify_currency_image(image)  # trained model if available
                    if currency is None:
                        currency = heuristic
                        currency["source"] = "OCR + colour heuristic"
                    else:
                        currency_warning = cross_check_warning(currency, heuristic)
            except Exception as exc:
                st.warning(f"Currency check failed ({type(exc).__name__}: {exc}). "
                           "Text/object results are unaffected.")

    if currency_warning:
        st.warning(f"⚠️ Currency cross-check: {currency_warning}")
    description = build_description(texts, detections, mode=mode, scene=scene,
                                    faces=faces_list, currency=currency,
                                    quality=quality_result, colors=colors_list,
                                    qr_texts=qr_texts, info=info_result)
    try:
        save_history(mode, description, texts, detections, scene, faces_list, currency)
    except Exception as exc:
        st.warning(f"Could not save to history log: {type(exc).__name__}.")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📝 Description (also spoken below)")
        st.markdown(f'<div class="big-text">{description}</div>', unsafe_allow_html=True)
        if scene:
            st.subheader("🎬 Scene")
            st.write(scene)
        st.subheader("🔤 Text Found")
        if texts:
            for t in texts:
                st.write(f"- {t}")
        else:
            st.write("No clear text found.")
        if quality_result and quality_result.get("warnings"):
            st.subheader("📸 Photo Quality")
            for warning in quality_result["warnings"]:
                st.warning(warning)
        if info_result and any(info_result.values()):
            st.subheader("⭐ Important Information")
            if info_result.get("expiry"):
                st.write(f"**Expiry:** {', '.join(info_result['expiry'])}")
            if info_result.get("amounts"):
                st.write(f"**Amounts:** {', '.join(info_result['amounts'])}")
            if info_result.get("dates"):
                st.write(f"**Dates:** {', '.join(info_result['dates'])}")
            if info_result.get("phones"):
                st.write(f"**Phones:** {', '.join(info_result['phones'])}")
    with col2:
        st.subheader("📦 Objects Found")
        if detections:
            if annotated is not None:
                st.image(annotated, caption="Objects marked with boxes", use_container_width=True)
            st.table([
                {
                    "Object": d["label"],
                    "Confidence": f"{d['confidence'] * 100:.0f}%",
                    "Position": position_from_x(d["x_center_norm"]),
                    "Closeness": closeness_from_area(d["area_ratio"]).replace(",", "").strip(),
                }
                for d in detections
            ])
        else:
            st.write("No clear objects found.")
        if faces_list is not None:
            st.subheader("👤 People")
            if faces_list:
                st.table([
                    {
                        "Person": f["name"],
                        "Known": "Yes" if f["known"] else "No",
                        "Position": position_from_x(f["x_center_norm"]),
                        "Match distance": f["distance"],
                    }
                    for f in faces_list
                ])
            else:
                st.write("No faces found in this image.")
        if currency is not None:
            st.subheader("💵 Currency Check (estimate)")
            if currency.get("denomination"):
                source = currency.get("source", "OCR + colour heuristic")
                detail = (f"classifier probability {currency['probability']:.0%}"
                          if source == "trained classifier" and "probability" in currency
                          else f"dominant colour: {currency.get('color_hint', 'unknown')}")
                st.write(f"**Possibly a ₹{currency['denomination']} note** — "
                         f"{currency.get('level', 'low')} confidence ({source}, {detail}). "
                         "Please verify by touch or with help; do not rely on this alone for money.")
            else:
                st.write("No currency note could be identified in this image.")

    with col2:
        if colors_list:
            st.subheader("🎨 Main Colours (centre)")
            st.table([{"Colour": c["name"], "Share": f"{c['percent']}%"} for c in colors_list])
        if qr_texts:
            st.subheader("🔲 QR / Barcodes Found")
            for text in qr_texts:
                st.code(text)

    st.subheader("🔊 Listen")
    try:
        audio = synthesize_mp3(description, lang=tts_lang)
        st.audio(audio, format="audio/mp3")
        st.download_button("Download voice as MP3", audio, file_name="netra_description.mp3")
    except Exception as exc:
        st.warning(f"Voice needs internet (gTTS) and failed: {type(exc).__name__}. "
                   "The text description above still works offline.")
