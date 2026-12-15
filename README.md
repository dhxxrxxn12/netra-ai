# Netra AI - Vision Assistant for Blind Users

**Phase 1 (this build):** Upload or capture a photo -> EasyOCR reads text ->
YOLOv8n finds objects (left / centre / right, close / far) -> one description
paragraph -> spoken audio (gTTS) + downloadable MP3.

No model training needed - all pretrained models.

## Run it

```bash
cd netra-ai
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

> First real (non-Demo) run downloads YOLOv8 weights (~6 MB) and EasyOCR
> detection/recognition models. That is a one-time download; it needs internet.
> Voice (gTTS) also needs internet. The text description works offline.
> Keep **Demo Mode** ON in the sidebar to test the UI/voice before installing
> the heavy ML libraries (EasyOCR/Ultralytics pull in PyTorch).

## Files

| File | Responsibility |
|---|---|
| `app.py` | Streamlit UI - upload/camera, settings, results, audio player |
| `ocr_reader.py` | EasyOCR wrapper (lazy-loaded) |
| `detector.py` | YOLOv8 wrapper (lazy-loaded), returns detections + annotated image |
| `describer.py` | Pure logic: positions from box coordinates, final sentences |
| `speech.py` | gTTS MP3 for the web app; pyttsx3 for offline/local scripts |
| `captioner.py` | BLIP scene captioning (lazy-loaded, optional) |
| `faces.py` | Known-person enrollment + identification (Haar + LBPH, Phase 3) |
| `currency.py` | Indian currency note estimate from OCR + colour (Phase 3) |
| `live_webcam.py` | Continuous real-time webcam narration CLI (Phase 3) |
| `outputs/history.csv` | Auto-generated log of every description (Phase 2) |
| `tests/test_describer.py` | Unit tests for the description logic (stdlib only) |

## Test the logic (no installs needed)

```bash
python3 -m unittest discover -s tests -v
```

## Test images to try in Demo/real mode

1. A shop/street photo with a clear signboard (text + people/vehicles)
2. A book or notes page in good light (text-only mode)
3. Your desk with bottle, book, phone, chair (objects-only mode)

## Phase 1 checklist

- [x] Upload + camera input, large-text accessible UI
- [x] OCR text extraction with confidence filter
- [x] YOLOv8n detection with left/centre/right + closeness, annotated image, result table
- [x] Sentence builder (`describer.py`) + unit tests
- [x] Spoken output (browser audio + MP3 download), Demo Mode fallback
- [x] Install requirements and run one real photo end-to-end
      (verified: EasyOCR read `FRESH MART / OPEN / Milk Rs 30` from
      `sample_images/test_board.png`; YOLOv8n loaded and ran - no COCO
      objects in that synthetic board image, as expected)

## Phase 2 (done)

- [x] BLIP scene captioning (`captioner.py`, optional checkbox in sidebar) -
      verified on test board image. First run downloads the BLIP model (~1 GB).
- [x] Hindi/Tamil language packs (`LANGUAGE_PACKS` in `app.py`): EasyOCR
      reader is now cached per language; voice language follows the pack.
- [x] History log: every description appended to `outputs/history.csv`.
- [x] Bug fix from Phase 1: gTTS `save(BytesIO)` produced a 0-byte MP3;
      `speech.py` now uses `write_to_fp()` (verified: MP3 bytes generated).

## Phase 3 (done)

- [x] **Real-time webcam mode** - `live_webcam.py`: continuous OpenCV loop,
      YOLO detections every `--interval` seconds, spoken when the description
      changes (offline pyttsx3), optional `--scene` (BLIP) and `--faces`.
      Verified: exits gracefully (code 2, clear message) when no camera.
      Note: Streamlit's camera widget only takes snapshots, hence CLI mode.
- [x] **Indian currency recognition** - `currency.py`: OCR reads the big
      denomination numeral; candidates scored by text size/frequency/rupee
      hints + dominant-colour tie-break (no training data needed). Always
      spoken as an estimate with a "verify by touch" disclaimer.
      Verified: synthetic ₹500 test image -> `500, high confidence`;
      non-currency board -> correctly `None`.
- [x] **Known-person alerts** - `faces.py`: Haar detection + LBPH recognizer
      (opencv-contrib `cv2.face`). Enroll from the sidebar with consent;
      announcements like "Rahul is in front of you" / "An unknown person is
      on your left". Crops use a consistent margin for framing normalization.
      Verified on Olivetti faces: enrolled on 7 photos, held-out photos of the
      same person recognized (distances 46.5 / 48.2, threshold 70).

### Phase 3 limitations (honest list)

- Face recognition works best when enrollment photos resemble how the camera
  will be used (similar distance/framing). LBPH is a classic baseline - it
  can miss tight crops and is sensitive to large framing changes.
- Currency ID is an OCR+colour estimate, not a bank-grade authenticator:
  folds, reverse side, serial numbers and poor light can mislead it.
- Live mode needs camera permission for your terminal; run it locally.

## Future ideas

- SFace/YuNet embedding-based face recognition (more robust than LBPH)
- Currency classifier trained on a real Indian notes dataset
- WebRTC live video in the browser (`streamlit-webrtc`)
