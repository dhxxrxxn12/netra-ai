# Netra AI - Vision Assistant for Blind Users

Netra AI turns a photo into a spoken description for blind users:
EasyOCR reads text, YOLOv8 finds objects (with left/centre/right and
close/far positions), BLIP summarizes the scene, SFace recognizes enrolled
people, a trained classifier identifies Indian currency notes, and gTTS
speaks it all. A continuous live-webcam mode (`live_webcam.py`) narrates
surroundings in real time.

![Netra AI app in demo mode](docs/screenshots/demo_result.png)

🎬 **Demo video:** [`docs/demo.mp4`](docs/demo.mp4) (90 seconds, narrated;
regenerate anytime with `python docs/make_demo_video.py`)

## Run it

```bash
cd netra-ai
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Optional Phase 4 extras:

```bash
pip install -r requirements-webrtc.txt   # live browser webcam mode
python train_currency.py                  # retrain currency classifier (needs datasets/indian_currency_raw)
python live_webcam.py --faces             # continuous spoken webcam narration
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
| `faces.py` | Known-person enrollment + identification: SFace/YuNet primary, Haar+LBPH fallback (Phases 3-4) |
| `currency.py` | Currency: trained YOLO classifier if present, else OCR+colour heuristic fallback |
| `train_currency.py` | Trains the currency classifier (dataset: ViratGarg/currency on HF) |
| `live_webcam.py` | Continuous real-time webcam narration CLI (Phase 3) |
| `docs/make_demo_video.py` | Regenerates the narrated `docs/demo.mp4` |
| `voice_input.py` | Voice commands: mic recording + local Whisper-tiny + command parser |
| `quality.py` | Photo-quality tips: too dark / washed out / blurry (spoken first) |
| `colors.py` | Dominant centre colours with names ("red (45%)") |
| `qr_reader.py` | QR/barcode decoding (UPI codes, tickets, product codes) via OpenCV |
| `info_finder.py` | Expiry dates, amounts, dates, phone numbers from OCR text |
| `image_utils.py` | Downscale large phone photos before OCR/YOLO |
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

- Face recognition works best with clear enrollment photos; SFace (Phase 4)
  is much more robust than the LBPH fallback, but extreme angles/light still fail.
- Currency ID (classifier or heuristic) is an estimate, not a bank-grade
  authenticator: folds, reverse side, other denominations in frame, serial
  numbers and poor light can mislead it. Always verify by touch.
- Live mode needs camera permission for your terminal; run it locally.

## Phase 4 (done)

- [x] **SFace/YuNet face recognition** - `faces.py` now enrolls SFace
      embeddings (models auto-download to `models/`, git-ignored) and
      prefers them over LBPH. Cosine threshold 0.50, tuned on Olivetti:
      same-person held-outs scored 0.65-0.72, impostors 0.40-0.42.
      Verified: in a two-face scene photo the enrolled person was
      recognized and the stranger correctly announced as unknown.
- [x] **Trained currency classifier** - `train_currency.py` fine-tunes
      YOLOv8n-cls on ViratGarg/currency (630 images, 7 denominations incl.
      withdrawn ₹2000). **Validation top-1 accuracy 99.2% (125/126)**;
      only one ₹20 image was misclassified. Weights land in
      `outputs/currency_train/` (git-ignored; retrain anytime) and the app
      falls back to the OCR+colour heuristic below 50% classifier confidence.
- [x] **WebRTC live view** - optional browser live mode
      (`pip install -r requirements-webrtc.txt`, then choose
      "Live Webcam (WebRTC)" in the sidebar): annotated YOLO boxes on
      continuous video. Guarded import - the photo app runs without it.
      (Import/server startup verified; interactive camera test needs a browser.)

- [x] **Voice commands** - sidebar "Speak a Command" records 4 seconds,
      transcribes locally with Whisper-tiny (`voice_input.py`), and applies
      settings hands-free: "read only the text", "check this currency note",
      "who is in front of me", "describe the surroundings". Silence
      hallucinations ("Thank you.") are filtered. Verified: spoken test
      audio transcribed exactly and parsed to text_only + currency.
      Capture intents ("take a photo", "what do you see") grab a webcam
      frame (`capture_camera_frame`) and auto-describe + speak it with no
      further clicks (verified via AppTest + on a live captured frame).

### Improvements round

- Silence gate for voice input: quiet recordings return "" instead of
  Whisper hallucinations (RMS energy check before transcription).
- Webcam captures downscaled to 1280px and uploads capped at 1600px
  (`image_utils.py`) - phone photos made OCR/YOLO needlessly slow.
- Clearer empty result: full mode now says it could not read text *and*
  found no objects, with concrete re-try tips.
- Currency cross-check: if the trained classifier and OCR heuristic
  confidently disagree, the app warns with both denominations.
- Voice command recording window widened to 6 seconds for longer phrases.

### Blind-user assist features

- **Photo-quality guidance** (`quality.py`): brightness + blur measured on
  every photo; spoken tips first ("very dark - add light", "blurry - hold
  steady and get closer") so blind photographers can re-take successfully.
- **Colour identification** (`colors.py`): dominant colours of the image
  centre with names/percentages ("red (45%), white (30%)") - now also a
  voice command ("what colour is this?") and `--colors` in live mode.
- **QR/barcode reading** (`qr_reader.py`): UPI codes, tickets and product
  barcodes decoded with OpenCV and spoken (truncated in speech, full text
  shown on screen).
- **Important-information finder** (`info_finder.py`): expiry dates,
  amounts (₹/Rs/total), dates and phone numbers pulled out of OCR text and
  spoken as their own section - medicine strips, bills, receipts.
- **Reading-order OCR**: blocks sorted top-to-bottom, left-to-right so
  documents are heard in page order.
- **Safety caution**: a large object dead-centre is announced first -
  "Caution: a person is very close in front of you."

## Future ideas

- Multi-note / partial-note handling and real-notes field testing
- On-device phone app wrapper (e.g. Streamlit mobile capture flow)
- Hindi/Tamil end-to-end field test with real printed text photos
