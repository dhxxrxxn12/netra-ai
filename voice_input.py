"""Voice input for Netra AI: microphone recording + local Whisper transcription.

Uses sounddevice to record and the Hugging Face Whisper-tiny pipeline
(downloads ~75 MB on first use, then fully offline). All heavy imports are
lazy so the command parser can be unit-tested anywhere.
"""

import wave


def record_audio(seconds=4, sample_rate=16000, path="/tmp/netra_voice.wav"):
    """Record `seconds` from the default microphone to a WAV file. Returns path."""
    try:
        import numpy as np
        import sounddevice as sd
    except Exception as exc:
        raise RuntimeError(
            "Microphone library unavailable (pip install sounddevice). "
            f"Original error: {type(exc).__name__}: {exc}"
        ) from exc
    try:
        recording = sd.rec(int(seconds * sample_rate), samplerate=sample_rate, channels=1, dtype="float32")
        sd.wait()
    except Exception as exc:
        raise RuntimeError(
            "Could not record from the microphone. Check your browser/terminal "
            f"camera-and-microphone permission. Original error: {type(exc).__name__}: {exc}"
        ) from exc
    int16 = (np.clip(recording.flatten(), -1, 1) * 32767).astype("int16")
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(int16.tobytes())
    return path


def _read_wav_float(path):
    """Decode a PCM WAV to a float32 mono array (stdlib only).

    Passing an array to the Whisper pipeline avoids its ffmpeg dependency
    (transformers shells out to `ffmpeg` when given a filename).
    """
    import numpy as np

    with wave.open(path, "rb") as wf:
        channels, width, rate, frames = wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes()
        raw = wf.readframes(frames)
    dtype = {1: np.uint8, 2: np.int16, 4: np.int32}[width]
    audio = np.frombuffer(raw, dtype=dtype).astype(np.float32)
    if width == 1:
        audio = (audio - 128) / 128
    elif width == 2:
        audio = audio / 32768
    else:
        audio = audio / 2147483648
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return audio, rate


def transcribe_file(path):
    """Transcribe a WAV file with local Whisper-tiny."""
    from transformers import pipeline

    audio, rate = _read_wav_float(path)
    asr = pipeline("automatic-speech-recognition", model="openai/whisper-tiny")
    result = asr({"raw": audio, "sampling_rate": rate})
    return str(result.get("text", "")).strip()


def is_silent(path, rms_threshold=0.01):
    """True if the WAV audio is essentially silence (Whisper hallucinates on silence)."""
    audio, _rate = _read_wav_float(path)
    if audio.size == 0:
        return True
    rms = float((audio.astype(float) ** 2).mean() ** 0.5)
    return rms < rms_threshold


def listen(seconds=4):
    """Record then transcribe. Returns '' for silence instead of hallucinations."""
    path = record_audio(seconds=seconds)
    if is_silent(path):
        return ""
    return transcribe_file(path)


def capture_camera_frame(camera=0):
    """Capture one photo from a webcam. Returns a PIL RGB image.

    Raises RuntimeError with a permission hint if the camera is unavailable.
    """
    try:
        import cv2
    except Exception as exc:
        raise RuntimeError(f"OpenCV unavailable for camera capture: {type(exc).__name__}: {exc}") from exc
    cap = cv2.VideoCapture(camera)
    try:
        if not cap.isOpened():
            raise RuntimeError(
                f"Could not open camera {camera}. Check camera permission for the "
                "terminal running Streamlit, or try a different camera index."
            )
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError("Camera opened but frame capture failed.")
    finally:
        cap.release()
    from PIL import Image

    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    image.thumbnail((1280, 1280))  # full-HD frames make OCR/YOLO needlessly slow
    return image


def parse_voice_command(transcript):
    """Map a spoken phrase to Netra settings (pure logic, unit-testable).

    Examples:
        "read only the text"            -> text_only
        "describe objects"              -> objects_only
        "what do you see around me"     -> full + scene
        "check this currency note"      -> full + currency
        "who is in front of me"         -> full + faces
    """
    t = " ".join(str(transcript or "").lower().split())
    # Whisper hallucinates stock phrases on silence ("Thank you.", "...").
    core = "".join(c for c in t if c.isalpha() or c.isspace()).strip()
    if not core or core in ("thank you", "thanks", "thank you very much", "bye", "goodbye"):
        return {"transcript": str(transcript or "").strip(), "mode": "full",
                "mode_label": "Full Describe", "scene": False, "currency": False,
                "colors": False, "qr": False,
                "faces": False, "capture": False, "describe": False}

    if any(p in t for p in ("read only", "only the text", "read the text", "only text")):
        mode, mode_label = "text_only", "Read Text Only"
    elif any(p in t for p in ("objects only", "only objects", "find objects", "detect objects")):
        mode, mode_label = "objects_only", "Describe Objects Only"
    else:
        mode, mode_label = "full", "Full Describe"

    return {
        "transcript": str(transcript or "").strip(),
        "mode": mode,
        "mode_label": mode_label,
        "scene": any(p in t for p in ("scene", "surroundings", "around me", "around us")),
        "currency": any(p in t for p in ("currenc", "rupee", "note", "cash", "money")),
        "colors": any(p in t for p in ("colou", "color", "what color", "what colour")),
        "qr": any(p in t for p in ("qr", "barcode", "scan this code", "scan the code")),
        "faces": any(p in t for p in ("face", "who is", "recognis", "recogniz", "person", "people")),
        "capture": any(p in t for p in ("take a photo", "take photo", "capture", "picture",
                                         "click a photo", "what do you see", "describe this",
                                         "look at this", "see this")),
        "describe": bool(t),
    }
