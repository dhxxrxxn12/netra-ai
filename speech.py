"""Text-to-speech helpers.

- synthesize_mp3(): for the Streamlit web app (plays in the browser, needs internet)
- speak_locally(): offline option for running from a plain Python script
"""


def clean_for_speech(text: str, max_chars: int = 1500) -> str:
    text = " ".join(str(text).split()).strip()
    return text[:max_chars]


def synthesize_mp3(text: str, lang: str = "en") -> bytes:
    from gtts import gTTS

    buffer = __import__("io").BytesIO()
    # NOTE: gTTS.save() expects a file path; write_to_fp() is for file-like objects.
    # (save(BytesIO) silently produced a 0-byte MP3 - caught in Phase 2 testing.)
    gTTS(text=clean_for_speech(text), lang=lang).write_to_fp(buffer)
    return buffer.getvalue()


def speak_locally(text: str) -> None:
    import pyttsx3

    engine = pyttsx3.init()
    engine.say(clean_for_speech(text))
    engine.runAndWait()
    engine.stop()
