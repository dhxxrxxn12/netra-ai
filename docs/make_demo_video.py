"""Generate docs/demo.mp4: narrated slide video of Netra AI.

Uses gTTS for narration and the ffmpeg binary shipped with imageio-ffmpeg.
Run:  pip install imageio imageio-ffmpeg gTTS Pillow
      python docs/make_demo_video.py
"""

import os
import subprocess
import textwrap
import wave

from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FFMPEG = None
try:
    import imageio_ffmpeg

    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:
    FFMPEG = "ffmpeg"

W, H = 1280, 720
BG = (18, 20, 24)
FG = (240, 244, 248)
ACCENT = (90, 200, 160)


def font(size, bold=False):
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial Bold.ttf" if bold else "/Library/Fonts/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def make_slide(title, body_lines, image_path=None):
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)
    if image_path:
        photo = Image.open(image_path).convert("RGB")
        photo.thumbnail((560, 560))
        img.paste(photo, (60, 120))
        x_text = 660
    else:
        x_text = 80
    draw.text((x_text, 60), title, fill=ACCENT, font=font(44, bold=True))
    y = 150
    for line in body_lines:
        for wrapped in textwrap.wrap(line, width=44 if image_path else 62):
            draw.text((x_text, y), wrapped, fill=FG, font=font(30))
            y += 42
        y += 14
    return img


def narration_wav(text, index):
    from gtts import gTTS

    mp3_path = f"/tmp/netra_slide_{index}.mp3"
    wav_path = f"/tmp/netra_slide_{index}.wav"
    gTTS(text=text, lang="en").save(mp3_path)
    subprocess.run([FFMPEG, "-y", "-v", "error", "-i", mp3_path, "-ar", "22050", "-ac", "1", wav_path], check=True)
    with wave.open(wav_path) as wf:
        duration = wf.getnframes() / wf.getframerate()
    return wav_path, duration


def main():
    slides = [
        ("Netra AI", ["Vision assistant for blind users.",
                      "Take a photo - Netra reads the text, "
                      "finds objects, describes the scene, "
                      "recognizes known people and currency notes, "
                      "and speaks everything aloud."],
         None,
         "Welcome to Netra A I, a vision assistant for blind users. "
         "Take a photo, and Netra reads the text, finds objects, describes the scene, "
         "recognizes known people and currency notes, and speaks everything aloud."),
        ("Live app (demo mode)", ["Screenshot of the Streamlit app "
                                  "describing a sample market photo: "
                                  "text read by OCR, objects located "
                                  "left, centre and right."],
         os.path.join(ROOT, "docs", "screenshots", "demo_result.png"),
         "This is the live app in demo mode. It read the shop text and located "
         "a person on the left, a bicycle in front, and a car on the right."),
        ("OCR text reading", ["EasyOCR reads signboards, book pages "
                              "and medicine labels from one photo."],
         os.path.join(ROOT, "sample_images", "test_board.png"),
         "OCR reads signboards, book pages and medicine labels from a single photo. "
         "In testing it read Fresh Mart, Open, and Milk Rs 30 perfectly."),
        ("Currency check", ["Trained YOLO classifier (99.2 percent validation), "
                            "with an OCR plus colour heuristic as fallback.",
                            "Always spoken as an estimate - verify by touch."],
         os.path.join(ROOT, "sample_images", "test_currency_500.png"),
         "The currency module uses a trained classifier that scored ninety nine point two percent "
         "on validation, with an OCR and colour heuristic as fallback. It always speaks as an estimate."),
        ("Known people", ["YuNet detection + SFace embeddings.",
                          "Enrolled person recognized; strangers "
                          "announced as unknown people with position."],
         os.path.join(ROOT, "sample_images", "test_two_faces.png"),
         "Faces are detected with YuNet and recognized with SFace embeddings. "
         "In this test photo, the enrolled person was recognized and the other face was announced as unknown."),
        ("Live webcam + voice", ["Continuous narration: python live_webcam.py",
                                 "WebRTC live view in the browser (Phase 4).",
                                 "Code + tests on GitHub."],
         None,
         "Live webcam mode narrates continuously, with a browser based WebRTC view as well. "
         "The full code, tests, and this demo video are on GitHub. Thank you for watching."),
    ]

    os.makedirs("/tmp/netra_slides", exist_ok=True)
    concat_list = []
    wav_files = []
    for i, (title, body, image_path, narration) in enumerate(slides):
        slide = make_slide(title, body, image_path)
        png = f"/tmp/netra_slides/slide_{i}.png"
        slide.save(png)
        wav_path, duration = narration_wav(narration, i)
        segment_seconds = max(4.0, duration + 0.8)
        wav_files.append(wav_path)
        concat_list.append(f"file '{png}'")
        concat_list.append(f"duration {segment_seconds:.2f}")
        print(f"slide {i}: {title!r} narration {duration:.1f}s -> segment {segment_seconds:.1f}s")
    concat_list.append(f"file '{png}'")  # last image repeated (concat demuxer quirk)

    list_path = "/tmp/netra_slides/concat.txt"
    with open(list_path, "w") as f:
        f.write("\n".join(concat_list))

    silent = "/tmp/netra_slides/silent.mp4"
    subprocess.run([FFMPEG, "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", list_path,
                    "-vf", "scale=1280:720,fps=30", "-c:v", "libx264", "-pix_fmt", "yuv420p", silent], check=True)

    wav_list = "/tmp/netra_slides/wavs.txt"
    with open(wav_list, "w") as f:
        for w in wav_files:
            f.write(f"file '{w}'\n")
    narration_all = "/tmp/netra_slides/narration.wav"
    subprocess.run([FFMPEG, "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", wav_list,
                    "-c:a", "pcm_s16le", narration_all], check=True)

    out = os.path.join(ROOT, "docs", "demo.mp4")
    subprocess.run([FFMPEG, "-y", "-v", "error", "-i", silent, "-i", narration_all,
                    "-c:v", "copy", "-c:a", "aac", "-shortest", out], check=True)
    print(f"Wrote {out} ({os.path.getsize(out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
