"""Netra AI - true real-time webcam mode (command line).

Streamlit's camera widget only takes snapshots, so continuous mode runs as a
local OpenCV program instead: it detects objects every few seconds, optionally
adds BLIP scene summaries / known-face alerts, and speaks changes aloud
(offline pyttsx3 voice). Press Q to quit, S to repeat the last description.

Examples:
    python live_webcam.py                          # objects, voice on
    python live_webcam.py --interval 5 --scene     # + scene summary (slower)
    python live_webcam.py --faces                  # + known-person alerts
    python live_webcam.py --no-voice               # silent, text only
"""

import argparse
import sys
import time

import cv2

from describer import build_description


def main():
    parser = argparse.ArgumentParser(description="Netra AI live webcam narration")
    parser.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    parser.add_argument("--interval", type=float, default=3.0, help="seconds between descriptions")
    parser.add_argument("--no-voice", action="store_true", help="disable spoken output")
    parser.add_argument("--scene", action="store_true", help="add BLIP scene summary (slower)")
    parser.add_argument("--faces", action="store_true", help="add known-person alerts")
    parser.add_argument("--colors", action="store_true", help="add main centre colours of each frame")
    parser.add_argument("--conf", type=float, default=0.40, help="YOLO confidence threshold")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Error: could not open camera {args.camera}. "
              "Check camera permission for your terminal, or try --camera 1.", file=sys.stderr)
        return 2

    from detector import detect_objects

    voice_on = not args.no_voice
    engine = None
    if voice_on:
        try:
            import pyttsx3

            engine = pyttsx3.init()
        except Exception as exc:
            print(f"Voice unavailable ({type(exc).__name__}), continuing silent.")
            voice_on = False

    def speak(text):
        if voice_on and engine is not None:
            try:
                engine.say(text)
                engine.runAndWait()
            except Exception:
                pass

    print("Netra live mode started. Press Q in the video window to quit, S to repeat speech.")
    last_description, last_time = "", 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera frame read failed, stopping.")
                break

            if time.time() - last_time >= args.interval:
                last_time = time.time()
                detections, annotated_rgb = detect_objects(frame, confidence=args.conf)
                scene, faces = None, None
                if args.scene:
                    try:
                        from captioner import caption_image
                        from PIL import Image

                        scene = caption_image(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                    except Exception as exc:
                        print(f"Scene summary failed: {type(exc).__name__}")
                if args.faces:
                    try:
                        from faces import identify_faces

                        faces = identify_faces(frame)
                    except Exception as exc:
                        print(f"Face alerts failed: {type(exc).__name__}")
                quality_result, colors_list = None, None
                try:
                    from quality import assess_image

                    quality_result = assess_image(frame)
                except Exception:
                    quality_result = None
                if args.colors:
                    try:
                        from colors import dominant_colors

                        colors_list = dominant_colors(
                            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), top_n=2)
                    except Exception:
                        colors_list = None
                description = build_description([], detections, mode="objects_only",
                                                scene=scene, faces=faces,
                                                quality=quality_result, colors=colors_list)
                print(f"[{time.strftime('%H:%M:%S')}] {description}")
                if description != last_description:
                    speak(description)
                last_description = description
                display = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR) \
                    if annotated_rgb is not None else frame
            else:
                display = frame

            try:
                cv2.imshow("Netra Live (Q quit, S repeat speech)", display)
            except cv2.error:
                print("No display available; running headless (text/voice only).")
                time.sleep(args.interval)
                if last_description:
                    continue
                break

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            if key in (ord("s"), ord("S")) and last_description:
                speak(last_description)
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
