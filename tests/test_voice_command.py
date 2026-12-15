import math
import os
import struct
import sys
import tempfile
import unittest
import wave

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from voice_input import is_silent, parse_voice_command


def _wav(path, samples):
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"".join(struct.pack("<h", s) for s in samples))


class TestParseVoiceCommand(unittest.TestCase):
    def test_read_text_only(self):
        r = parse_voice_command("Please read only the text")
        self.assertEqual(r["mode"], "text_only")
        self.assertEqual(r["mode_label"], "Read Text Only")

    def test_objects_only(self):
        r = parse_voice_command("Describe objects only")
        self.assertEqual(r["mode"], "objects_only")

    def test_currency_flag(self):
        r = parse_voice_command("Check this currency note")
        self.assertTrue(r["currency"])
        self.assertEqual(r["mode"], "full")

    def test_faces_and_scene(self):
        r = parse_voice_command("Who is in front of me, describe the surroundings")
        self.assertTrue(r["faces"])
        self.assertTrue(r["scene"])

    def test_default_full_describe(self):
        r = parse_voice_command("What do you see?")
        self.assertEqual(r["mode"], "full")
        self.assertTrue(r["describe"])

    def test_capture_intent(self):
        self.assertTrue(parse_voice_command("Take a photo and describe this")["capture"])
        self.assertTrue(parse_voice_command("What do you see around me")["capture"])
        self.assertFalse(parse_voice_command("Read only the text")["capture"])

    def test_silence_hallucination_ignored(self):
        # Whisper often outputs "Thank you." when given silence (seen in AppTest clicking)
        self.assertFalse(parse_voice_command("Thank you.")["describe"])
        self.assertFalse(parse_voice_command(". . .")["describe"])

    def test_empty_transcript(self):
        r = parse_voice_command("")
        self.assertFalse(r["describe"])
        self.assertEqual(r["mode"], "full")


class TestSilenceGate(unittest.TestCase):
    def test_silent_wav_detected(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "silence.wav")
            _wav(p, [0] * 1600)
            self.assertTrue(is_silent(p))

    def test_loud_tone_not_silent(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "tone.wav")
            _wav(p, [int(20000 * math.sin(i / 10)) for i in range(1600)])
            self.assertFalse(is_silent(p))


if __name__ == "__main__":
    unittest.main()
