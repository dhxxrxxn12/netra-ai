import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import cv2
import numpy as np
from PIL import Image

from colors import dominant_colors, name_color
from describer import build_description
from info_finder import find_important_info
from ocr_reader import sort_blocks
from quality import assess_image
from qr_reader import decode_qr


class TestQuality(unittest.TestCase):
    def test_dark_image_warns(self):
        result = assess_image(Image.new("RGB", (200, 200), (10, 10, 10)))
        self.assertTrue(any("dark" in w for w in result["warnings"]))

    def test_bright_image_warns(self):
        result = assess_image(Image.new("RGB", (200, 200), (250, 250, 250)))
        self.assertTrue(any("washed out" in w for w in result["warnings"]))

    def test_sharp_midtone_no_warnings(self):
        arr = np.full((200, 200), 128, dtype=np.uint8)  # mid-grey background
        arr[::20, :] = 255
        arr[:, ::20] = 0
        result = assess_image(Image.fromarray(arr).convert("RGB"))
        self.assertEqual(result["warnings"], [])


class TestColors(unittest.TestCase):
    def test_name_color_primaries(self):
        self.assertEqual(name_color((255, 0, 0)), "red")
        self.assertEqual(name_color((0, 0, 255)), "blue")
        self.assertEqual(name_color((255, 255, 0)), "yellow")
        self.assertEqual(name_color((255, 255, 255)), "white")
        self.assertEqual(name_color((0, 0, 0)), "black")

    def test_dominant_center_color(self):
        img = Image.new("RGB", (200, 200), (255, 255, 255))
        for x in range(50, 150):
            for y in range(50, 150):
                img.putpixel((x, y), (255, 0, 0))
        result = dominant_colors(img, top_n=1)
        self.assertEqual(result[0]["name"], "red")
        self.assertGreater(result[0]["percent"], 30)


class TestInfoFinder(unittest.TestCase):
    def test_expiry_amounts_phones(self):
        blocks = [{"text": "EXP 12/2026"}, {"text": "Total Rs 1,250"},
                  {"text": "Call 9876543210"}, {"text": "Mfg 01/01/2025"}]
        info = find_important_info(blocks)
        self.assertEqual(info["expiry"], ["12/2026"])
        self.assertIn("Rs 1250", info["amounts"])
        self.assertEqual(info["phones"], ["9876543210"])
        self.assertIn("01/01/2025", info["dates"])

    def test_plain_strings_accepted(self):
        info = find_important_info(["Milk Rs 30"])
        self.assertEqual(info["amounts"], ["Rs 30"])


class TestReadingOrder(unittest.TestCase):
    def test_top_done_left_to_right(self):
        blocks = [
            {"text": "second line", "x_center_norm": 0.2, "y_center_norm": 0.5},
            {"text": "first line right", "x_center_norm": 0.8, "y_center_norm": 0.1},
            {"text": "first line left", "x_center_norm": 0.2, "y_center_norm": 0.12},
        ]
        out = [b["text"] for b in sort_blocks(blocks)]
        self.assertEqual(out, ["first line left", "first line right", "second line"])


class TestDescriberAssist(unittest.TestCase):
    def test_caution_first_for_close_center_object(self):
        dets = [{"label": "person", "confidence": 0.9, "x_center_norm": 0.5, "area_ratio": 0.4}]
        out = build_description([], dets, mode="objects_only")
        self.assertTrue(out.startswith("Caution:"), out)

    def test_no_caution_for_side_object(self):
        dets = [{"label": "person", "confidence": 0.9, "x_center_norm": 0.1, "area_ratio": 0.4}]
        out = build_description([], dets, mode="objects_only")
        self.assertNotIn("Caution", out)

    def test_colors_qr_info_and_quality_sentences(self):
        out = build_description(
            [], [], mode="full",
            quality={"warnings": ["Warning: this photo is very dark."]},
            colors=[{"name": "red", "percent": 60}],
            qr_texts=["https://example.com/netra"],
            info={"expiry": ["12/2026"], "amounts": ["Rs 500"], "dates": [], "phones": []},
        )
        self.assertIn("very dark", out)
        self.assertIn("red (60%)", out)
        self.assertIn("QR or barcode found", out)
        self.assertIn("expiry date: 12/2026", out)
        self.assertIn("Rs 500", out)


class TestQR(unittest.TestCase):
    def test_fixture_qr_decodes(self):
        path = os.path.join(os.path.dirname(__file__), "fixtures", "test_qr.png")
        if not os.path.exists(path):
            self.skipTest("QR fixture missing")
        results = decode_qr(path)
        self.assertTrue(any("NETRA-TEST" in r for r in results), results)

    def test_plain_image_no_qr(self):
        img = Image.new("RGB", (200, 200), "white")
        self.assertEqual(decode_qr(img), [])


if __name__ == "__main__":
    unittest.main()
