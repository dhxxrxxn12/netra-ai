import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from currency import choose_best_currency, color_name_from_rgb, cross_check_warning


def block(text, h=0.05, a=0.02, conf=0.9):
    return {"text": text, "confidence": conf, "height_ratio": h, "area_ratio": a}


class TestChooseCurrency(unittest.TestCase):
    def test_big_500_numeral_wins(self):
        blocks = [block("₹500", h=0.30, a=0.12), block("RESERVE BANK OF INDIA", h=0.05),
                  block("123456", h=0.03)]
        result = choose_best_currency(blocks)
        self.assertEqual(result["denomination"], 500)
        self.assertEqual(result["level"], "high")

    def test_serial_number_ignored(self):
        result = choose_best_currency([block("500123456", h=0.1)])
        self.assertIsNone(result["denomination"])

    def test_no_text_no_currency(self):
        result = choose_best_currency([])
        self.assertIsNone(result["denomination"])
        self.assertEqual(result["level"], "none")

    def test_grey_colour_boosts_500_over_100(self):
        blocks = [block("500", h=0.2, a=0.08), block("100", h=0.2, a=0.08)]
        grey = choose_best_currency(blocks, avg_rgb=(128, 135, 128))
        self.assertEqual(grey["denomination"], 500)

    def test_cross_check_warns_on_confident_disagreement(self):
        warning = cross_check_warning(
            {"denomination": 200}, {"denomination": 500, "level": "high"})
        self.assertIn("₹200", warning)
        self.assertIn("₹500", warning)

    def test_cross_check_silent_when_agreeing_or_unsure(self):
        self.assertIsNone(cross_check_warning(
            {"denomination": 500}, {"denomination": 500, "level": "high"}))
        self.assertIsNone(cross_check_warning(
            {"denomination": 200}, {"denomination": 500, "level": "low"}))
        self.assertIsNone(cross_check_warning(None, {"denomination": 500, "level": "high"}))

    def test_color_names(self):
        self.assertEqual(color_name_from_rgb((128, 128, 128)), "grey")
        self.assertEqual(color_name_from_rgb((255, 0, 0)), "red")


if __name__ == "__main__":
    unittest.main()
