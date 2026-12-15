import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from describer import build_description, closeness_from_area, position_from_x


class TestPosition(unittest.TestCase):
    def test_left_centre_right(self):
        self.assertEqual(position_from_x(0.1), "on your left")
        self.assertEqual(position_from_x(0.5), "in front of you")
        self.assertEqual(position_from_x(0.9), "on your right")

    def test_closeness(self):
        self.assertIn("very close", closeness_from_area(0.5))
        self.assertIn("far", closeness_from_area(0.01))


class TestDescription(unittest.TestCase):
    def setUp(self):
        self.dets = [
            {"label": "person", "confidence": 0.9, "x_center_norm": 0.2, "area_ratio": 0.3},
            {"label": "car", "confidence": 0.7, "x_center_norm": 0.85, "area_ratio": 0.1},
        ]

    def test_full_mode_has_text_and_objects(self):
        out = build_description(["Fresh Mart"], self.dets, mode="full")
        self.assertIn("Fresh Mart", out)
        self.assertIn("person", out)
        self.assertIn("on your left", out)
        self.assertIn("on your right", out)

    def test_text_only_ignores_objects(self):
        out = build_description(["Fresh Mart"], self.dets, mode="text_only")
        self.assertIn("Fresh Mart", out)
        self.assertNotIn("person", out)

    def test_objects_only_ignores_text(self):
        out = build_description(["Fresh Mart"], self.dets, mode="objects_only")
        self.assertIn("person", out)
        self.assertNotIn("Fresh Mart", out)

    def test_empty_input_gives_helpful_message(self):
        out = build_description([], [], mode="full")
        self.assertIn("try again", out)
        self.assertIn("could not read any text", out)
        self.assertIn("could not detect any objects", out)

    def test_scene_included_in_full_mode(self):
        out = build_description(["Fresh Mart"], self.dets, mode="full",
                                scene="A busy street market with people")
        self.assertIn("Scene: A busy street market with people.", out)

    def test_scene_ignored_in_text_only_mode(self):
        out = build_description(["Fresh Mart"], self.dets, mode="text_only",
                                scene="A busy street market")
        self.assertNotIn("Scene:", out)

    def test_known_and_unknown_faces(self):
        faces = [
            {"name": "Rahul", "known": True, "x_center_norm": 0.5, "area_ratio": 0.1},
            {"name": "Unknown person", "known": False, "x_center_norm": 0.1, "area_ratio": 0.1},
        ]
        out = build_description([], [], mode="objects_only", faces=faces)
        self.assertIn("Rahul is in front of you", out)
        self.assertIn("An unknown person is on your left", out)

    def test_currency_sentence_with_disclaimer(self):
        out = build_description([], [], mode="objects_only",
                                currency={"denomination": 500, "level": "medium"})
        self.assertIn("may be a 500 rupee note", out)
        self.assertIn("verify by touch", out)

    def test_currency_not_identified(self):
        out = build_description([], [], mode="objects_only",
                                currency={"denomination": None, "level": "none"})
        self.assertIn("could not identify a currency note", out)

    def test_duplicate_text_removed(self):
        out = build_description(["Open", "open", "OPEN"], [], mode="text_only")
        self.assertEqual(out.lower().count("open"), 1)


if __name__ == "__main__":
    unittest.main()
