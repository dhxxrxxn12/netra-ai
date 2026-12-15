import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from PIL import Image

from image_utils import resize_for_processing


class TestResize(unittest.TestCase):
    def test_large_image_downscaled(self):
        out = resize_for_processing(Image.new("RGB", (4000, 2000)), max_dim=1600)
        self.assertEqual(out.size, (1600, 800))

    def test_small_image_unchanged(self):
        out = resize_for_processing(Image.new("RGB", (800, 600)), max_dim=1600)
        self.assertEqual(out.size, (800, 600))

    def test_never_upscale_portrait(self):
        out = resize_for_processing(Image.new("RGB", (1000, 3000)), max_dim=1500)
        self.assertEqual(out.size, (500, 1500))


if __name__ == "__main__":
    unittest.main()
