"""Outpaint context: mirrored tiling of the original into the new area and a soft mask transition inward."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from PIL import Image  # noqa: E402

from core import config, image_engine  # noqa: E402


def _gradient_image(w: int, h: int) -> Image.Image:
    im = Image.new("RGB", (w, h))
    im.putdata([(x * 255 // max(1, w - 1), y * 255 // max(1, h - 1), (x + y) % 256) for y in range(h) for x in range(w)])
    return im


class MirroredPaddingTests(unittest.TestCase):
    def test_original_stays_in_place_and_neighbours_are_mirrors(self):
        src = _gradient_image(8, 6)
        canvas = image_engine._pad_image_mirrored(src, 24, 18, 8, 6)
        self.assertEqual(canvas.size, (24, 18))
        self.assertEqual(canvas.crop((8, 6, 16, 12)).tobytes(), src.tobytes())
        left = canvas.crop((0, 6, 8, 12))
        self.assertEqual(left.tobytes(), src.transpose(Image.Transpose.FLIP_LEFT_RIGHT).tobytes())
        top = canvas.crop((8, 0, 16, 6))
        self.assertEqual(top.tobytes(), src.transpose(Image.Transpose.FLIP_TOP_BOTTOM).tobytes())
        corner = canvas.crop((0, 0, 8, 6))
        self.assertEqual(corner.tobytes(), src.transpose(Image.Transpose.ROTATE_180).tobytes())

    def test_border_is_continuous(self):
        src = _gradient_image(8, 6)
        canvas = image_engine._pad_image_mirrored(src, 24, 6, 8, 0)
        for y in range(6):
            self.assertEqual(canvas.getpixel((7, y)), canvas.getpixel((8, y)))
            self.assertEqual(canvas.getpixel((15, y)), canvas.getpixel((16, y)))

    def test_padding_wider_than_the_picture_and_odd_split(self):
        src = _gradient_image(5, 5)
        canvas = image_engine._pad_image_mirrored(src, 23, 9, 9, 2)
        self.assertEqual(canvas.size, (23, 9))
        self.assertEqual(canvas.crop((9, 2, 14, 7)).tobytes(), src.tobytes())
        mirror = src.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        self.assertEqual(canvas.crop((4, 2, 9, 7)).tobytes(), mirror.tobytes())
        self.assertEqual(canvas.crop((14, 2, 19, 7)).tobytes(), mirror.tobytes())
        self.assertEqual(canvas.crop((19, 2, 23, 7)).tobytes(), src.crop((0, 0, 4, 5)).tobytes())

    def test_one_sided_padding(self):
        src = _gradient_image(6, 6)
        canvas = image_engine._pad_image_mirrored(src, 12, 6, 0, 0)
        self.assertEqual(canvas.crop((0, 0, 6, 6)).tobytes(), src.tobytes())
        self.assertEqual(canvas.crop((6, 0, 12, 6)).tobytes(), src.transpose(Image.Transpose.FLIP_LEFT_RIGHT).tobytes())


class OutpaintMaskTests(unittest.TestCase):
    def setUp(self):
        self._saved = config.OUTPAINT_BLEND_PERCENT
        config.OUTPAINT_BLEND_PERCENT = 10

    def tearDown(self):
        config.OUTPAINT_BLEND_PERCENT = self._saved

    def test_ramp_reaches_into_original_only_on_extended_sides(self):
        # original 200x200 at x 100..300, full height: only left/right extended
        mask = image_engine._make_Mask_for_outpaint(400, 200, 200, 200, 100, 0)
        self.assertEqual(image_engine._outpaint_blend_px(200, 200), 20)
        self.assertGreater(mask.getpixel((50, 100)), 250)
        self.assertGreater(mask.getpixel((105, 100)), 128)  # inside the original, near the left border
        self.assertGreater(mask.getpixel((295, 100)), 128)
        self.assertLess(mask.getpixel((200, 100)), 5)  # centre untouched
        self.assertLess(mask.getpixel((200, 2)), 5)  # top/bottom not extended: no ramp there
        self.assertLess(mask.getpixel((200, 197)), 5)
        self.assertLess(mask.getpixel((135, 100)), 20)  # ramp ended
        self.assertGreater(mask.getpixel((108, 100)), mask.getpixel((118, 100)))  # decreasing inward

    def test_vertical_extension_and_corners(self):
        mask = image_engine._make_Mask_for_outpaint(200, 400, 200, 200, 0, 100)
        self.assertGreater(mask.getpixel((100, 105)), 128)
        self.assertGreater(mask.getpixel((100, 295)), 128)
        self.assertLess(mask.getpixel((100, 200)), 5)
        self.assertLess(mask.getpixel((2, 200)), 5)

    def test_zero_percent_keeps_original_outside_mask(self):
        config.OUTPAINT_BLEND_PERCENT = 0
        mask = image_engine._make_Mask_for_outpaint(400, 200, 200, 200, 100, 0)
        self.assertEqual(image_engine._outpaint_blend_px(200, 200), 0)
        self.assertLess(mask.getpixel((120, 100)), 5)

    def test_blend_is_capped(self):
        config.OUTPAINT_BLEND_PERCENT = 25
        self.assertEqual(image_engine._outpaint_blend_px(200, 400), 50)
        config.OUTPAINT_BLEND_PERCENT = 99
        self.assertEqual(image_engine._outpaint_blend_px(200, 400), 50)

    def test_user_mask_is_kept(self):
        user = Image.new("L", (200, 200), 0)
        user.paste(255, (80, 80, 120, 120))
        mask = image_engine._make_Mask_for_outpaint(400, 200, 200, 200, 100, 0, user)
        self.assertGreater(mask.getpixel((200, 100)), 250)
        self.assertGreater(mask.getpixel((50, 100)), 250)


class SoftMaskModelTests(unittest.TestCase):
    def test_wraps_model_in_differential_diffusion(self):
        from core.generators.image_generators import BaseImageGenerator

        wf = {}
        ref = BaseImageGenerator._soft_mask_model(wf, ["1", 0], "900")
        self.assertEqual(ref, ["900", 0])
        self.assertEqual(wf["900"], {"class_type": "DifferentialDiffusion", "inputs": {"model": ["1", 0]}})

    def test_outpaint_default_denoise(self):
        import inspect
        self.assertIn('0.75 if fit_mode == "outpaint"', inspect.getsource(image_engine))


if __name__ == "__main__":
    unittest.main()
