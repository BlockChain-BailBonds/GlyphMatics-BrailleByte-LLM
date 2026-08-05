import unittest

from braillebyte_llm.glyph_transport import (
    braille_to_glyph_ids,
    bytes_to_glyph_ids,
    glyph_ids_to_braille,
    glyph_ids_to_bytes,
)


class GlyphTransportTests(unittest.TestCase):
    def test_boundary_round_trip(self):
        glyph_ids = (0, 1, 255, 256, 332)
        encoded = glyph_ids_to_bytes(glyph_ids)
        self.assertEqual(
            encoded,
            (0xE0, 0, 0xE0, 1, 0xE0, 255, 0xE1, 0, 0xE1, 76),
        )
        self.assertEqual(bytes_to_glyph_ids(encoded), glyph_ids)
        self.assertEqual(
            braille_to_glyph_ids(glyph_ids_to_braille(glyph_ids)), glyph_ids
        )

    def test_rejects_invalid_streams(self):
        with self.assertRaises(ValueError):
            bytes_to_glyph_ids((0xE0,))
        with self.assertRaises(ValueError):
            bytes_to_glyph_ids((0xDF, 0))
        with self.assertRaises(ValueError):
            bytes_to_glyph_ids((0xE1, 77))
