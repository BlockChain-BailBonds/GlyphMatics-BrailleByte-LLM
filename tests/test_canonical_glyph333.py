import unittest
from braillebyte_llm.canonical_glyph333 import glyphs_from_ids, vocabulary


class CanonicalGlyph333Tests(unittest.TestCase):
    def test_inventory_and_ids(self):
        self.assertEqual(len(vocabulary()), 336)
        self.assertEqual(glyphs_from_ids([0, 1, 332]), ["G000", "G001", "G332"])
