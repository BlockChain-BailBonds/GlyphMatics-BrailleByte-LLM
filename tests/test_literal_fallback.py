import unittest

from braillebyte.codec import BrailleByteCodec


class LiteralFallbackTests(unittest.TestCase):
    def test_unknown_words_round_trip_as_literals(self):
        codec = BrailleByteCodec(literal_fallback=True)
        result = codec.encode("frevevev heain")
        self.assertEqual(result.bytes_[0], 1)
        self.assertEqual(result.bytes_[-1], 2)
        self.assertEqual(codec.decode_literal_words(result.bytes_), ("frevevev", "heain"))
