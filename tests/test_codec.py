import unittest
from braillebyte import BrailleByteCodec


class BrailleByteCodecTests(unittest.TestCase):
    def setUp(self):
        self.codec = BrailleByteCodec()

    def test_byte_braille_round_trip(self):
        for value in range(256):
            cell = self.codec.byte_to_braille(value)
            self.assertEqual(self.codec.braille_to_byte(cell), value)

    def test_known_sentence(self):
        result = self.codec.encode("The cow goes moo.")
        self.assertEqual(result.bytes_, (1, 32, 41, 65, 128, 33, 38, 146, 35, 192, 2))
        self.assertEqual(len(result.braille), len(result.bytes_))

    def test_unknown_word(self):
        result = self.codec.encode("quasar")
        self.assertEqual(result.bytes_, (1, 4, 2))

    def test_spoken_byte_is_deterministic(self):
        self.assertEqual(self.codec.speak_byte(0), "blank")
        self.assertEqual(self.codec.speak_byte(1), "ka")
        self.assertEqual(self.codec.speak_byte(255), "ka-ta-mi-no-se-lu-ri-va")


if __name__ == "__main__":
    unittest.main()
