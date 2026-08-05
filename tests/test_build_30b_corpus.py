import unittest

from braillebyte_llm.build_30b_corpus import compile_record
from braillebyte_llm.glyph_transport import bytes_to_glyph_ids


class Build30BCorpusTests(unittest.TestCase):
    def test_compiles_multilingual_alias_to_native_glyph_bytes(self):
        record = compile_record(
            {'id': 'G332-test', 'language_alias': 'prueba', 'glyph': 'G332'}
        )
        self.assertEqual(record['input_ids'][-3:], [0xE1, 76, 2])
        self.assertEqual(bytes_to_glyph_ids(record['input_ids'][-3:-1]), (332,))
        self.assertEqual(record['labels'][-3:], [0xE1, 76, 2])

    def test_rejects_noncanonical_target(self):
        with self.assertRaises(ValueError):
            compile_record({'id': 'bad', 'language_alias': 'bad', 'glyph': 'G333'})
