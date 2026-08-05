import tempfile
import unittest
from pathlib import Path

from glyphmatics_capsule.compiler import compile_capsule
from glyphmatics_capsule.reference import (
    REFERENCE_HEADER,
    build_cold_store,
    build_decoder_bundle,
    decode_reference,
    encode_reference,
    verify_cold_store,
)


class GMX1ReferenceTests(unittest.TestCase):
    def test_reference_is_exactly_78_bytes(self):
        encoded = encode_reference('00' * 32, '11' * 32, sequence=9)
        self.assertEqual(len(encoded), 78)
        self.assertEqual(REFERENCE_HEADER.size, 78)
        self.assertEqual(decode_reference(encoded)['sequence'], 9)

    def test_cold_store_is_content_addressed_and_verified(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'source'
            source.mkdir()
            (source / 'one.jsonl').write_text('same', encoding='utf-8')
            (source / 'two.jsonl').write_text('same', encoding='utf-8')
            manifest = build_cold_store(source, root / 'cold')
            self.assertEqual(manifest['file_count'], 2)
            self.assertEqual(len(list((root / 'cold' / 'blobs').iterdir())), 1)
            self.assertEqual(verify_cold_store(root / 'cold')['corpus_root'], manifest['corpus_root'])

    def test_decoder_bundle_binds_state_and_components(self):
        decoder = {
            'codec': 'GM-SEMCODEC-1',
            'ontology': 'TEST-1',
            'glyph_table': 'G005-G332-V1',
            'braillebyte': 'BB-SEMANTIC-V2',
            'grammar': 'GM-GRAPH-1',
        }
        state = compile_capsule([], 'operational', decoder=decoder)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            component = root / 'component.py'
            component.write_text('VALUE = 1\n', encoding='utf-8')
            bundle = root / 'decoder.gmd'
            manifest = build_decoder_bundle(state, bundle, [component], name='TEST')
            self.assertTrue(bundle.is_file())
            self.assertEqual(manifest['name'], 'TEST')
            self.assertEqual(len(manifest['bundle_sha256']), 64)
