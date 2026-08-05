import tempfile
import unittest
from pathlib import Path

from glyphmatics_capsule.compiler import compile_capsule
from glyphmatics_capsule.finalize_goal import verify_decoder_components
from glyphmatics_capsule.reference import build_decoder_bundle


class FinalDecoderAuditTests(unittest.TestCase):
    def test_every_component_is_rehashed_from_bundle(self):
        decoder = {
            'codec': 'GM-SEMCODEC-1',
            'ontology': 'TEST-1',
            'glyph_table': 'G005-G332-V1',
            'braillebyte': 'BB-SEMANTIC-V2',
            'grammar': 'GM-GRAPH-1',
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            component = root / 'component.txt'
            component.write_text('decoder component', encoding='utf-8')
            bundle = root / 'decoder.gmd'
            build_decoder_bundle(
                compile_capsule([], 'operational', decoder=decoder),
                bundle,
                [component],
            )
            audit = verify_decoder_components(bundle)
            self.assertTrue(audit['all_component_hashes_valid'])
            self.assertEqual(audit['components_verified'], 1)
