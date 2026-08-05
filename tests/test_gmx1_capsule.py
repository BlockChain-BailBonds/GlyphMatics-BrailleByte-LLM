import tempfile
import unittest
from pathlib import Path

from glyphmatics_capsule.benchmark import benchmark_capsule, validate_capsule
from glyphmatics_capsule.chunking import normalize_text
from glyphmatics_capsule.compiler import compile_capsule, reconstruct_verbatim
from glyphmatics_capsule.format import decode_capsule, encode_capsule, read_capsule, write_capsule


DECODER = {
    'codec': 'GM-SEMCODEC-1',
    'ontology': 'N918-ONTOLOGY-1',
    'glyph_table': 'G005-G332-V1',
    'braillebyte': 'BB-SEMANTIC-V2',
    'grammar': 'GM-GRAPH-1',
}


class GMX1CapsuleTests(unittest.TestCase):
    def test_verbatim_round_trip_and_dedup(self):
        repeated = 'Exact Unicode: ⠿\n```python\nprint("same")\n```'
        messages = [
            {'id': 'm1', 'role': 'user', 'timestamp': '2026-08-05', 'content': repeated},
            {'id': 'm2', 'role': 'assistant', 'timestamp': '2026-08-05', 'content': repeated},
        ]
        capsule = compile_capsule(messages, 'verbatim', decoder=DECODER)
        self.assertEqual(len(capsule['chunk_store']), 1)
        self.assertEqual(
            [message['content'] for message in reconstruct_verbatim(capsule)],
            [repeated, repeated],
        )
        self.assertEqual(decode_capsule(encode_capsule(capsule)), capsule)

    def test_semantic_claims_chronology_literals_and_validation(self):
        messages = [
            {
                'id': 'm1',
                'role': 'user',
                'content': 'Build /tmp/model on 2026-08-05.',
                'claims': [
                    {
                        'id': 'c1',
                        'subject': 'N918:GLYPHMATICS',
                        'predicate': 'TARGET_RATIO',
                        'object': '1000000:1',
                        'kind': 'proposal',
                        'confidence': 1.0,
                    }
                ],
                'objectives': ['PAST_CONVERSATION_CORPUS_COMPILATION'],
            },
            {
                'id': 'm2',
                'role': 'user',
                'content': 'The canonical alphabet supersedes the old proposal.',
                'claims': [
                    {
                        'subject': 'N918:GLYPHMATICS',
                        'predicate': 'ALPHABET_SIZE',
                        'object': 333,
                        'kind': 'supersession',
                        'supersedes': 'old-145',
                    }
                ],
            },
        ]
        suite = [
            {
                'id': 'target',
                'type': 'claim_present',
                'subject': 'N918:GLYPHMATICS',
                'predicate': 'TARGET_RATIO',
                'object': '1000000:1',
            },
            {
                'id': 'objective',
                'type': 'objective_present',
                'value': 'PAST_CONVERSATION_CORPUS_COMPILATION',
            },
            {'id': 'supersede', 'type': 'operation_present', 'operation': 'SUPERSEDE'},
            {
                'id': 'path',
                'type': 'literal_present',
                'literal_type': 'LIT_PATH',
                'value': '/tmp/model',
            },
        ]
        capsule = compile_capsule(
            messages,
            'semantic',
            decoder=DECODER,
            validation_suite=suite,
        )
        self.assertEqual(validate_capsule(capsule)['recovery_rate'], 1.0)
        self.assertIn('G009', capsule['glyph_stream']['glyph_ids'])
        self.assertIn('G014', capsule['glyph_stream']['glyph_ids'])
        self.assertEqual(capsule['glyph_stream']['grammar_literals'], [])

    def test_operational_benchmark_never_claims_unearned_million_ratio(self):
        capsule = compile_capsule(
            [{'id': 'm1', 'role': 'user', 'content': 'hello'}],
            'operational',
            decoder=DECODER,
            validation_suite=[],
        )
        report = benchmark_capsule(capsule, decoder_bytes=1_000_000)
        self.assertFalse(report['qualified_effective_million_to_one'])
        self.assertFalse(report['exact_recovery'])
        self.assertEqual(capsule['chunk_store'], {})

    def test_integrity_failure_is_detected(self):
        capsule = compile_capsule([], 'operational', decoder=DECODER)
        encoded = bytearray(encode_capsule(capsule))
        encoded[-1] ^= 1
        with self.assertRaises((ValueError, Exception)):
            decode_capsule(bytes(encoded))

    def test_file_container(self):
        capsule = compile_capsule([], 'operational', decoder=DECODER)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'memory.gmx'
            self.assertGreater(write_capsule(capsule, path), 0)
            self.assertEqual(read_capsule(path), capsule)

    def test_normalization_preserves_fenced_code(self):
        source = '  One   two  \n\n```python\nx  =  1\n```\n'
        normalized = normalize_text(source)
        self.assertIn('One two', normalized)
        self.assertIn('x  =  1', normalized)
