import tempfile
import unittest
from pathlib import Path

from glyphmatics_capsule.immutable_store import build_immutable_cold_store
from glyphmatics_capsule.reference import verify_cold_store


class ImmutableColdStoreTests(unittest.TestCase):
    def test_live_source_changes_do_not_mutate_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'source'
            source.mkdir()
            live = source / 'session.jsonl'
            live.write_text('first\n', encoding='utf-8')
            manifest = build_immutable_cold_store(source, root / 'cold')
            blob = root / 'cold' / manifest['entries'][0]['blob']
            live.write_text('first\nsecond\n', encoding='utf-8')
            self.assertEqual(blob.read_text(encoding='utf-8'), 'first\n')
            self.assertFalse(blob.samefile(live))
            self.assertEqual(verify_cold_store(root / 'cold')['corpus_root'], manifest['corpus_root'])
