import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts.hybrid_file_predictor import MAX_BLOB, MAX_GIT_OUTPUT_BYTES, PinnedIndex, extract_symbols


class HybridTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name)
        self.git('init', '-q')
        (self.repo / 'unrelated.py').write_text('class Engine:\n    async def accelerate(self): pass\n')
        (self.repo / 'broken.py').write_text('def broken(:\n')
        (self.repo / 'README.md').write_text('readme')
        self.git('add', '.')
        self.git('-c', 'user.name=Test', '-c', 'user.email=test@example.invalid', 'commit', '-qm', 'base')
        self.commit = self.git('rev-parse', 'HEAD')

    def git(self, *args):
        return subprocess.run(['git', '-C', str(self.repo), *args], check=True,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout.decode().strip()

    def test_extract_nested_and_async_and_malformed(self):
        self.assertEqual(extract_symbols(b'class A:\n def f(self):\n  async def inner(): pass\n'),
                         ('A', 'A.f', 'A.f.inner'))
        self.assertEqual(extract_symbols(b'def nope(:'), ())
        self.assertEqual(extract_symbols(b'\xff'), ())

    def test_function_to_file_and_deterministic_ties(self):
        index = PinnedIndex(self.repo, self.commit)
        self.assertEqual(index.rank('Fix accelerate')[0]['path'], 'unrelated.py')
        self.assertIn('Engine.accelerate', index.rank('Fix accelerate')[0]['symbols'])
        self.assertEqual(index.rank(''), index.rank(''))
        self.assertEqual([x['path'] for x in index.rank('')], sorted(index.paths))

    def test_pinned_isolation_missing_and_post_execution_data(self):
        (self.repo / 'unrelated.py').unlink()
        (self.repo / 'new.py').write_text('def post_execution(): pass\n')
        self.git('add', '.')
        self.git('-c', 'user.name=Test', '-c', 'user.email=test@example.invalid', 'commit', '-qm', 'later')
        index = PinnedIndex(self.repo, self.commit)
        self.assertEqual(index.rank('accelerate')[0]['path'], 'unrelated.py')
        self.assertNotIn('new.py', index.paths)
        self.assertEqual(index.symbols['broken.py'], ())
        self.assertNotIn('post_execution', str(index.symbols))
        with self.assertRaises(TypeError):
            index.predict_pair('a', 'b', changed_paths=['new.py'])
        with self.assertRaises(Exception):
            PinnedIndex(self.repo, 'missing')

    def test_empty_inputs_runtime_and_schema(self):
        index = PinnedIndex(self.repo, self.commit)
        result = index.predict_pair('', '')
        self.assertEqual(result['risk_score'], 0)
        self.assertEqual(result['score_kind'], 'uncalibrated_jaccard_ranking_score')
        self.assertGreaterEqual(result['prediction_seconds'], 0)
        self.assertGreaterEqual(result['index_seconds'], 0)
        self.assertEqual(index.rank('text', 0), [])
        self.assertEqual(index.commit, self.commit)
        index.paths = []
        self.assertEqual(index.rank('anything'), [])
        self.assertEqual(index.predict_pair('a', 'b')['risk_score'], 0)

    def test_replacement_blob_cannot_change_pinned_symbols(self):
        original = self.git('rev-parse', 'HEAD:unrelated.py')
        (self.repo / 'unrelated.py').write_text('def after_execution(): pass\n')
        self.git('add', 'unrelated.py')
        replacement = self.git('hash-object', 'unrelated.py')
        self.git('replace', original, replacement)
        index = PinnedIndex(self.repo, self.commit)
        self.assertIn('Engine.accelerate', index.symbols['unrelated.py'])
        self.assertNotIn('after_execution', index.symbols['unrelated.py'])

    def test_ambient_git_paths_cannot_redirect_batch_queries(self):
        decoy = Path(self.temp.name) / 'decoy'
        decoy.mkdir()
        subprocess.run(['git', '-C', str(decoy), 'init', '-q'], check=True)
        (decoy / 'decoy.py').write_text('def unrelated_decoy(): pass\n')
        subprocess.run(['git', '-C', str(decoy), 'add', '.'], check=True)
        subprocess.run(['git', '-C', str(decoy), '-c', 'user.name=Test',
                        '-c', 'user.email=test@example.invalid', 'commit', '-qm', 'decoy'],
                       check=True)

        with mock.patch.dict(os.environ, {
                'GIT_DIR': str(decoy / '.git'),
                'GIT_WORK_TREE': str(decoy),
        }):
            index = PinnedIndex(self.repo, self.commit)

        self.assertEqual(index.paths, ['README.md', 'broken.py', 'unrelated.py'])
        self.assertEqual(index.symbols['unrelated.py'], ('Engine', 'Engine.accelerate'))
        self.assertNotIn('decoy.py', index.paths)

    def test_oversized_announced_batch_fails_before_blob_collection(self):
        blob_count = MAX_GIT_OUTPUT_BYTES // MAX_BLOB
        oids = [f'{number:040x}' for number in range(blob_count)]
        entries = {
            f'{number}.py': {'type': 'blob', 'mode': '100644', 'oid': oid}
            for number, oid in enumerate(oids)
        }
        size_output = ''.join(f'{oid} {MAX_BLOB}\n' for oid in oids).encode('ascii')

        with mock.patch('scripts.hybrid_file_predictor._resolve_pin',
                        return_value=(self.repo, 'a' * 40, b'', entries)), \
             mock.patch('scripts.hybrid_file_predictor._git', return_value=size_output) as git:
            with self.assertRaisesRegex(ValueError, 'pinned Git batch output estimate .* exceeds'):
                PinnedIndex(self.repo, 'a' * 40)

        self.assertEqual(git.call_count, 1)
        self.assertEqual(git.call_args.args[1],
                         ['cat-file', '--batch-check=%(objectname) %(objectsize)'])


if __name__ == '__main__':
    unittest.main()
