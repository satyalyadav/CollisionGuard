import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts.hybrid_predictor_adapter import HybridPairAdapter
from scripts.hybrid_file_predictor import PinnedIndex


class HybridPairAdapterTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo = Path(self.tmp.name)
        self.git('init', '-q')
        (self.repo / 'module.py').write_text('def accelerate(): pass\n')
        (self.repo / 'other.py').write_text('def reconnect(): pass\n')
        self.git('add', '.')
        self.git('-c', 'user.name=Test', '-c', 'user.email=test@example.invalid', 'commit', '-qm', 'base')
        self.commit = self.git('rev-parse', 'HEAD')

    def git(self, *args):
        return subprocess.run(['git', '-C', str(self.repo), *args], check=True,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout.decode().strip()

    def test_output_schema_repeatability_and_single_index(self):
        with mock.patch('scripts.hybrid_predictor_adapter.PinnedIndex', wraps=PinnedIndex) as index_class:
            adapter = HybridPairAdapter(self.repo, self.commit, top_k=2)
            first = adapter.predict(task_a='Fix accelerate', task_b='Improve accelerate')
            second = adapter.predict(task_a='Fix accelerate', task_b='Improve accelerate')
            self.assertEqual(index_class.call_count, 1)
        self.assertEqual(set(first), {'risk_score', 'score_kind', 'prediction_seconds',
                                     'index_seconds', 'base_commit', 'base_tree', 'top_k',
                                     'task_a_files', 'task_b_files'})
        self.assertEqual(first['score_kind'], 'uncalibrated_jaccard_ranking_score')
        self.assertEqual(first['base_commit'], self.commit)
        self.assertEqual(first['top_k'], 2)
        self.assertGreaterEqual(first['prediction_seconds'], 0)
        self.assertGreaterEqual(first['index_seconds'], 0)
        self.assertEqual(first['index_seconds'], adapter.index_seconds)
        self.assertEqual(first['index_seconds'], second['index_seconds'])
        self.assertEqual({k: v for k, v in first.items() if k != 'prediction_seconds'},
                         {k: v for k, v in second.items() if k != 'prediction_seconds'})
        self.assertEqual(first['risk_score'], 1.0)
        self.assertEqual(first['task_a_files'][0]['path'], 'module.py')

    def test_only_pinned_objects_are_read_and_no_outcomes_accepted(self):
        (self.repo / 'module.py').write_text('def post_execution(): pass\n')
        (self.repo / 'new.py').write_text('def accelerate(): pass\n')
        self.git('add', '.')
        self.git('-c', 'user.name=Test', '-c', 'user.email=test@example.invalid', 'commit', '-qm', 'later')
        adapter = HybridPairAdapter(self.repo, self.commit)
        result = adapter.predict(task_a='accelerate', task_b='accelerate')
        self.assertEqual(result['task_a_files'][0]['path'], 'module.py')
        self.assertNotIn('new.py', [row['path'] for row in result['task_a_files']])
        with self.assertRaises(TypeError):
            adapter.predict(task_a='accelerate', task_b='accelerate', label='conflict')
        with self.assertRaises(TypeError):
            adapter.predict(task_a={'task': 'accelerate', 'changed_paths': ['module.py']}, task_b='a')

    def test_invalid_configuration_and_empty_tasks(self):
        for value in (0, -1, True, 1.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                HybridPairAdapter(self.repo, self.commit, top_k=value)
        with self.assertRaises(Exception):
            HybridPairAdapter(self.repo, 'HEAD')
        result = HybridPairAdapter(self.repo, self.commit).predict(task_a='', task_b='')
        self.assertEqual(result['risk_score'], 0.0)

    def test_evaluation_score_alignment(self):
        from src.evaltools.schema import align_scores
        adapter = HybridPairAdapter(self.repo, self.commit)
        result = adapter.predict(task_a='accelerate', task_b='reconnect')
        records = [{'instance_id': 'fixture'}]
        self.assertEqual(align_scores(records, {'fixture': result['risk_score']}), [result['risk_score']])


if __name__ == '__main__':
    unittest.main()
