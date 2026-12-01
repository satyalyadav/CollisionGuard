import copy
import socket
import unittest
from unittest import mock

from src.evaltools import four_model_runner as runner


def record(pair_id, split, repo, task_a, task_b, family_a, family_b):
    row = {'pair_id': pair_id, 'split': split, 'repo': repo,
           'family_a': family_a, 'family_b': family_b,
           'task_a_id': pair_id + '-a', 'task_b_id': pair_id + '-b',
           'task_a': task_a, 'task_b': task_b, 'base_commit': 'a' * 40}
    row['provenance'] = {'source': 'invented-fixture', 'base_commit': row['base_commit'],
                         'task_a_sha256': runner.text_sha256(task_a),
                         'task_b_sha256': runner.text_sha256(task_b), 'pre_execution': True}
    return row


def fixture():
    rows = [record('train-2', 'train', 'example/train-2', 'red alpha', 'blue beta', 'fa', 'fb'),
            record('validation-2', 'validation', 'example/val-2', 'yellow gamma', 'green delta', 'fc', 'fd'),
            record('train-1', 'train', 'example/train-1', 'fast engine', 'slow machine', 'fe', 'ff'),
            record('validation-1', 'validation', 'example/val-1', 'parse config', 'validate options', 'fg', 'fh')]
    return {'schema': runner.SCHEMA, 'authorization': 'invented-fixtures-only',
            'metadata': {'code_revision': 'b' * 40, 'seed': 7,
                         'python_version': 'fixture-python',
                         'dependency_lock_sha256': 'c' * 64, 'model_config_sha256': 'd' * 64,
                         'split_sha256': runner.split_fingerprint(rows)},
            'records': rows,
            'outcomes': [{'pair_id': row['pair_id'],
                          'status': 'TEXT_CONFLICT' if row['pair_id'] == 'train-1' else 'CLEAN',
                          'label': 1 if row['pair_id'] == 'train-1' else 0} for row in rows]}


class ContractTest(unittest.TestCase):
    def setUp(self):
        self.data = fixture()

    def refresh(self):
        self.data['metadata']['split_sha256'] = runner.split_fingerprint(self.data['records'])

    def test_unsupported_models_refuse_before_fitting(self):
        with mock.patch.object(runner.TextSimilarityAdapter, 'fit', side_effect=AssertionError('fit was called')):
            with self.assertRaises(runner.UnsupportedAdapterError) as ctx:
                runner.run_fixture(self.data)
        self.assertNotIn('direct_gradient_boosting', str(ctx.exception))
        self.assertIn('two_stage_footprint_conflict', str(ctx.exception))

    def test_fixture_attestation_and_split_rejection(self):
        self.data['authorization'] = 'development'
        with self.assertRaises(runner.ContractError):
            runner.run_fixture(self.data)
        self.data['authorization'] = 'invented-fixtures-only'
        for split in ('test', 'unknown'):
            self.data['records'][0]['split'] = split
            self.refresh()
            with self.subTest(split=split), self.assertRaises(runner.ContractError):
                runner.run_fixture(self.data)

    def test_duplicate_and_inconsistent_outcomes(self):
        self.data['outcomes'].append(copy.deepcopy(self.data['outcomes'][0]))
        with self.assertRaises(runner.ContractError):
            runner.validate_fixture(self.data)
        self.data['outcomes'].pop()
        self.data['outcomes'][0]['label'] = 1
        with self.assertRaises(runner.ContractError):
            runner.validate_fixture(self.data)
        self.data['outcomes'][0] = {'pair_id': 'train-2', 'status': 'UNQUALIFIED', 'label': None}
        with self.assertRaises(runner.ContractError):
            runner.validate_fixture(self.data)
        self.data['outcomes'].pop()
        with self.assertRaises(runner.ContractError):
            runner.validate_fixture(self.data)

    def test_missing_extra_duplicate_pair_and_split_digest(self):
        self.data['records'].append(copy.deepcopy(self.data['records'][0]))
        with self.assertRaises(runner.ContractError):
            runner.validate_fixture(self.data)
        self.data['records'].pop()
        self.data['outcomes'].append({'pair_id': 'extra', 'status': 'CLEAN', 'label': 0})
        with self.assertRaises(runner.ContractError):
            runner.validate_fixture(self.data)
        self.data['outcomes'].pop()
        self.data['metadata']['split_sha256'] = '0' * 64
        with self.assertRaises(runner.ContractError):
            runner.validate_fixture(self.data)

    def test_provenance_and_forbidden_features(self):
        for field, value in [('changed_paths', ['x']), ('patch', 'diff'), ('label', 1), ('outcome', 'CLEAN')]:
            with self.subTest(field=field):
                self.data['records'][0][field] = value
                with self.assertRaises(runner.ContractError):
                    runner.validate_fixture(self.data)
                del self.data['records'][0][field]
        self.data['records'][0]['provenance']['base_commit'] = 'c' * 40
        with self.assertRaises(runner.ContractError):
            runner.validate_fixture(self.data)
        del self.data['records'][0]['provenance']['task_a_sha256']
        with self.assertRaises(runner.ContractError):
            runner.validate_fixture(self.data)

    def test_split_leakage_rejected(self):
        for field in ('repo', 'family_a', 'task_a_id'):
            with self.subTest(field=field):
                data = fixture()
                data['records'][1][field] = data['records'][0][field]
                data['metadata']['split_sha256'] = runner.split_fingerprint(data['records'])
                with self.assertRaises(runner.ContractError):
                    runner.validate_fixture(data)
        data = fixture()
        data['records'][1]['task_a'] = data['records'][0]['task_a']
        data['records'][1]['provenance']['task_a_sha256'] = runner.text_sha256(data['records'][1]['task_a'])
        with self.assertRaises(runner.ContractError):
            runner.validate_fixture(data)

    def test_four_model_score_alignment_and_order(self):
        scores = {name: [('v2', 0.3), ('v1', 0.2)] for name in runner.MODEL_ORDER}
        result = runner.align_four_scores(['v2', 'v1'], scores)
        self.assertEqual(list(result), list(runner.MODEL_ORDER))
        self.assertEqual(list(result[runner.MODEL_ORDER[0]]), ['v1', 'v2'])
        for bad in ([('v1', 0.1), ('v1', 0.2)], [('v1', 0.1)],
                    [('v1', 0.1), ('v2', 0.2), ('extra', 0.3)]):
            broken = dict(scores, **{runner.MODEL_ORDER[0]: bad})
            with self.subTest(bad=bad), self.assertRaises(runner.ContractError):
                runner.align_four_scores(['v1', 'v2'], broken)
        with self.assertRaises(runner.ContractError):
            runner.align_four_scores(['v1', 'v2'], {runner.MODEL_ORDER[0]: [('v1', 0.1), ('v2', 0.2)]})

    def test_invalid_and_nonfinite_scores_rejected(self):
        for value in (float('nan'), float('inf'), float('-inf'), None, True, '0.1', 10 ** 1000):
            scores = {name: [('v1', value)] for name in runner.MODEL_ORDER}
            with self.subTest(value=str(value)[:20]), self.assertRaises(runner.ContractError):
                runner.align_four_scores(['v1'], scores)

    def test_no_filesystem_or_network_for_failure_path(self):
        with mock.patch('builtins.open', side_effect=AssertionError('file access')), \
             mock.patch('os.open', side_effect=AssertionError('file access')), \
             mock.patch.object(socket, 'socket', side_effect=AssertionError('network access')):
            with self.assertRaises(runner.UnsupportedAdapterError):
                runner.run_fixture(self.data)

    def test_real_baseline_adapters_fit_only_invented_training_rows(self):
        splits, labels = runner.validate_fixture(self.data)
        for cls in (runner.TextSimilarityAdapter, runner.LogisticAdapter):
            adapter = cls()
            adapter.fit(splits['train'], [labels[r['pair_id']] for r in splits['train']])
            result = adapter.predict(splits['validation'][0])
            self.assertIsInstance(result, float)
            self.assertTrue(0 <= result <= 1)

    def test_fake_adapters_exercise_runner_without_validation_labels(self):
        seen = []
        def adapter_type(model_id):
            class Fake:
                supported = True
                score_kind = 'ranking_score'
                def index(self, rows):
                    seen.append(('index', model_id, len(rows)))
                def fit(self, rows, labels):
                    self.assert_training(rows, labels)
                def assert_training(self, rows, labels):
                    if [r['pair_id'] for r in rows] != ['train-1', 'train-2'] or labels != [1, 0]:
                        raise AssertionError('wrong training inputs')
                    seen.append(('fit', model_id, tuple(labels)))
                def predict(self, row):
                    if row['split'] != 'validation' or 'label' in row:
                        raise AssertionError('invalid inference features')
                    return 0.5
            Fake.model_id = model_id
            return Fake
        # Explicit test doubles are only substituted in this test, not shipped as models.
        with mock.patch.object(runner, '_ADAPTERS', tuple(adapter_type(x) for x in runner.MODEL_ORDER)), \
             mock.patch('builtins.open', side_effect=AssertionError('file access')), \
             mock.patch('os.open', side_effect=AssertionError('file access')), \
             mock.patch.object(socket, 'socket', side_effect=AssertionError('network access')):
            output = runner.run_fixture(self.data)
        self.assertEqual(output['validation_pair_ids'], ['validation-1', 'validation-2'])
        self.assertEqual(list(output['scores']), list(runner.MODEL_ORDER))
        self.assertEqual(len([x for x in seen if x[0] == 'fit']), 4)
        for model in runner.MODEL_ORDER:
            self.assertEqual(list(output['scores'][model]), output['validation_pair_ids'])
            self.assertGreaterEqual(output['timings'][model]['index_seconds'], 0)
            self.assertGreaterEqual(output['timings'][model]['fit_seconds'], 0)
            self.assertEqual(sorted(output['timings'][model]['prediction_seconds']), output['validation_pair_ids'])


if __name__ == '__main__':
    unittest.main()
