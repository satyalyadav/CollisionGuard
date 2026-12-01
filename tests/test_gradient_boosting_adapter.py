import copy
import math
import socket
import unittest
from unittest import mock

# Load dependencies before denying file access; importing Python packages may
# read installed code and is not a dataset access operation.
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: F401

from src.evaltools import four_model_runner as runner
from test_four_model_runner import fixture, record


class GradientBoostingAdapterTests(unittest.TestCase):
    def setUp(self):
        self.data = fixture()
        self.splits, self.labels = runner.validate_fixture(self.data)
        self.train = self.splits['train']
        self.validation = self.splits['validation']
        self.y = [self.labels[row['pair_id']] for row in self.train]

    def fitted(self):
        return runner.DirectGradientBoostingAdapter().fit(self.train, self.y)

    def test_training_prediction_and_determinism(self):
        first, second = self.fitted(), self.fitted()
        for row in self.validation:
            score = first.predict(row)
            self.assertTrue(math.isfinite(score))
            self.assertTrue(0 <= score <= 1)
            self.assertEqual(score, second.predict(row))
        self.assertEqual(first.score_kind, 'uncalibrated_score')

    def test_candidate_can_learn_from_invented_pair_features(self):
        rows = []
        labels = []
        for number in range(12):
            positive = number < 6
            left = f'update shared parser item{number}'
            right = f'update shared parser item{number}' if positive else f'build unrelated widget{number}'
            # Task texts must differ even when they share most tokens.
            right += ' tests'
            rows.append(record(f'p{number}', 'train', 'synthetic/train', left, right,
                               f'family{number}a', f'family{number}b'))
            labels.append(int(positive))
        adapter = runner.DirectGradientBoostingAdapter().fit(rows, labels)
        high = record('high', 'validation', 'synthetic/validation', 'update shared parser',
                      'update shared parser tests', 'newa', 'newb')
        low = record('low', 'validation', 'synthetic/validation', 'update shared parser',
                     'build unrelated widget', 'newa', 'newb')
        self.assertGreater(adapter.predict(high), adapter.predict(low))

    def test_feature_fit_uses_only_training_and_no_validation_labels(self):
        adapter = self.fitted()
        self.assertNotIn('yellow', adapter.extractor.tfidf.idf)
        before = dict(adapter.extractor.tfidf.idf)
        changed = copy.deepcopy(self.data)
        for outcome in changed['outcomes']:
            if outcome['pair_id'].startswith('validation'):
                outcome['status'], outcome['label'] = 'TEXT_CONFLICT', 1
        other_splits, other_labels = runner.validate_fixture(changed)
        other = runner.DirectGradientBoostingAdapter().fit(other_splits['train'],
                    [other_labels[row['pair_id']] for row in other_splits['train']])
        self.assertEqual(adapter.predict(self.validation[0]), other.predict(self.validation[0]))
        self.assertEqual(before, adapter.extractor.tfidf.idf)
        with self.assertRaises(runner.ContractError):
            runner.DirectGradientBoostingAdapter().fit(self.train + self.validation, self.y + [0, 1])

    def test_single_class_and_bad_labels_fail_closed(self):
        adapter = self.fitted()
        for labels in ([0, 0], [1, 1], [0], [False, True], [0, 2]):
            with self.subTest(labels=labels), self.assertRaises(runner.ContractError):
                adapter.fit(self.train, labels)
        with self.assertRaises(runner.ContractError):
            adapter.predict(self.validation[0])

    def test_invalid_and_nonfinite_features(self):
        adapter = self.fitted()
        for value in ('', None, 17):
            row = copy.deepcopy(self.validation[0])
            row['task_a'] = value
            with self.subTest(value=value), self.assertRaises(runner.ContractError):
                adapter.predict(row)
        with mock.patch.object(adapter.extractor, 'extract', return_value=[float('nan')]):
            with self.assertRaises(runner.ContractError):
                adapter.predict(self.validation[0])
        with mock.patch.object(runner.FeatureExtractor, 'extract', return_value=[float('inf')]):
            with self.assertRaises(runner.ContractError):
                self.fitted()

    def test_rejects_postexecution_features_and_bad_provenance(self):
        adapter = self.fitted()
        for field in ('changed_files', 'patch', 'merge_outcome', 'label'):
            row = copy.deepcopy(self.validation[0])
            row[field] = 'invented'
            with self.subTest(field=field), self.assertRaises(runner.ContractError):
                adapter.predict(row)
        row = copy.deepcopy(self.validation[0])
        row['provenance']['pre_execution'] = False
        with self.assertRaises(runner.ContractError):
            adapter.predict(row)

    def test_cross_split_groups_rejected(self):
        adapter = self.fitted()
        for key in ('pair_id', 'repo', 'task_a_id', 'family_a'):
            row = copy.deepcopy(self.validation[0])
            row[key] = self.train[0][key]
            with self.subTest(key=key), self.assertRaises(runner.ContractError):
                adapter.predict(row)
        row = copy.deepcopy(self.validation[0])
        row['task_a'] = self.train[0]['task_a']
        row['provenance']['task_a_sha256'] = runner.text_sha256(row['task_a'])
        with self.assertRaises(runner.ContractError):
            adapter.predict(row)

    def test_score_alignment(self):
        adapter = self.fitted()
        pairs = [(row['pair_id'], adapter.predict(row)) for row in reversed(self.validation)]
        all_scores = {name: list(pairs) for name in runner.MODEL_ORDER}
        result = runner.align_four_scores([r['pair_id'] for r in self.validation], all_scores)
        self.assertEqual(list(result[adapter.model_id]), sorted(r['pair_id'] for r in self.validation))
        all_scores[adapter.model_id].pop()
        with self.assertRaises(runner.ContractError):
            runner.align_four_scores([r['pair_id'] for r in self.validation], all_scores)

    def test_runner_wires_candidate_with_explicit_two_stage_test_double(self):
        class FakeTwoStage:
            model_id = runner.MODEL_ORDER[3]
            supported = True
            score_kind = 'ranking_score'

            def index(self, rows):
                pass

            def fit(self, rows, labels):
                self.labels = labels

            def predict(self, row):
                return 0.5

        adapters = (runner.TextSimilarityAdapter, runner.LogisticAdapter,
                    runner.DirectGradientBoostingAdapter, FakeTwoStage)
        with mock.patch.object(runner, '_ADAPTERS', adapters):
            output = runner.run_fixture(self.data)
        self.assertEqual(output['score_kind'][runner.MODEL_ORDER[2]], 'uncalibrated_score')
        for model in runner.MODEL_ORDER:
            self.assertEqual(list(output['scores'][model]), output['validation_pair_ids'])
        self.assertGreaterEqual(output['timings'][runner.MODEL_ORDER[2]]['fit_seconds'], 0)

    def test_no_file_or_network_operations_after_dependency_import(self):
        with mock.patch('builtins.open', side_effect=AssertionError('file access')), \
             mock.patch('os.open', side_effect=AssertionError('file access')), \
             mock.patch.object(socket, 'socket', side_effect=AssertionError('network access')):
            adapter = self.fitted()
            adapter.predict(self.validation[0])


if __name__ == '__main__':
    unittest.main()
