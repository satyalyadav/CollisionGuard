import copy
import math
import socket
import unittest
from unittest import mock

from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: F401
from sklearn.linear_model import LogisticRegression  # noqa: F401

from src.evaltools import four_model_runner as runner
from test_four_model_runner import fixture


def supervised_fixture():
    data = fixture()
    data['repositories'] = [{'repo': row['repo'], 'base_commit': row['base_commit'],
                             'files': ['src/alpha.py', 'src/beta.py', 'tests/check.py']}
                            for row in data['records']]
    data['footprints'] = [{'task_id': row[f'task_{side}_id'],
                           'files': ['src/alpha.py' if side == 'a' else 'src/beta.py']}
                          for row in data['records'] if row['split'] == 'train'
                          for side in ('a', 'b')]
    return data


class TwoStageTests(unittest.TestCase):
    def setUp(self):
        self.data = supervised_fixture()
        self.splits, self.labels = runner.validate_fixture(self.data)
        self.train = self.splits['train']
        self.y = [self.labels[r['pair_id']] for r in self.train]

    def adapter(self):
        adapter = runner.TwoStageFootprintConflictAdapter()
        adapter.prepare(self.splits, self.data)
        return adapter

    def test_genuine_group_held_out_predictions(self):
        adapter = self.adapter()
        original_fit, original_overlap = adapter._fit_footprints, adapter._overlap
        trained, evidence, models, stage2_inputs = {}, [], [], []
        def fit(rows):
            model = original_fit(rows)
            models.append(model)
            trained[id(model)] = runner.DirectGradientBoostingAdapter._groups(rows)
            return model
        def overlap(model, row):
            groups = runner.DirectGradientBoostingAdapter._groups([row])
            self.assertTrue(all(not a & b for a, b in zip(trained[id(model)], groups)))
            result = original_overlap(model, row)
            evidence.append((row['pair_id'], result))
            return result
        original_classifier_fit = HistGradientBoostingClassifier.fit
        def classifier_fit(model, features, labels):
            stage2_inputs.extend(features)
            return original_classifier_fit(model, features, labels)
        with mock.patch.object(adapter, '_fit_footprints', side_effect=fit), \
             mock.patch.object(adapter, '_overlap', side_effect=overlap), \
             mock.patch.object(HistGradientBoostingClassifier, 'fit', new=classifier_fit):
            adapter.fit(self.train, self.y)
        self.assertEqual(sorted(x[0] for x in evidence), sorted(r['pair_id'] for r in self.train))
        self.assertEqual(len(trained), len(self.train) + 1)  # OOF models plus full training model
        by_pair = dict(evidence)
        for row, features in zip(self.train, stage2_inputs):
            self.assertEqual(features[-2:], by_pair[row['pair_id']])

    def test_connected_groups_do_not_split(self):
        rows = copy.deepcopy(self.train)
        rows[1]['family_a'] = rows[0]['family_a']
        components = runner.TwoStageFootprintConflictAdapter._components(rows)
        self.assertEqual(components, [[0, 1]])
        data = copy.deepcopy(self.data)
        train_rows = [row for row in data['records'] if row['split'] == 'train']
        train_rows[1]['family_a'] = train_rows[0]['family_a']
        data['metadata']['split_sha256'] = runner.split_fingerprint(data['records'])
        splits, labels = runner.validate_fixture(data)
        adapter = runner.TwoStageFootprintConflictAdapter()
        adapter.prepare(splits, data)
        with self.assertRaises(runner.UnsupportedAdapterError):
            adapter.fit(splits['train'], [labels[r['pair_id']] for r in splits['train']])

    def test_top_k_ties_and_overlap(self):
        adapter = self.adapter()
        class Extractor:
            def extract(self, text, path):
                return [0.0]
        class Estimator:
            classes_ = [0, 1]
            def predict_proba(self, features):
                return __import__('numpy').array([[0.5, 0.5] for _ in features])
        model = Extractor(), Estimator()
        self.assertEqual(adapter._rank(model, 'a', ['z', 'a', 'b']), ['a', 'b'])
        self.assertEqual(adapter._overlap(model, self.train[0]), [2.0, 1.0])
        with mock.patch.object(adapter, '_rank', side_effect=[['a', 'b'], ['b', 'c']]):
            self.assertEqual(adapter._overlap(model, self.train[0]), [1.0, 1 / 3])

    def test_no_validation_footprint_labels(self):
        self.data['footprints'].append({'task_id': self.splits['validation'][0]['task_a_id'],
                                        'files': ['src/alpha.py']})
        with self.assertRaises(runner.ContractError):
            self.adapter()

    def test_validation_conflict_labels_not_used_during_fit(self):
        first = self.adapter().fit(self.train, self.y)
        altered = copy.deepcopy(self.data)
        for outcome in altered['outcomes']:
            if outcome['pair_id'].startswith('validation'):
                outcome['status'], outcome['label'] = 'TEXT_CONFLICT', 1
        splits, labels = runner.validate_fixture(altered)
        second = runner.TwoStageFootprintConflictAdapter()
        second.prepare(splits, altered)
        second.fit(splits['train'], [labels[r['pair_id']] for r in splits['train']])
        self.assertEqual(first.predict(self.splits['validation'][0]), second.predict(splits['validation'][0]))

    def test_missing_supervision_and_single_class(self):
        with self.assertRaises(runner.UnsupportedAdapterError):
            runner.run_fixture(fixture())
        self.data['footprints'].pop()
        with self.assertRaises(runner.UnsupportedAdapterError):
            self.adapter()
        self.data = supervised_fixture()
        with self.assertRaises(runner.UnsupportedAdapterError):
            self.adapter().fit(self.train, [0, 0])
        for entry in self.data['footprints']:
            entry['files'] = ['src/alpha.py', 'src/beta.py', 'tests/check.py']
        with self.assertRaises(runner.UnsupportedAdapterError):
            self.adapter().fit(self.train, self.y)

    def test_end_to_end_alignment_determinism_and_finite_scores(self):
        first, second = runner.run_fixture(self.data), runner.run_fixture(self.data)
        self.assertEqual(first['validation_pair_ids'], ['validation-1', 'validation-2'])
        self.assertEqual(first['scores'], second['scores'])
        self.assertEqual(first['score_kind'][runner.MODEL_ORDER[3]], 'uncalibrated_score')
        for model in runner.MODEL_ORDER:
            self.assertEqual(list(first['scores'][model]), first['validation_pair_ids'])
            self.assertTrue(all(math.isfinite(s) for s in first['scores'][model].values()))

    def test_rejects_forbidden_inference_and_bad_tree(self):
        adapter = self.adapter().fit(self.train, self.y)
        row = copy.deepcopy(self.splits['validation'][0])
        row['changed_paths'] = ['src/alpha.py']
        with self.assertRaises(runner.ContractError):
            adapter.predict(row)
        self.data['repositories'][0]['files'][0] = '../outside'
        with self.assertRaises(runner.ContractError):
            self.adapter()

    def test_no_file_or_network_access_after_import(self):
        with mock.patch('builtins.open', side_effect=AssertionError('file access')), \
             mock.patch('os.open', side_effect=AssertionError('file access')), \
             mock.patch.object(socket, 'socket', side_effect=AssertionError('network access')):
            output = runner.run_fixture(self.data)
        self.assertEqual(len(output['scores']), 4)


if __name__ == '__main__':
    unittest.main()
