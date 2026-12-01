"""Experimental, in-memory, invented-fixture-only four-model contract.

The fixture declaration is an operator attestation, not an access-control or
provenance mechanism. Do not use with real datasets, ledgers, or held-out data.
No metrics or production dataset loaders are provided.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from pathlib import PurePosixPath

try:
    from ..baselines import FeatureExtractor, LogisticRegressionBaseline, TfidfBaseline
except ImportError:  # support the existing `src`-on-sys.path import convention
    from baselines import FeatureExtractor, LogisticRegressionBaseline, TfidfBaseline

MODEL_ORDER = ('text_similarity', 'logistic_regression', 'direct_gradient_boosting',
               'two_stage_footprint_conflict')
SCHEMA = 'collisionguard-synthetic-four-model-v1'
_HEX = re.compile(r'[0-9a-f]{64}\Z')
_COMMIT = re.compile(r'(?:[0-9a-f]{40}|[0-9a-f]{64})\Z')
_RECORD_KEYS = {'pair_id', 'split', 'repo', 'family_a', 'family_b', 'task_a_id',
                'task_b_id', 'task_a', 'task_b', 'base_commit', 'provenance'}
_PROVENANCE_KEYS = {'source', 'base_commit', 'task_a_sha256', 'task_b_sha256', 'pre_execution'}


class ContractError(ValueError):
    pass


class UnsupportedAdapterError(RuntimeError):
    pass


def _keys(value, keys, name):
    if type(value) is not dict or set(value) != keys:
        raise ContractError(f'{name} has missing or forbidden fields')


def _text(value, name):
    if type(value) is not str or not value or value != value.strip():
        raise ContractError(f'{name} must be a nonempty trimmed string')
    if any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise ContractError(f'{name} contains control characters')
    return value


def text_sha256(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def split_fingerprint(records):
    """Digest pair/split/group identities, independent of input order."""
    fields = ('pair_id', 'split', 'repo', 'family_a', 'family_b', 'task_a_id',
              'task_b_id', 'base_commit')
    try:
        identity = [{key: row[key] for key in fields} for row in records]
        identity.sort(key=lambda row: row['pair_id'])
        raw = json.dumps(identity, sort_keys=True, separators=(',', ':'),
                         ensure_ascii=True, allow_nan=False).encode('ascii')
    except (KeyError, TypeError, ValueError) as exc:
        raise ContractError('invalid split metadata') from exc
    return hashlib.sha256(raw).hexdigest()


def validate_fixture(fixture):
    """Validate frozen synthetic feature rows and separate qualified outcomes.

    A self-declared fixture/digest does not authenticate real data or establish
    split authority. Outcomes include labels for validation rows, and this
    function reads them to check coverage and status consistency. This
    invented-fixture contract must not be reused for real data or real
    validation labels. Unknown fields, including post-execution features, fail.
    """
    required = {'schema', 'authorization', 'metadata', 'records', 'outcomes'}
    if type(fixture) is not dict or set(fixture) not in (required, required | {'repositories', 'footprints'}):
        raise ContractError('fixture has missing or forbidden fields')
    if fixture['schema'] != SCHEMA or fixture['authorization'] != 'invented-fixtures-only':
        raise ContractError('explicit invented-fixture authorization required')
    metadata = fixture['metadata']
    _keys(metadata, {'split_sha256', 'code_revision', 'seed', 'python_version',
                     'dependency_lock_sha256', 'model_config_sha256'}, 'metadata')
    for key in ('split_sha256', 'dependency_lock_sha256', 'model_config_sha256'):
        if type(metadata[key]) is not str or not _HEX.fullmatch(metadata[key]):
            raise ContractError(f'invalid {key}')
    if type(metadata['code_revision']) is not str or not _COMMIT.fullmatch(metadata['code_revision']):
        raise ContractError('code revision must be a full Git object ID')
    if type(metadata['seed']) is not int or metadata['seed'] < 0:
        raise ContractError('seed must be a nonnegative integer')
    _text(metadata['python_version'], 'python version')
    records = fixture['records']
    if type(records) is not list or not records:
        raise ContractError('records must be a nonempty list')
    ids, task_identity, split_groups = set(), {}, {'train': [], 'validation': []}
    for row in records:
        _keys(row, _RECORD_KEYS, 'record')
        for name in ('pair_id', 'repo', 'family_a', 'family_b', 'task_a_id', 'task_b_id'):
            _text(row[name], name)
        for name in ('task_a', 'task_b'):
            if type(row[name]) is not str or not row[name].strip():
                raise ContractError(f'{name} must be a nonempty string')
        if row['pair_id'] in ids:
            raise ContractError('duplicate pair ID')
        ids.add(row['pair_id'])
        if row['task_a_id'] == row['task_b_id'] or row['task_a'] == row['task_b']:
            raise ContractError('tasks within a pair must differ')
        if type(row['split']) is not str or row['split'] not in split_groups:
            raise ContractError('only train and validation fixture splits are allowed')
        if type(row['base_commit']) is not str or not _COMMIT.fullmatch(row['base_commit']):
            raise ContractError('invalid pinned base commit')
        provenance = row['provenance']
        _keys(provenance, _PROVENANCE_KEYS, 'provenance')
        if (provenance['source'] != 'invented-fixture' or provenance['pre_execution'] is not True
                or provenance['base_commit'] != row['base_commit']
                or provenance['task_a_sha256'] != text_sha256(row['task_a'])
                or provenance['task_b_sha256'] != text_sha256(row['task_b'])):
            raise ContractError('missing or inconsistent fixture provenance')
        for side in ('a', 'b'):
            identity = (row['repo'].casefold(), row['base_commit'], row[f'family_{side}'],
                        text_sha256(row[f'task_{side}']))
            task_id = row[f'task_{side}_id']
            if task_id in task_identity and task_identity[task_id] != identity:
                raise ContractError('task ID has inconsistent fixture provenance')
            task_identity[task_id] = identity
        split_groups[row['split']].append(row)
    if any(not rows for rows in split_groups.values()):
        raise ContractError('both training and validation must be nonempty')
    if split_fingerprint(records) != metadata['split_sha256']:
        raise ContractError('frozen split fingerprint mismatch')
    def groups(rows):
        return ({row['repo'].casefold() for row in rows},
                {row[key] for row in rows for key in ('task_a_id', 'task_b_id')},
                {row[key] for row in rows for key in ('family_a', 'family_b')},
                {text_sha256(row[key]) for row in rows for key in ('task_a', 'task_b')})
    if any(left & right for left, right in zip(groups(split_groups['train']), groups(split_groups['validation']))):
        raise ContractError('split leakage across repository, task, family or exact text')
    outcomes = fixture['outcomes']
    if type(outcomes) is not list:
        raise ContractError('outcomes must be a list')
    labels = {}
    for outcome in outcomes:
        _keys(outcome, {'pair_id', 'status', 'label'}, 'outcome')
        pair_id = _text(outcome['pair_id'], 'outcome pair ID')
        if pair_id in labels:
            raise ContractError('duplicate outcome pair ID')
        label = outcome['label']
        if type(label) is not int or label not in (0, 1):
            raise ContractError('qualified outcome requires a binary integer label')
        if (outcome['status'], label) not in (('CLEAN', 0), ('TEXT_CONFLICT', 1)):
            raise ContractError('unqualified or inconsistent outcome')
        labels[pair_id] = label
    if set(labels) != ids:
        raise ContractError('outcome IDs must match fixture pair IDs exactly')
    return ({key: sorted(rows, key=lambda row: row['pair_id']) for key, rows in split_groups.items()}, labels)


def align_four_scores(pair_ids, score_sets):
    """Reject unsupported/missing/extra/nonfinite values; return stable ID order.

    Values are sequences of (pair_id, score), not dicts, so duplicates remain
    detectable. This function only checks fixture score coverage, not model origin.
    """
    if type(pair_ids) not in (tuple, list) or not pair_ids:
        raise ContractError('pair IDs must be a nonempty sequence')
    for pair_id in pair_ids:
        _text(pair_id, 'pair ID')
    if len(set(pair_ids)) != len(pair_ids):
        raise ContractError('duplicate expected pair ID')
    _keys(score_sets, set(MODEL_ORDER), 'model score sets')
    result = {}
    for model in MODEL_ORDER:
        rows = score_sets[model]
        if type(rows) not in (tuple, list):
            raise ContractError('model scores must be a sequence')
        values = {}
        for row in rows:
            if type(row) not in (tuple, list) or len(row) != 2:
                raise ContractError('each score needs a pair ID and scalar')
            pair_id, score = row
            _text(pair_id, 'score pair ID')
            if pair_id in values:
                raise ContractError('duplicate score pair ID')
            try:
                valid = type(score) in (int, float) and math.isfinite(score)
            except OverflowError:
                valid = False
            if not valid:
                raise ContractError('score must be finite')
            values[pair_id] = float(score)
        if set(values) != set(pair_ids):
            raise ContractError('each model must score exactly the frozen pair IDs')
        result[model] = {pair_id: values[pair_id] for pair_id in sorted(pair_ids)}
    return result


class TextSimilarityAdapter:
    model_id = MODEL_ORDER[0]
    supported = True
    score_kind = 'ranking_score'

    def index(self, rows):
        pass  # This text-only baseline has no repository index.

    def fit(self, rows, labels):
        self.model = TfidfBaseline().fit([row[key] for row in rows for key in ('task_a', 'task_b')])

    def predict(self, row):
        return self.model.predict_score(row['task_a'], row['task_b'])


class LogisticAdapter:
    model_id = MODEL_ORDER[1]
    supported = True
    # Class-weighted output is not automatically calibrated.
    score_kind = 'uncalibrated_score'

    def index(self, rows):
        pass  # This text-only baseline has no repository index.

    def fit(self, rows, labels):
        pairs = [(row['task_a'], row['task_b']) for row in rows]
        repos = [(row['repo'], row['repo']) for row in rows]
        self.model = LogisticRegressionBaseline().fit(pairs, labels, repos)

    def predict(self, row):
        return self.model.predict_proba(row['task_a'], row['task_b'], row['repo'], row['repo'])


class DirectGradientBoostingAdapter:
    """Synthetic candidate, not the proposal's approved embedding-based model.

    Call through run_fixture for the full fixture authorization and split audit.
    Direct calls also enforce row shape, provenance and cross-split grouping.
    """
    model_id = MODEL_ORDER[2]
    supported = True
    score_kind = 'uncalibrated_score'

    def __init__(self):
        self.model = None
        self.extractor = None
        self.training_groups = None

    @staticmethod
    def _row(row, split):
        _keys(row, _RECORD_KEYS, 'record')
        for key in ('pair_id', 'repo', 'family_a', 'family_b', 'task_a_id', 'task_b_id'):
            _text(row[key], key)
        for key in ('task_a', 'task_b'):
            if type(row[key]) is not str or not row[key].strip():
                raise ContractError(f'{key} must be a nonempty string')
        if row['split'] != split or row['task_a_id'] == row['task_b_id'] or row['task_a'] == row['task_b']:
            raise ContractError('invalid adapter split or task pair')
        if type(row['base_commit']) is not str or not _COMMIT.fullmatch(row['base_commit']):
            raise ContractError('invalid pinned base commit')
        provenance = row['provenance']
        _keys(provenance, _PROVENANCE_KEYS, 'provenance')
        if (provenance['source'] != 'invented-fixture' or provenance['pre_execution'] is not True
                or provenance['base_commit'] != row['base_commit']
                or provenance['task_a_sha256'] != text_sha256(row['task_a'])
                or provenance['task_b_sha256'] != text_sha256(row['task_b'])):
            raise ContractError('missing or inconsistent fixture provenance')

    @staticmethod
    def _groups(rows):
        return ({row['pair_id'] for row in rows}, {row['repo'].casefold() for row in rows},
                {row[key] for row in rows for key in ('task_a_id', 'task_b_id')},
                {row[key] for row in rows for key in ('family_a', 'family_b')},
                {text_sha256(row[key]) for row in rows for key in ('task_a', 'task_b')})

    def index(self, rows):
        pass  # No repository index or feature fitting is performed here.

    def fit(self, rows, labels):
        # Clear any old fit even when a replacement fit fails validation.
        self.model = self.extractor = self.training_groups = None
        if type(rows) is not list or not rows:
            raise ContractError('training rows must be a nonempty list')
        for row in rows:
            self._row(row, 'train')
        if len({row['pair_id'] for row in rows}) != len(rows):
            raise ContractError('duplicate training pair ID')
        if (type(labels) not in (list, tuple) or len(labels) != len(rows)
                or any(type(label) is not int or label not in (0, 1) for label in labels)):
            raise ContractError('training labels must be binary integers aligned with rows')
        if set(labels) != {0, 1}:
            raise ContractError('gradient boosting requires both training classes')
        from sklearn.ensemble import HistGradientBoostingClassifier

        extractor = FeatureExtractor().fit([row[key] for row in rows for key in ('task_a', 'task_b')])
        matrix = [extractor.extract(row['task_a'], row['task_b']) for row in rows]
        if any(not math.isfinite(value) for features in matrix for value in features):
            raise ContractError('non-finite training features')
        model = HistGradientBoostingClassifier(max_iter=30, learning_rate=0.06,
                                               max_leaf_nodes=15, min_samples_leaf=2,
                                               l2_regularization=1.0, early_stopping=False,
                                               random_state=0)
        model.fit(matrix, labels)
        self.model, self.extractor, self.training_groups = model, extractor, self._groups(rows)
        return self

    def predict(self, row):
        if self.model is None:
            raise ContractError('gradient boosting adapter is not fitted')
        self._row(row, 'validation')
        if any(left & right for left, right in zip(self.training_groups, self._groups([row]))):
            raise ContractError('validation row overlaps training groups')
        features = self.extractor.extract(row['task_a'], row['task_b'])
        if any(not math.isfinite(value) for value in features):
            raise ContractError('non-finite pair features')
        score = float(self.model.predict_proba([features])[0][list(self.model.classes_).index(1)])
        if not math.isfinite(score):
            raise ContractError('non-finite pair score')
        return score


class TwoStageFootprintConflictAdapter:
    model_id = MODEL_ORDER[3]
    supported = True
    score_kind = 'uncalibrated_score'
    top_k = 2

    def __init__(self):
        self.prepared = False
        self.model = None

    @staticmethod
    def _paths(value):
        if type(value) is not list or not value:
            raise ContractError('nonempty file list required')
        result = []
        for path in value:
            _text(path, 'file path')
            p = PurePosixPath(path)
            if p.is_absolute() or str(p) != path or any(part in ('.', '..') for part in p.parts) or '\\' in path:
                raise ContractError('invalid repository-relative path')
            result.append(path)
        if len(set(result)) != len(result):
            raise ContractError('duplicate file path')
        return sorted(result)

    def prepare(self, splits, fixture):
        """Accept invented trees and *training-only* task footprint labels."""
        self.prepared = False
        self.model = None
        if 'footprints' not in fixture or 'repositories' not in fixture:
            raise UnsupportedAdapterError('two_stage_footprint_conflict requires synthetic footprint supervision and pinned trees')
        trees, labels = {}, {}
        if type(fixture['repositories']) is not list or type(fixture['footprints']) is not list:
            raise ContractError('synthetic trees and footprints must be lists')
        for entry in fixture['repositories']:
            _keys(entry, {'repo', 'base_commit', 'files'}, 'repository tree')
            _text(entry['repo'], 'repository')
            if type(entry['base_commit']) is not str or not _COMMIT.fullmatch(entry['base_commit']):
                raise ContractError('invalid tree commit')
            key = (entry['repo'].casefold(), entry['base_commit'])
            if key in trees:
                raise ContractError('duplicate tree')
            trees[key] = self._paths(entry['files'])
        all_rows = splits['train'] + splits['validation']
        if set(trees) != {(r['repo'].casefold(), r['base_commit']) for r in all_rows}:
            raise ContractError('pinned trees must match fixture repositories and commits')
        train_tasks = {}
        for row in splits['train']:
            for side in ('a', 'b'):
                train_tasks[row[f'task_{side}_id']] = (row, side)
        for entry in fixture['footprints']:
            _keys(entry, {'task_id', 'files'}, 'training footprint')
            task_id = _text(entry['task_id'], 'footprint task ID')
            if task_id not in train_tasks or task_id in labels:
                raise ContractError('footprints must cover only distinct training task IDs')
            row, _ = train_tasks[task_id]
            files = self._paths(entry['files'])
            if not set(files) <= set(trees[(row['repo'].casefold(), row['base_commit'])]):
                raise ContractError('training footprint must exist in pinned tree')
            labels[task_id] = files
        if set(labels) != set(train_tasks):
            raise UnsupportedAdapterError('two_stage_footprint_conflict needs all training footprints')
        self.trees, self.footprints = trees, labels
        self.frozen_rows = {row['pair_id']: json.dumps(row, sort_keys=True, separators=(',', ':'))
                            for row in all_rows}
        self.frozen_train_ids = {row['pair_id'] for row in splits['train']}
        self.prepared = True

    def index(self, rows):
        pass  # Tree listings are already provided in memory; no I/O or fitting.

    @staticmethod
    def _components(rows):
        # Connected components prevent indirect repository/task/family/text leakage.
        groups = [DirectGradientBoostingAdapter._groups([row]) for row in rows]
        remaining = set(range(len(rows)))
        components = []
        while remaining:
            component = {min(remaining)}
            remaining -= component
            changed = True
            while changed:
                connected = {i for i in remaining if any(
                    any(a & b for a, b in zip(groups[i], groups[j])) for j in component)}
                changed = bool(connected)
                component |= connected
                remaining -= connected
            components.append(sorted(component))
        return components

    def _fit_footprints(self, rows):
        from sklearn.linear_model import LogisticRegression
        tasks = {}
        for row in rows:
            for side in ('a', 'b'):
                tasks[row[f'task_{side}_id']] = (row, side)
        examples, targets = [], []
        for task_id in sorted(tasks):
            row, side = tasks[task_id]
            for path in self.trees[(row['repo'].casefold(), row['base_commit'])]:
                examples.append((row[f'task_{side}'], path))
                targets.append(int(path in self.footprints[task_id]))
        if set(targets) != {0, 1}:
            raise UnsupportedAdapterError('each footprint fold requires positive and negative path examples')
        extractor = FeatureExtractor().fit([text for pair in examples for text in pair])
        x = [extractor.extract(text, path) for text, path in examples]
        model = LogisticRegression(max_iter=1000, random_state=0).fit(x, targets)
        return extractor, model

    def _rank(self, model, text, paths):
        extractor, estimator = model
        features = [extractor.extract(text, path) for path in paths]
        scores = estimator.predict_proba(features)[:, list(estimator.classes_).index(1)]
        ranked = sorted(((path, float(score)) for path, score in zip(paths, scores)),
                        key=lambda item: (-item[1], item[0]))
        if any(not math.isfinite(score) for _, score in ranked):
            raise ContractError('non-finite footprint score')
        return [path for path, _ in ranked[:self.top_k]]

    def _overlap(self, model, row):
        paths = self.trees[(row['repo'].casefold(), row['base_commit'])]
        a = set(self._rank(model, row['task_a'], paths))
        b = set(self._rank(model, row['task_b'], paths))
        return [float(len(a & b)), len(a & b) / len(a | b) if a | b else 0.0]

    def fit(self, rows, labels):
        self.model = None
        if not self.prepared:
            raise UnsupportedAdapterError('two-stage supervision is not prepared')
        if type(rows) is not list or not rows:
            raise ContractError('nonempty training rows required')
        for row in rows:
            DirectGradientBoostingAdapter._row(row, 'train')
        if len({r['pair_id'] for r in rows}) != len(rows):
            raise ContractError('duplicate training pair')
        if ({r['pair_id'] for r in rows} != self.frozen_train_ids or any(
                json.dumps(r, sort_keys=True, separators=(',', ':')) != self.frozen_rows.get(r['pair_id'])
                for r in rows)):
            raise ContractError('training rows differ from prepared fixture')
        if (type(labels) not in (list, tuple) or len(labels) != len(rows)
                or any(type(label) is not int or label not in (0, 1) for label in labels)):
            raise ContractError('invalid training conflict labels')
        if set(labels) != {0, 1}:
            raise UnsupportedAdapterError('two-stage classifier requires both conflict classes')
        components = self._components(rows)
        if len(components) < 2:
            raise UnsupportedAdapterError('two-stage training requires at least two disjoint groups')
        oof = {}
        for held in components:
            held_ids = set(held)
            fitted = self._fit_footprints([row for i, row in enumerate(rows) if i not in held_ids])
            for i in held:
                oof[rows[i]['pair_id']] = self._overlap(fitted, rows[i])
        extractor = FeatureExtractor().fit([r[key] for r in rows for key in ('task_a', 'task_b')])
        features = [extractor.extract(r['task_a'], r['task_b']) + oof[r['pair_id']] for r in rows]
        if any(not math.isfinite(x) for values in features for x in values):
            raise ContractError('non-finite two-stage features')
        from sklearn.ensemble import HistGradientBoostingClassifier
        classifier = HistGradientBoostingClassifier(max_iter=30, learning_rate=0.06,
                    max_leaf_nodes=15, min_samples_leaf=2, l2_regularization=1.0,
                    early_stopping=False, random_state=0).fit(features, labels)
        footprint_model = self._fit_footprints(rows)
        self.extractor, self.model, self.footprint_model = extractor, classifier, footprint_model
        self.training_groups = DirectGradientBoostingAdapter._groups(rows)
        return self

    def predict(self, row):
        if self.model is None:
            raise ContractError('two-stage adapter is not fitted')
        DirectGradientBoostingAdapter._row(row, 'validation')
        if json.dumps(row, sort_keys=True, separators=(',', ':')) != self.frozen_rows.get(row['pair_id']):
            raise ContractError('validation row differs from prepared fixture')
        if any(a & b for a, b in zip(self.training_groups, DirectGradientBoostingAdapter._groups([row]))):
            raise ContractError('validation row overlaps training groups')
        if (row['repo'].casefold(), row['base_commit']) not in self.trees:
            raise ContractError('missing pinned tree')
        features = self.extractor.extract(row['task_a'], row['task_b']) + self._overlap(self.footprint_model, row)
        if any(not math.isfinite(x) for x in features):
            raise ContractError('non-finite two-stage features')
        score = float(self.model.predict_proba([features])[0][list(self.model.classes_).index(1)])
        if not math.isfinite(score):
            raise ContractError('non-finite two-stage score')
        return score


_ADAPTERS = (TextSimilarityAdapter, LogisticAdapter, DirectGradientBoostingAdapter,
             TwoStageFootprintConflictAdapter)


def run_fixture(fixture):
    """Validate an explicitly attested invented fixture; refuse missing models.

    Uses only in-memory arguments and fixed adapters. Does not load real data or
    compute metrics. Once supported, fit sees train labels only; inference sees
    feature-only validation records. No I/O is implemented by this runner.
    """
    splits, labels = validate_fixture(fixture)
    adapters = [cls() for cls in _ADAPTERS]
    if tuple(adapter.model_id for adapter in adapters) != MODEL_ORDER:
        raise UnsupportedAdapterError('four proposal model adapters are required')
    unsupported = [adapter.model_id for adapter in adapters if adapter.supported is not True]
    if unsupported:
        raise UnsupportedAdapterError('unsupported adapters: ' + ', '.join(unsupported))
    preparation_seconds = {}
    for adapter in adapters:
        if isinstance(adapter, TwoStageFootprintConflictAdapter):
            started = time.perf_counter()
            adapter.prepare(splits, fixture)
            preparation_seconds[adapter.model_id] = time.perf_counter() - started
    train, validation = splits['train'], splits['validation']
    score_sets, timings, kinds = {}, {}, {}
    for adapter in adapters:
        if adapter.score_kind not in ('ranking_score', 'uncalibrated_score', 'calibrated_probability'):
            raise ContractError('unknown score kind')
        started = time.perf_counter()
        adapter.index(train + validation)
        index_seconds = time.perf_counter() - started + preparation_seconds.get(adapter.model_id, 0.0)
        started = time.perf_counter()
        adapter.fit(train, [labels[row['pair_id']] for row in train])
        fit_seconds = time.perf_counter() - started
        values, per_pair = [], {}
        for row in validation:
            started = time.perf_counter()
            value = adapter.predict(row)
            per_pair[row['pair_id']] = time.perf_counter() - started
            if adapter.score_kind == 'calibrated_probability' and (type(value) not in (int, float) or not 0 <= value <= 1):
                raise ContractError('calibrated probability must be between zero and one')
            values.append((row['pair_id'], value))
        score_sets[adapter.model_id] = values
        timings[adapter.model_id] = {'fit_seconds': fit_seconds, 'index_seconds': index_seconds,
                                     'prediction_seconds': per_pair}
        kinds[adapter.model_id] = adapter.score_kind
    ids = [row['pair_id'] for row in validation]
    return {'schema': SCHEMA, 'metadata': dict(fixture['metadata']),
            'validation_pair_ids': ids, 'scores': align_four_scores(ids, score_sets),
            'score_kind': kinds, 'timings': timings}
