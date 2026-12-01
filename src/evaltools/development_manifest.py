"""Experimental metadata-only validator; it does not authorize or read ledgers.

The caller must authenticate the frozen manifest and the complete held-out group
registry independently. Hashes detect accidental drift, not malicious changes.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from pathlib import PurePosixPath

from .splits import LeakageError, assert_no_leakage

SCHEMA = 'collisionguard-development-manifest-proposal-v1'
HEX256 = re.compile(r'[0-9a-f]{64}\Z')
COMMIT = re.compile(r'(?:[0-9a-f]{40}|[0-9a-f]{64})\Z')


class ManifestError(ValueError):
    pass


def _digest(value):
    try:
        data = json.dumps(value, sort_keys=True, separators=(',', ':'),
                          ensure_ascii=True, allow_nan=False).encode('utf-8')
    except (TypeError, ValueError) as exc:
        raise ManifestError('metadata must be canonicalizable JSON') from exc
    return hashlib.sha256(data).hexdigest()


def _keys(obj, keys, label):
    if type(obj) is not dict or set(obj) != set(keys):
        raise ManifestError(f'{label} has missing or unknown fields')


def _text(value, label):
    if not isinstance(value, str) or not value or value != value.strip() or any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise ManifestError(f'{label} must be a nonempty canonical string')
    return value


def _sha(value, label):
    if not isinstance(value, str) or not HEX256.fullmatch(value):
        raise ManifestError(f'{label} must be a lowercase SHA-256')


def _commit(value):
    if not isinstance(value, str) or not COMMIT.fullmatch(value):
        raise ManifestError('base must be a full lowercase Git object ID')


def _reference(value):
    _text(value, 'evidence reference')
    path = PurePosixPath(value)
    if (value.startswith('/') or '\\' in value or any(x in ('', '.', '..') for x in value.split('/'))
            or str(path) != value):
        raise ManifestError('evidence reference must be a canonical relative path')


def _timestamp(value):
    _text(value, 'frozen_at')
    try:
        parsed = dt.datetime.fromisoformat(value.replace('Z', '+00:00'))
    except ValueError as exc:
        raise ManifestError('frozen_at must be ISO-8601') from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ManifestError('frozen_at must include a timezone')
    if parsed > dt.datetime.now(dt.timezone.utc):
        raise ManifestError('frozen_at cannot be in the future')


def validate_development_manifest(manifest, reserved_groups):
    """Validate proposed dev metadata against a caller-supplied test registry.

    No input files, outcomes, or network are accessed. The caller supplies a
    complete authenticated registry of test-group *metadata* and must establish
    freeze chronology and evidence authenticity separately. This function is not
    a split authority and cannot establish that either input is genuine.
    """
    _keys(manifest, ('schema', 'split_registry_sha256', 'pairs', 'manifest_sha256'), 'manifest')
    if manifest['schema'] != SCHEMA:
        raise ManifestError('unsupported manifest schema')
    _sha(manifest['split_registry_sha256'], 'split registry digest')
    _sha(manifest['manifest_sha256'], 'manifest digest')
    if _digest({k: v for k, v in manifest.items() if k != 'manifest_sha256'}) != manifest['manifest_sha256']:
        raise ManifestError('manifest digest mismatch')
    if type(reserved_groups) is not list or _digest(reserved_groups) != manifest['split_registry_sha256']:
        raise ManifestError('test-group registry digest mismatch')
    if type(manifest['pairs']) is not list or not manifest['pairs']:
        raise ManifestError('manifest requires at least one candidate')

    heldout_repos, heldout_tasks, heldout_families = set(), set(), set()
    for row in reserved_groups:
        _keys(row, ('repo', 'task_ids', 'family_ids'), 'test group')
        heldout_repos.add(_text(row['repo'], 'test repository').casefold())
        for key, dest in (('task_ids', heldout_tasks), ('family_ids', heldout_families)):
            if type(row[key]) is not list:
                raise ManifestError(f'test {key} must be a list')
            for item in row[key]:
                dest.add(_text(item, key))

    seen_pairs, seen_tasks = set(), set()
    dev_records, test_records = [], []
    for pair in manifest['pairs']:
        _keys(pair, ('pair_id', 'repo', 'split', 'base_commit', 'tasks', 'eligibility',
                     'exclusion_reason', 'freeze_sha256', 'frozen_at',
                     'source_evidence_ref', 'source_evidence_sha256'), 'pair')
        pair_id = _text(pair['pair_id'], 'pair ID')
        if pair_id in seen_pairs:
            raise ManifestError('duplicate pair ID')
        seen_pairs.add(pair_id)
        repo = _text(pair['repo'], 'repository').casefold()
        if pair['split'] != 'development':
            raise ManifestError('only development pairs are allowed')
        _commit(pair['base_commit'])
        _sha(pair['freeze_sha256'], 'freeze digest')
        _reference(pair['source_evidence_ref'])
        _sha(pair['source_evidence_sha256'], 'source evidence digest')
        _timestamp(pair['frozen_at'])
        if pair['eligibility'] not in ('eligible', 'excluded'):
            raise ManifestError('eligibility must be eligible or excluded')
        if pair['eligibility'] == 'eligible':
            if pair['exclusion_reason'] is not None:
                raise ManifestError('eligible pair cannot have an exclusion reason')
        else:
            _text(pair['exclusion_reason'], 'exclusion reason')
        if type(pair['tasks']) is not list or len(pair['tasks']) != 2:
            raise ManifestError('each pair needs exactly two tasks')
        task_ids = []
        families = []
        for task in pair['tasks']:
            _keys(task, ('task_id', 'family_id', 'base_commit', 'brief_ref', 'brief_sha256'), 'task')
            task_id = _text(task['task_id'], 'task ID')
            if task_id in seen_tasks:
                raise ManifestError('duplicate task ID')
            seen_tasks.add(task_id)
            task_ids.append(task_id)
            families.append(_text(task['family_id'], 'family ID'))
            _commit(task['base_commit'])
            if task['base_commit'] != pair['base_commit']:
                raise ManifestError('task base differs from pair base')
            _reference(task['brief_ref'])
            _sha(task['brief_sha256'], 'brief digest')
        if repo in heldout_repos or set(task_ids) & heldout_tasks or set(families) & heldout_families:
            raise ManifestError('development metadata overlaps a reserved test group')
        dev_records.append({'instance_id': pair_id, 'repo': repo,
                            'task_a': task_ids[0], 'task_b': task_ids[1], 'family': None})
    # Use the existing split audit as a second check for repo/task/pair collisions.
    for i, group in enumerate(reserved_groups):
        tasks = group['task_ids']
        if len(tasks) >= 2:
            test_records.append({'instance_id': ('reserved', i), 'repo': group['repo'].casefold(),
                                 'task_a': tasks[0], 'task_b': tasks[1], 'family': None})
    try:
        assert_no_leakage(dev_records, test_records)
    except LeakageError as exc:
        raise ManifestError('development and test groups overlap') from exc
