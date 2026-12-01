import copy
import unittest
from unittest import mock

from src.evaltools import development_manifest as manifest


class DevelopmentManifestTest(unittest.TestCase):
    def setUp(self):
        self.reserved = [{'repo': 'heldout/project', 'task_ids': ['test-a', 'test-b'],
                          'family_ids': ['test-family']}]
        self.pair = {
            'pair_id': 'pair-1', 'repo': 'example/repo', 'split': 'development',
            'base_commit': 'a' * 40, 'eligibility': 'eligible', 'exclusion_reason': None,
            'freeze_sha256': '1' * 64, 'frozen_at': '2026-01-01T00:00:00Z',
            'source_evidence_ref': 'evidence/source.json', 'source_evidence_sha256': '2' * 64,
            'tasks': [
                {'task_id': 'task-a', 'family_id': 'family-a', 'base_commit': 'a' * 40,
                 'brief_ref': 'briefs/a.txt', 'brief_sha256': '3' * 64},
                {'task_id': 'task-b', 'family_id': 'family-b', 'base_commit': 'a' * 40,
                 'brief_ref': 'briefs/b.txt', 'brief_sha256': '4' * 64},
            ],
        }
        self.value = {'schema': manifest.SCHEMA,
                      'split_registry_sha256': manifest._digest(self.reserved),
                      'pairs': [self.pair]}
        self.seal()

    def seal(self):
        self.value['manifest_sha256'] = manifest._digest(
            {k: v for k, v in self.value.items() if k != 'manifest_sha256'})

    def invalid(self):
        self.seal()
        with self.assertRaises(manifest.ManifestError):
            manifest.validate_development_manifest(self.value, self.reserved)

    def test_valid_metadata_and_no_file_access(self):
        with mock.patch('builtins.open', side_effect=AssertionError('unexpected file read')):
            self.assertIsNone(manifest.validate_development_manifest(self.value, self.reserved))

    def test_duplicate_pair_and_task_ids(self):
        pair2 = copy.deepcopy(self.pair)
        pair2['tasks'][0]['task_id'] = 'new-a'
        pair2['tasks'][1]['task_id'] = 'new-b'
        self.value['pairs'].append(pair2)
        self.invalid()
        pair2['pair_id'] = 'pair-2'
        pair2['tasks'][0]['task_id'] = 'task-b'
        self.invalid()

    def test_reserved_group_overlaps_rejected(self):
        for field, value in [('repo', 'HELDOUT/PROJECT'), ('task_id', 'test-a'),
                             ('family_id', 'test-family')]:
            with self.subTest(field=field):
                backup = copy.deepcopy(self.pair)
                target = self.pair if field == 'repo' else self.pair['tasks'][0]
                target[field] = value
                self.invalid()
                self.pair.clear()
                self.pair.update(backup)

    def test_split_base_and_provenance_validation(self):
        for field, value in [('split', 'test'), ('base_commit', 'HEAD'),
                             ('frozen_at', '2026-01-01T00:00:00'),
                             ('frozen_at', '9999-01-01T00:00:00Z'),
                             ('freeze_sha256', ''), ('source_evidence_sha256', 'z' * 64),
                             ('eligibility', 'unknown')]:
            with self.subTest(field=field):
                old = self.pair[field]
                self.pair[field] = value
                self.invalid()
                self.pair[field] = old
        self.pair['tasks'][0]['base_commit'] = 'b' * 40
        self.invalid()
        self.pair['tasks'][0]['base_commit'] = 'a' * 40
        self.pair['tasks'][0]['brief_ref'] = '../sealed.txt'
        self.invalid()
        self.pair['tasks'][0]['brief_ref'] = 'briefs/a.txt'
        del self.pair['tasks'][0]['brief_sha256']
        self.invalid()

    def test_exclusion_requires_reason_and_no_unknown_fields(self):
        self.pair['eligibility'] = 'excluded'
        self.invalid()
        self.pair['exclusion_reason'] = 'not ready'
        self.seal()
        manifest.validate_development_manifest(self.value, self.reserved)
        self.pair['label'] = 'CLEAN'
        self.invalid()

    def test_digests_detect_drift(self):
        self.pair['repo'] = 'different/repo'
        with self.assertRaises(manifest.ManifestError):
            manifest.validate_development_manifest(self.value, self.reserved)
        self.seal()
        self.reserved[0]['repo'] = 'different/heldout'
        with self.assertRaises(manifest.ManifestError):
            manifest.validate_development_manifest(self.value, self.reserved)


if __name__ == '__main__':
    unittest.main()
