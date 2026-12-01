"""CLI workflow verification on invented data only; no real ledgers are read."""
import copy
import datetime as dt
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src.evaltools import development_manifest as manifest

ROOT = Path(__file__).resolve().parents[1]
RECORDER = ROOT / 'scripts' / 'harvest_prospective_pairs.py'


def patch(path, replacement):
    return (f'diff --git a/{path} b/{path}\n'
            f'--- a/{path}\n+++ b/{path}\n'
            f'@@ -1 +1 @@\n-base\n+{replacement}\n').encode()


class ProspectiveWorkflowIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='cg-cli-fixture-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.repo = self.root / 'repo'
        self.repo.mkdir()
        self.private = self.root / 'private'
        self.private.mkdir(mode=0o700)
        self.ledger = self.private / 'events.jsonl'
        self.git('init', '-q')
        for name in ('a.txt', 'b.txt'):
            (self.repo / name).write_text('base\n', encoding='utf-8')
        self.git('add', '.')
        self.git('-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid', 'commit', '-qm', 'base')
        self.base = self.git('rev-parse', 'HEAD')
        self.tree = self.git('rev-parse', 'HEAD^{tree}')
        self.briefs = [b'First invented task.\n', b'Second invented task.\n']
        for i, brief in enumerate(self.briefs):
            (self.private / f'brief-{i}.txt').write_bytes(brief)
        self.choices = self.private / 'choices.json'
        self.choices.write_text(json.dumps({'repository': 'fixture/project', 'agents': ['A', 'B']}), encoding='utf-8')
        self.evidence = []
        for i in range(2):
            path = self.private / f'completion-{i}.json'
            path.write_text(json.dumps({'fixture_completion': i}), encoding='utf-8')
            path.chmod(0o600)
            self.evidence.append(path)

    def git(self, *args):
        return subprocess.run(['git', '-C', str(self.repo), *args], check=True,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True).stdout.strip()

    def cli(self, *args, expected=0):
        result = subprocess.run([sys.executable, str(RECORDER), *map(str, args)],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.assertEqual(result.returncode, expected, result.stderr + result.stdout)
        return json.loads(result.stdout)

    def rows(self):
        # This is exclusively the temporary synthetic ledger created by this test.
        return [json.loads(line) for line in self.ledger.read_text(encoding='utf-8').splitlines()]

    def run_fixture(self, patch_a, patch_b, expected_status):
        now = dt.datetime.now(dt.timezone.utc)
        freeze = self.cli('freeze', '--ledger', self.ledger, '--repo', self.repo,
                          '--pair-id', 'fixture-pair', '--base-commit', self.base,
                          '--planning-cutoff', (now - dt.timedelta(seconds=1)).isoformat(),
                          '--task-a-id', 'fixture-a', '--brief-a-file', self.private / 'brief-0.txt',
                          '--task-b-id', 'fixture-b', '--brief-b-file', self.private / 'brief-1.txt',
                          '--choices-file', self.choices, '--confirm-neither-started')
        event = self.rows()[0]
        self.assertEqual(event['event'], 'freeze')
        self.assertEqual(event['repository']['base_commit'], self.base)
        self.assertEqual(event['repository']['base_tree'], self.tree)
        self.assertEqual(Path(event['repository']['path']), self.repo)
        self.assertEqual(event['choices']['repository'], 'fixture/project')
        self.assertEqual(event['choices_sha256'], manifest._digest(event['choices']))
        self.assertEqual(freeze['freeze_sha256'], event['freeze_sha256'])
        self.assertEqual(event['freeze_sha256'], manifest._digest({
            k: v for k, v in event.items()
            if k not in ('event', 'recorded_at_utc', 'freeze_sha256', 'row_sha256')
        }))

        # Construct and check candidate metadata before creating either output.
        reserved = []  # invented fixture registry, not an authoritative project split
        pair = {'pair_id': 'fixture-pair', 'repo': 'fixture/project', 'split': 'development',
                'base_commit': self.base, 'eligibility': 'eligible', 'exclusion_reason': None,
                'freeze_sha256': event['freeze_sha256'], 'frozen_at': event['recorded_at_utc'],
                'source_evidence_ref': 'choices.json',
                'source_evidence_sha256': hashlib.sha256(self.choices.read_bytes()).hexdigest(),
                'tasks': [{'task_id': f'fixture-{side}', 'family_id': f'family-{side}',
                           'base_commit': self.base, 'brief_ref': f'brief-{i}.txt',
                           'brief_sha256': hashlib.sha256(self.briefs[i]).hexdigest()}
                          for i, side in enumerate(('a', 'b'))]}
        candidate = {'schema': manifest.SCHEMA, 'split_registry_sha256': manifest._digest(reserved),
                     'pairs': [pair]}
        candidate['manifest_sha256'] = manifest._digest(candidate)
        manifest.validate_development_manifest(candidate, reserved)
        self.assertEqual(pair['pair_id'], event['pair_id'])
        self.assertEqual(pair['repo'], event['choices']['repository'])
        self.assertEqual(pair['base_commit'], event['repository']['base_commit'])
        self.assertEqual([(t['task_id'], t['brief_sha256']) for t in pair['tasks']],
                         [(t['task_id'], t['brief_sha256']) for t in event['tasks']])
        # The schema validator alone does not bind a manifest to recorder evidence.
        changed = copy.deepcopy(candidate)
        changed['pairs'][0]['repo'] = 'other/project'
        changed['manifest_sha256'] = manifest._digest({k: v for k, v in changed.items()
                                                       if k != 'manifest_sha256'})
        manifest.validate_development_manifest(changed, reserved)
        self.assertNotEqual(changed['pairs'][0]['repo'], event['choices']['repository'])

        outputs = [self.private / 'a.patch', self.private / 'b.patch']
        self.cli('prepare-patch-slots', '--ledger', self.ledger, '--pair-id', 'fixture-pair',
                 '--patch-a-file', outputs[0], '--patch-b-file', outputs[1], '--confirm-neither-started')
        for output, data in zip(outputs, (patch_a, patch_b)):
            output.write_bytes(data)
            output.chmod(0o600)
        for i, task in enumerate(('fixture-a', 'fixture-b')):
            self.cli('capture-patch', '--ledger', self.ledger, '--pair-id', 'fixture-pair',
                     '--task-id', task, '--completed-at', dt.datetime.now(dt.timezone.utc).isoformat(),
                     '--completion-evidence', self.evidence[i], '--confirm-first-output')
        result = self.cli('replay-patches', '--ledger', self.ledger, '--pair-id', 'fixture-pair',
                          '--timeout-seconds', '30', expected=0 if expected_status != 'PATCH_INVALID' else 1)
        self.assertEqual(result['status'], expected_status)
        self.assertEqual(result['label'], None if expected_status == 'PATCH_INVALID' else expected_status)
        rows = self.rows()
        self.assertEqual([row['event'] for row in rows],
                         ['freeze', 'patch_slots', 'patch', 'patch', 'patch_replay'])
        for row in rows:
            recorded = row['row_sha256']
            self.assertEqual(recorded, manifest._digest({k: v for k, v in row.items() if k != 'row_sha256'}))
        captures = [row for row in rows if row['event'] == 'patch']
        for i, capture in enumerate(captures):
            self.assertEqual(capture['task_id'], pair['tasks'][i]['task_id'])
            self.assertEqual(capture['brief_sha256'], pair['tasks'][i]['brief_sha256'])
            self.assertEqual(capture['patch']['sha256'], hashlib.sha256((patch_a, patch_b)[i]).hexdigest())
            self.assertEqual(capture['completion_evidence']['sha256'],
                             hashlib.sha256(self.evidence[i].read_bytes()).hexdigest())
        outcome = rows[-1]
        self.assertEqual(outcome['pair_id'], pair['pair_id'])
        self.assertEqual(outcome['status'], expected_status)
        if expected_status == 'PATCH_INVALID':
            self.assertFalse(outcome['qualifies'])
            self.assertIsNone(outcome['label'])
        else:
            self.assertTrue(outcome['provenance_ok'])
            self.assertTrue(outcome['repeat_identical'])
            self.assertTrue(outcome['qualifies'])
            self.assertEqual(len(outcome['merge_runs']), 2)
            self.assertEqual(outcome['merge_runs'][0], outcome['merge_runs'][1])
            self.assertTrue(outcome['merge_base_evidence']['verified'])
        self.assertEqual(self.git('rev-parse', 'HEAD'), self.base)
        self.assertEqual(self.git('status', '--porcelain'), '')

    def test_clean_merge(self):
        self.run_fixture(patch('a.txt', 'left'), patch('b.txt', 'right'), 'CLEAN')

    def test_text_conflict(self):
        self.run_fixture(patch('a.txt', 'left'), patch('a.txt', 'right'), 'TEXT_CONFLICT')

    def test_invalid_patch_is_unlabelled(self):
        self.run_fixture(patch('a.txt', 'left'), b'this is not a patch\n', 'PATCH_INVALID')


if __name__ == '__main__':
    unittest.main()
