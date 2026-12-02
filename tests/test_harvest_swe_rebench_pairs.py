import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import harvest_swe_rebench_pairs as h  # noqa: E402


def task(instance, repo, base, paths=(), license_name='MIT',
         created='2026-01-01T00:00:00Z'):
    patch = ''.join(f'diff --git a/{path} b/{path}\n' for path in paths)
    return {
        'instance_id': instance,
        'repo': repo,
        'base_commit': base,
        'created_at': created,
        'license_name': license_name,
        'patch_sha256': h.sha256_bytes(patch.encode()),
        'patch_bytes': len(patch.encode()),
        'test_patch_sha256': h.sha256_bytes(f'test-{instance}'.encode()),
        'test_patch_bytes': len(f'test-{instance}'.encode()),
        'problem_statement_sha256': h.sha256_bytes(f'issue-{instance}'.encode()),
        'changed_paths': list(paths),
    }


def pair(repo, base, left, right, stratum, shared=0):
    return {
        'pair_id': h.pair_id_for(repo, base, [left, right]),
        'pair_sha256': h.pair_sha256(repo, base, [left, right]),
        'repo': repo,
        'base_commit': base,
        'instances': [left, right],
        'stratum': stratum,
        'shared_path_count': shared,
        'shared_paths_sha256': h.sha256_bytes(b''),
        'created_gap_days': 0.5,
        'license_complete': True,
        'excluded_natural_cohort': False,
        'tasks': [],
    }


def synthetic_pool(count_per_stratum=12, singleton=True, excluded=False):
    pairs = []
    for stratum in ('overlap', 'disjoint'):
        for index in range(count_per_stratum):
            repo = f'Org/{stratum}-{index}'
            left = f'{stratum}-{index}-a'
            right = f'{stratum}-{index}-b'
            item = pair(repo, f'base-{stratum}-{index}', left, right, stratum,
                        shared=1 if stratum == 'overlap' else 0)
            item['excluded_natural_cohort'] = excluded and index == 0
            pairs.append(item)
    if not singleton:
        for index in range(2):
            repo = 'Org/multi'
            left = f'multi-{index}-a'
            right = f'multi-{index}-b'
            pairs.append(pair(repo, 'base-multi', left, right, 'disjoint'))
    return {'schema': 'test', 'pairs': pairs, 'pool_sha256': h.sha256_bytes(h.canonical_json(pairs)),
            'counts': {}, 'source': {'dataset': 'fixture'}, 'seed': h.SEED}


class BasicTests(unittest.TestCase):
    def test_extract_changed_paths_unique_and_sorted(self):
        patch = ('diff --git a/z.py b/z.py\n'
                 'diff --git a/a.py b/a.py\n'
                 'diff --git a/z.py b/z.py\n'
                 'not a diff line\n')
        self.assertEqual(h.extract_changed_paths(patch), ['a.py', 'z.py'])

    def test_pair_hash_is_order_independent_and_seeded(self):
        first = h.pair_sha256('Org/Repo', 'abc', ['b', 'a'])
        second = h.pair_sha256('org/repo', 'abc', ['a', 'b'])
        self.assertEqual(first, second)
        self.assertNotEqual(first, h.pair_sha256('Org/Repo', 'different', ['a', 'b']))
        self.assertTrue(h.pair_id_for('Org/Repo', 'abc', ['a', 'b']).startswith('srb-'))

    def test_task_evidence_has_no_raw_paths(self):
        evidence = h.task_evidence(task('a', 'Org/A', 'base', ['src/private.py']))
        self.assertEqual(evidence['changed_paths_count'], 1)
        self.assertNotIn('changed_paths', evidence)
        self.assertNotIn('src/private.py', json.dumps(evidence))

    def test_verify_pin_checks_revision_and_digest(self):
        with tempfile.TemporaryDirectory(prefix='cg-pin-') as directory:
            root = Path(directory)
            data = root / 'data'
            data.mkdir()
            meta = root / '.cache/huggingface/download/data'
            meta.mkdir(parents=True)
            for name in h.PARQUET_FILES:
                payload = ('payload-' + name).encode()
                (data / name).write_bytes(payload)
                (meta / (name + '.metadata')).write_text(
                    h.REVISION + '\n' + h.sha256_bytes(payload) + '\n123\n')
            result = h.verify_pin(data)
            self.assertTrue(all(item['pin_metadata_sha256_verified'] for item in result['files']))
            (data / h.PARQUET_FILES[0]).write_bytes(b'changed')
            with self.assertRaises(h.IntegrityError):
                h.verify_pin(data)


class PoolTests(unittest.TestCase):
    def build(self):
        tasks = {
            'a1': task('a1', 'Org/A', 'b1', ['f.py']),
            'a2': task('a2', 'Org/A', 'b1', ['f.py', 'g.py'], created='2026-01-02T00:00:00Z'),
            'a3': task('a3', 'Org/A', 'b1', ['h.py']),
            'b1': task('b1', 'Org/B', 'c1', ['x.py']),
            'b2': task('b2', 'Org/B', 'c1', ['y.py']),
            'n1': task('n1', 'Org/N', 'd1', ['z.py']),
            'n2': task('n2', 'Org/N', 'd1', ['z.py']),
            'l1': task('l1', 'Org/L', 'e1', ['q.py']),
            'l2': task('l2', 'Org/L', 'e1', ['r.py'], license_name=None),
        }
        catalog = {name: (item['repo'], item['base_commit']) for name, item in tasks.items()}
        return tasks, catalog

    def test_build_pool_counts_exclusion_and_license(self):
        tasks, catalog = self.build()
        with mock.patch.multiple(h, EXPECTED_GROUPS=4, EXPECTED_PAIRS=6, EXPECTED_REPOS=4,
                                 EXPECTED_OVERLAP=2, EXPECTED_DISJOINT=4,
                                 EXPECTED_ONE_SHARED=2, EXPECTED_TWO_PLUS=0,
                                 EXPECTED_PAIR_TASKS=9):
            pool = h.build_pool(tasks, catalog, {'org/n'}, {'dataset': 'fixture'})
        self.assertEqual(pool['counts']['pairs'], 6)
        self.assertEqual(pool['counts']['excluded_pairs'], 1)
        self.assertEqual(pool['counts']['pairs_after_exclusion'], 5)
        self.assertEqual(pool['counts']['repositories_after_exclusion'], 3)
        self.assertEqual(pool['counts']['license_incomplete_pairs'], 1)
        self.assertEqual(len({item['pair_id'] for item in pool['pairs']}), 6)
        self.assertEqual(pool['pool_sha256'], h.sha256_bytes(h.canonical_json(pool['pairs'])))

    def test_build_pool_rejects_catalog_drift(self):
        tasks, catalog = self.build()
        catalog['a1'] = ('Org/Other', 'b1')
        with mock.patch.multiple(h, EXPECTED_GROUPS=4, EXPECTED_PAIRS=6, EXPECTED_REPOS=4,
                                 EXPECTED_OVERLAP=2, EXPECTED_DISJOINT=4,
                                 EXPECTED_ONE_SHARED=2, EXPECTED_TWO_PLUS=0,
                                 EXPECTED_PAIR_TASKS=9):
            with self.assertRaises(h.IntegrityError):
                h.build_pool(tasks, catalog, set(), {})


class SelectionTests(unittest.TestCase):
    def test_select_mixed_singleton_repos_deterministically(self):
        pool = synthetic_pool()
        first = h.select_pilot(pool, per_stratum=6)
        second = h.select_pilot({'pairs': list(reversed(pool['pairs'])), 'source': pool['source'],
                                 'counts': pool['counts'], 'pool_sha256': pool['pool_sha256']},
                                per_stratum=6)
        self.assertEqual(first['pilot_selected_count'], 12)
        self.assertEqual(first['pilot_strata'], {'overlap': 6, 'disjoint': 6})
        self.assertEqual([item['pair_id'] for item in first['pilot_selected']],
                         [item['pair_id'] for item in second['pilot_selected']])
        repos = [item['repo'] for item in first['pilot_selected']]
        self.assertEqual(len(repos), len(set(repos)))
        self.assertFalse(any(item['excluded_natural_cohort'] for item in first['pilot_selected']))
        self.assertEqual(first['pilot_repo_holdout_pairs'], [])
        self.assertEqual(first['validation_pairs_count'], 24 - 12)

    def test_select_records_preflight_skip_without_using_labels(self):
        pool = synthetic_pool()
        calls = []

        def preflight(item):
            calls.append(item['pair_id'])
            if len(calls) == 1:
                return {'status': 'excluded', 'reason': 'repository_too_large',
                        'repo_size_kb': h.MAX_REPO_KB + 1}
            return {'status': 'ok', 'repo_size_kb': 10, 'base_tree': 'a' * 40,
                    'commit_api_sha256': 'b' * 64}

        selection = h.select_pilot(pool, per_stratum=6, preflight=preflight)
        self.assertEqual(selection['pilot_selected_count'], 12)
        self.assertEqual(len(selection['preflight']['skipped']), 1)
        self.assertEqual(selection['preflight']['skipped'][0]['reason'], 'repository_too_large')
        self.assertFalse(selection['labels_consulted'])

    def test_select_rejects_short_stratum(self):
        pool = synthetic_pool(count_per_stratum=3)
        with self.assertRaises(h.HarvestError):
            h.select_pilot(pool, per_stratum=6)

    def test_freeze_selection_is_immutable(self):
        with tempfile.TemporaryDirectory(prefix='cg-select-') as directory:
            path = Path(directory) / 'private' / 'selection.json'
            selection = {'schema': 'test', 'value': 1}
            h.freeze_selection(selection, path)
            self.assertEqual(h.freeze_selection(selection, path), selection)
            with self.assertRaises(h.ImmutableSelectionError):
                h.freeze_selection({'schema': 'test', 'value': 2}, path)
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)

    def test_public_selection_summary_is_aggregate_only(self):
        selection = h.select_pilot(synthetic_pool(), per_stratum=6)
        summary = h.public_selection_summary(selection)
        text = json.dumps(summary)
        self.assertNotIn('pilot_selected', summary)
        self.assertNotIn(selection['pilot_selected'][0]['pair_id'], text)
        self.assertEqual(summary['pilot']['selected_pairs'], 12)


class MergeTests(unittest.TestCase):
    def test_classify_clean_conflict_unrepeatable_and_error(self):
        tree = ('a' * 40).encode() + b'\n'
        clean = h.classify_merge({'exit': 0, 'stdout': tree, 'stderr': b''},
                                 {'exit': 0, 'stdout': tree, 'stderr': b''})
        self.assertEqual((clean['status'], clean['label']), ('complete', 'clean'))
        conflict_out = (tree + b'100644 ' + b'b' * 40 + b' 1\tf.txt\n'
                        b'CONFLICT (content): Merge conflict in f.txt\n')
        conflict = h.classify_merge({'exit': 1, 'stdout': conflict_out, 'stderr': b''},
                                    {'exit': 1, 'stdout': conflict_out, 'stderr': b''})
        self.assertEqual((conflict['status'], conflict['label']), ('complete', 'conflict'))
        self.assertEqual(conflict['conflict_paths'], ['f.txt'])
        unrepeatable = h.classify_merge({'exit': 0, 'stdout': tree, 'stderr': b''},
                                        {'exit': 1, 'stdout': conflict_out, 'stderr': b''})
        self.assertEqual(unrepeatable['status'], 'unrepeatable')
        error = h.classify_merge({'exit': 2, 'stdout': b'', 'stderr': b'bad'},
                                 {'exit': 2, 'stdout': b'', 'stderr': b'bad'})
        self.assertEqual((error['status'], error['label']), ('unavailable', None))
        missing = h.classify_merge({'exit': 0, 'stdout': b'', 'stderr': b''},
                                   {'exit': 0, 'stdout': b'', 'stderr': b''})
        self.assertEqual(missing['status'], 'unavailable')

    def test_parse_conflict_paths_deduplicates(self):
        text = ('100644 ' + 'b' * 40 + ' 1\tf.txt\n'
                'CONFLICT (content): Merge conflict in f.txt\n'
                '100644 ' + 'c' * 40 + ' 3\tother.txt\n')
        self.assertEqual(h.parse_conflict_paths(text), ['f.txt', 'other.txt'])


class LocalReplayTests(unittest.TestCase):
    def make_source(self, root):
        source = root / 'source'
        source.mkdir()
        subprocess.run(['git', 'init', '-q', str(source)], check=True)
        (source / 'f.txt').write_text('base\n')
        (source / 'other.txt').write_text('other base\n')
        subprocess.run(['git', '-C', str(source), 'add', 'f.txt', 'other.txt'], check=True)
        subprocess.run(['git', '-C', str(source), '-c', 'user.name=x', '-c', 'user.email=x@y',
                        'commit', '-q', '-m', 'base'], check=True)
        tree = subprocess.run(['git', '-C', str(source), 'rev-parse', 'HEAD^{tree}'],
                              check=True, stdout=subprocess.PIPE).stdout.decode().strip()
        archive = root / 'source.tar.gz'
        with tarfile.open(archive, 'w:gz') as tar:
            for name in ('f.txt', 'other.txt'):
                tar.add(source / name, arcname='source-abc/' + name)
        return tree, archive

    def test_archive_tree_and_conflicting_patches(self):
        with tempfile.TemporaryDirectory(prefix='cg-replay-') as directory:
            root = Path(directory)
            tree, archive = self.make_source(root)
            repo = root / 'build'
            h.init_repo(repo)
            entries = h.build_archive_entries(archive, repo, root / 'work')
            self.assertEqual(h.tree_from_entries(repo, entries), tree)
            base = h._git(repo, 'commit-tree', tree, input=b'base\n').stdout.decode().strip()
            patch_a = b'diff --git a/f.txt b/f.txt\n--- a/f.txt\n+++ b/f.txt\n@@ -1 +1 @@\n-base\n+A\n'
            patch_b = b'diff --git a/f.txt b/f.txt\n--- a/f.txt\n+++ b/f.txt\n@@ -1 +1 @@\n-base\n+B\n'
            applied_a = h.apply_patch(repo, tree, base, patch_a)
            applied_b = h.apply_patch(repo, tree, base, patch_b)
            merge = h.merge_heads(repo, [applied_a['head'], applied_b['head']])
            self.assertEqual(merge['label'], 'conflict')
            self.assertEqual(merge['conflict_paths'], ['f.txt'])

    def test_patch_failure_is_not_a_merge_label(self):
        with tempfile.TemporaryDirectory(prefix='cg-replay-') as directory:
            root = Path(directory)
            tree, archive = self.make_source(root)
            repo = root / 'build'
            h.init_repo(repo)
            entries = h.build_archive_entries(archive, repo, root / 'work')
            self.assertEqual(h.tree_from_entries(repo, entries), tree)
            base = h._git(repo, 'commit-tree', tree, input=b'base\n').stdout.decode().strip()
            bad = b'diff --git a/missing.txt b/missing.txt\n--- a/missing.txt\n+++ b/missing.txt\n@@ -1 +1 @@\n-x\n+y\n'
            with self.assertRaises(h.PatchNotApplicable):
                h.apply_patch(repo, tree, base, bad)

    def test_archive_tree_and_clean_patches(self):
        with tempfile.TemporaryDirectory(prefix='cg-replay-') as directory:
            root = Path(directory)
            tree, archive = self.make_source(root)
            repo = root / 'build'
            h.init_repo(repo)
            entries = h.build_archive_entries(archive, repo, root / 'work')
            self.assertEqual(h.tree_from_entries(repo, entries), tree)
            base = h._git(repo, 'commit-tree', tree, input=b'base\n').stdout.decode().strip()
            patch_a = b'diff --git a/f.txt b/f.txt\n--- a/f.txt\n+++ b/f.txt\n@@ -1 +1 @@\n-base\n+A\n'
            patch_b = (b'diff --git a/other.txt b/other.txt\n--- a/other.txt\n+++ b/other.txt\n'
                       b'@@ -1 +1 @@\n-other base\n+B\n')
            applied_a = h.apply_patch(repo, tree, base, patch_a)
            applied_b = h.apply_patch(repo, tree, base, patch_b)
            merge = h.merge_heads(repo, [applied_a['head'], applied_b['head']])
            self.assertEqual((merge['status'], merge['label']), ('complete', 'clean'))


class GitHubAndSummaryTests(unittest.TestCase):
    def test_gh_api_json_uses_gh_only(self):
        completed = subprocess.CompletedProcess(['gh', 'api', 'repos/a/b'], 0,
                                                b'{"sha":"abc"}', b'')
        with mock.patch.object(h.subprocess, 'run', return_value=completed) as run:
            data, digest = h.gh_api_json('repos/a/b')
        self.assertEqual(data, {'sha': 'abc'})
        self.assertEqual(digest, h.sha256_bytes(b'{"sha":"abc"}'))
        self.assertEqual(run.call_args.args[0], ['gh', 'api', 'repos/a/b'])

    def test_gh_api_json_maps_404(self):
        completed = subprocess.CompletedProcess(['gh', 'api', 'repos/a/b'], 1,
                                                b'', b'gh: Not Found (HTTP 404)')
        with mock.patch.object(h.subprocess, 'run', return_value=completed):
            with self.assertRaises(h.GitHubNotFound):
                h.gh_api_json('repos/a/b')

    def test_compare_replay_results_matches_evidence(self):
        first = {'status': 'complete', 'label': 'clean',
                 'provenance': {'base_tree': 'a' * 40},
                 'patches': [{'applied_tree': 'b' * 40}],
                 'merge': {'stdout_sha256': 'c' * 64}}
        second = {'status': 'complete', 'label': 'clean',
                  'provenance': {'base_tree': 'a' * 40},
                  'patches': [{'applied_tree': 'b' * 40}],
                  'merge': {'stdout_sha256': 'c' * 64, 'repeat_identical': True}}
        compared = h.compare_replay_results(first, second)
        self.assertTrue(all(compared[key] for key in (
            'status_match', 'label_match', 'base_tree_match',
            'applied_trees_match', 'merge_stdout_sha256_match')))
        self.assertTrue(compared['repeat_identical'])
        second['merge']['stdout_sha256'] = 'd' * 64
        self.assertFalse(h.compare_replay_results(first, second)['merge_stdout_sha256_match'])

    def test_public_summary_strips_raw_errors_and_paths(self):
        selection = h.select_pilot(synthetic_pool(), per_stratum=6)
        selection.update({'source': {'dataset': 'fixture'}, 'pool_counts': {'pairs': 24},
                          'limits': {'max_repo_kb': 1}})
        with tempfile.TemporaryDirectory(prefix='cg-summary-') as directory:
            private = Path(directory)
            replay = private / 'replay'
            replay.mkdir()
            target = selection['pilot_selected'][0]
            result = {
                'pair_id': target['pair_id'], 'status': 'error', 'label': None,
                'error': 'raw secret patch text', 'conflict_paths': ['secret.py'],
                'storage': {'archive_bytes': 10, 'patch_bytes': 20},
                'duration_s': 1.5,
                'merge': {'repeat_identical': False},
                'provenance': {'tree_verified': True},
            }
            (replay / (target['pair_id'] + '.json')).write_text(json.dumps(result))
            summary = h.summarize(selection, private)
            text = json.dumps(summary)
            self.assertNotIn('secret', text)
            self.assertNotIn('raw secret patch text', text)
            self.assertNotIn(target['pair_id'], text)
            self.assertEqual(summary['replay']['statuses']['error'], 1)
            self.assertEqual(summary['replay']['statuses']['not_attempted'], 11)


if __name__ == '__main__':
    unittest.main()
