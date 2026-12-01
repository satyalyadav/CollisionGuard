"""A sealed test split that nobody can quietly retune against.

The rule is stateless: a repository goes to the sealed test set when a hash of
its name falls below a fixed fraction. Every pair from one repository lands on
the same side, so train and test never share a repository, and anyone can
recompute the assignment from the public pair list. The frozen manifest records
the exact ids, their digests and the rule, and a small ledger records every time
the sealed set is scored.

Sealed means no tuning or model selection on the test repositories from the
moment of the freeze. It does not mean the pairs were never seen before: the
natural cohort was already used for cross-validation and for building the v0.2
product model, and the manifest says so.
"""
import hashlib
import json
from datetime import datetime, timezone

PROTOCOL_VERSION = 'sealed-split-1'
DEFAULT_SALT = 'collisionguard-sealed-split-v1'
DEFAULT_FRACTION = 0.20

CAVEATS = (
    'Sealed from the freeze onward: no tuning, feature choice or model selection on the test '
    'repositories after this file was written.',
    'Not untouched data: every pair in the natural cohort was already used in cross-validation '
    'and in building the v0.2 product model before this split existed.',
    'The v0.2 product artifact was trained on all pairs, including the test repositories, so '
    'its scores must not be reported on this split.',
    'Retrospective co-active PR pairs, not tasks dispatched from a common queue; prevalence is '
    'not a population base rate.',
)


class SealedSplitError(ValueError):
    pass


def repo_key(repo):
    return str(repo).strip().casefold()


def bucket(repo, salt=DEFAULT_SALT):
    """Map a repository to a number in [0, 1), the same on every machine."""
    digest = hashlib.sha256(('%s:%s' % (salt, repo_key(repo))).encode('utf-8')).hexdigest()
    return int(digest[:8], 16) / 2 ** 32


def side(repo, fraction=DEFAULT_FRACTION, salt=DEFAULT_SALT):
    return 'test' if bucket(repo, salt) < fraction else 'dev'


def _digest(values):
    return hashlib.sha256('\n'.join(values).encode('utf-8')).hexdigest()


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True)


def manifest_digest(manifest):
    """SHA-256 of the manifest body, ignoring its own digest field."""
    body = {k: v for k, v in manifest.items() if k != 'manifest_sha256'}
    return hashlib.sha256(_canonical(body).encode('utf-8')).hexdigest()


def _check_rows(rows):
    seen = set()
    for row in rows:
        for key in ('instance_id', 'repo', 'label'):
            if key not in row:
                raise SealedSplitError('row is missing %r' % key)
        if row['instance_id'] in seen:
            raise SealedSplitError('duplicate instance_id %r' % row['instance_id'])
        seen.add(row['instance_id'])


def _count(rows):
    return {'pairs': len(rows),
            'conflicts': sum(int(r['label']) for r in rows),
            'repositories': len({repo_key(r['repo']) for r in rows})}


def freeze(rows, fraction=DEFAULT_FRACTION, salt=DEFAULT_SALT, source=None,
           source_sha256=None, frozen_at=None):
    """Build the manifest for rows with instance_id, repo and label (0/1)."""
    if not 0 < fraction < 1:
        raise SealedSplitError('fraction must be between 0 and 1')
    rows = [dict(r, label=int(r['label'])) for r in rows]
    _check_rows(rows)
    test = sorted(r['instance_id'] for r in rows if side(r['repo'], fraction, salt) == 'test')
    dev = sorted(r['instance_id'] for r in rows if side(r['repo'], fraction, salt) == 'dev')
    if not test or not dev:
        raise SealedSplitError('the rule leaves %d dev and %d test pairs' % (len(dev), len(test)))
    by_side = {'dev': [r for r in rows if side(r['repo'], fraction, salt) == 'dev'],
               'test': [r for r in rows if side(r['repo'], fraction, salt) == 'test']}
    dev_repos = sorted({repo_key(r['repo']) for r in by_side['dev']})
    test_repos = sorted({repo_key(r['repo']) for r in by_side['test']})
    manifest = {
        'protocol_version': PROTOCOL_VERSION,
        'rule': ('A repository is in the sealed test set when sha256("<salt>:<repository, '
                 'case-folded>")[:8] / 2**32 is below test_fraction. All pairs of a repository '
                 'share one side.'),
        'salt': salt,
        'test_fraction': fraction,
        'source': source,
        'source_sha256': source_sha256,
        'frozen_at': frozen_at or datetime.now(timezone.utc).isoformat(),
        'counts': {'dev': _count(by_side['dev']), 'test': _count(by_side['test'])},
        'dev_ids': dev,
        'test_ids': test,
        'dev_ids_sha256': _digest(dev),
        'test_ids_sha256': _digest(test),
        'dev_repositories': dev_repos,
        'test_repositories': test_repos,
        'dev_repositories_sha256': _digest(dev_repos),
        'test_repositories_sha256': _digest(test_repos),
        'caveats': list(CAVEATS),
    }
    manifest['manifest_sha256'] = manifest_digest(manifest)
    return manifest


def verify_manifest(manifest):
    """Raise SealedSplitError if the manifest was edited or is inconsistent."""
    for key in ('protocol_version', 'salt', 'test_fraction', 'dev_ids', 'test_ids',
                'dev_ids_sha256', 'test_ids_sha256', 'manifest_sha256',
                'dev_repositories', 'test_repositories',
                'dev_repositories_sha256', 'test_repositories_sha256'):
        if key not in manifest:
            raise SealedSplitError('manifest is missing %r' % key)
    if manifest['protocol_version'] != PROTOCOL_VERSION:
        raise SealedSplitError('unknown protocol version %r' % manifest['protocol_version'])
    if _digest(manifest['dev_ids']) != manifest['dev_ids_sha256']:
        raise SealedSplitError('dev id list does not match its digest')
    if _digest(manifest['test_ids']) != manifest['test_ids_sha256']:
        raise SealedSplitError('test id list does not match its digest')
    if set(manifest['dev_ids']) & set(manifest['test_ids']):
        raise SealedSplitError('an id is on both sides of the split')
    if _digest(manifest['dev_repositories']) != manifest['dev_repositories_sha256']:
        raise SealedSplitError('development repository list does not match its digest')
    if _digest(manifest['test_repositories']) != manifest['test_repositories_sha256']:
        raise SealedSplitError('test repository list does not match its digest')
    if set(manifest['dev_repositories']) & set(manifest['test_repositories']):
        raise SealedSplitError('a repository is on both sides of the split')
    if manifest_digest(manifest) != manifest['manifest_sha256']:
        raise SealedSplitError('manifest digest does not match its contents')


def split_rows(manifest, rows):
    """Return (dev_rows, test_rows), failing loudly on anything unexpected.

    Every row must be listed in the manifest, its repository must hash to the
    side the manifest gave it, and no repository may appear on both sides.
    """
    verify_manifest(manifest)
    _check_rows(rows)
    dev_ids, test_ids = set(manifest['dev_ids']), set(manifest['test_ids'])
    fraction, salt = manifest['test_fraction'], manifest['salt']
    dev, test = [], []
    for row in rows:
        iid = row['instance_id']
        if iid in test_ids:
            expected, target = 'test', test
        elif iid in dev_ids:
            expected, target = 'dev', dev
        else:
            raise SealedSplitError('pair %s is not in the frozen manifest; the split was frozen '
                                   'on a different pair list' % iid)
        if side(row['repo'], fraction, salt) != expected:
            raise SealedSplitError('pair %s sits on the wrong side for repository %s'
                                   % (iid, row['repo']))
        target.append(row)
    dev_repos, test_repos = {repo_key(r['repo']) for r in dev}, {repo_key(r['repo']) for r in test}
    shared = dev_repos & test_repos
    if shared:
        raise SealedSplitError('repositories on both sides: %s' % sorted(shared)[:3])
    if not test_repos <= set(manifest['test_repositories']) \
            or not dev_repos <= set(manifest['dev_repositories']):
        raise SealedSplitError('a repository is not on the frozen repository list for its side')
    return dev, test


def verify_against_rows(manifest, rows):
    """Check that the manifest lists exactly these rows and nothing else."""
    dev, test = split_rows(manifest, rows)
    listed = len(manifest['dev_ids']) + len(manifest['test_ids'])
    if len(dev) + len(test) != listed:
        raise SealedSplitError('manifest lists %d pairs but %d were supplied'
                               % (listed, len(dev) + len(test)))
    return dev, test


def read_ledger(path):
    path = _as_path(path)
    if not path.is_file():
        return []
    entries = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(entries, list):
        raise SealedSplitError('ledger must be a JSON list')
    return entries


def check_unopened(ledger, manifest_sha256, allow_rerun=False):
    """Refuse a second look at the sealed set unless the rerun is explicit."""
    earlier = [e for e in ledger if e.get('manifest_sha256') == manifest_sha256]
    if earlier and not allow_rerun:
        raise SealedSplitError(
            'the sealed test set was already scored on %s; pass --allow-rerun to score it again '
            'and keep the earlier entry in the ledger' % earlier[-1].get('run_at'))
    return earlier


def append_ledger(path, entry):
    path = _as_path(path)
    entries = read_ledger(path)
    entries.append(entry)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries, indent=2, sort_keys=True) + '\n', encoding='utf-8')


def _as_path(path):
    from pathlib import Path
    return Path(path)
