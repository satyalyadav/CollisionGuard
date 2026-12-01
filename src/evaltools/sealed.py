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
import errno
import hashlib
import json
import os
import tempfile
import uuid
from contextlib import contextmanager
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

    def unique_strings(values, name, normalize=None):
        if not isinstance(values, list):
            raise SealedSplitError('%s must be a list' % name)
        normalized = []
        for value in values:
            if not isinstance(value, str) or not value.strip():
                raise SealedSplitError('%s must contain non-empty strings' % name)
            normalized.append(normalize(value) if normalize else value)
        if len(set(normalized)) != len(normalized):
            raise SealedSplitError('%s contains duplicate values' % name)
        return set(normalized)

    dev_ids = unique_strings(manifest['dev_ids'], 'dev_ids')
    test_ids = unique_strings(manifest['test_ids'], 'test_ids')
    dev_repositories = unique_strings(
        manifest['dev_repositories'], 'dev_repositories', repo_key)
    test_repositories = unique_strings(
        manifest['test_repositories'], 'test_repositories', repo_key)
    if dev_ids & test_ids:
        raise SealedSplitError('an id is on both sides of the split')
    if dev_repositories & test_repositories:
        raise SealedSplitError('a repository is on both sides of the split')

    counts = manifest.get('counts')
    if not isinstance(counts, dict):
        raise SealedSplitError('manifest counts must be an object')
    for side_name, pair_ids, repositories in (
            ('dev', manifest['dev_ids'], manifest['dev_repositories']),
            ('test', manifest['test_ids'], manifest['test_repositories'])):
        record = counts.get(side_name)
        if not isinstance(record, dict):
            raise SealedSplitError('manifest counts.%s must be an object' % side_name)
        for field in ('pairs', 'conflicts', 'repositories'):
            value = record.get(field)
            if type(value) is not int:
                raise SealedSplitError(
                    'manifest counts.%s.%s must be an integer' % (side_name, field))
        if record['pairs'] != len(pair_ids):
            raise SealedSplitError(
                'manifest counts.%s.pairs does not match its id list' % side_name)
        if record['repositories'] != len(repositories):
            raise SealedSplitError(
                'manifest counts.%s.repositories does not match its repository list'
                % side_name)
        if not 0 <= record['conflicts'] <= record['pairs']:
            raise SealedSplitError(
                'manifest counts.%s.conflicts must be between zero and pairs' % side_name)

    if _digest(manifest['dev_ids']) != manifest['dev_ids_sha256']:
        raise SealedSplitError('dev id list does not match its digest')
    if _digest(manifest['test_ids']) != manifest['test_ids_sha256']:
        raise SealedSplitError('test id list does not match its digest')
    if _digest(manifest['dev_repositories']) != manifest['dev_repositories_sha256']:
        raise SealedSplitError('development repository list does not match its digest')
    if _digest(manifest['test_repositories']) != manifest['test_repositories_sha256']:
        raise SealedSplitError('test repository list does not match its digest')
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
    if not test_repos <= {repo_key(repo) for repo in manifest['test_repositories']} \
            or not dev_repos <= {repo_key(repo) for repo in manifest['dev_repositories']}:
        raise SealedSplitError('a repository is not on the frozen repository list for its side')
    return dev, test


def verify_against_rows(manifest, rows):
    """Check that both sides contain exactly the frozen pair ids."""
    dev, test = split_rows(manifest, rows)
    expected = {
        "development": set(manifest["dev_ids"]),
        "test": set(manifest["test_ids"]),
    }
    actual = {
        "development": {row["instance_id"] for row in dev},
        "test": {row["instance_id"] for row in test},
    }
    for side_name in ("development", "test"):
        missing = expected[side_name] - actual[side_name]
        extra = actual[side_name] - expected[side_name]
        if missing or extra:
            raise SealedSplitError(
                "%s pair ids do not match the frozen manifest "
                "(missing %s, extra %s)" %
                (side_name, sorted(missing)[:3], sorted(extra)[:3]))
    expected_repositories = {
        'development': {repo_key(repo) for repo in manifest['dev_repositories']},
        'test': {repo_key(repo) for repo in manifest['test_repositories']},
    }
    actual_repositories = {
        'development': {repo_key(row['repo']) for row in dev},
        'test': {repo_key(row['repo']) for row in test},
    }
    for side_name in ('development', 'test'):
        missing = expected_repositories[side_name] - actual_repositories[side_name]
        extra = actual_repositories[side_name] - expected_repositories[side_name]
        if missing or extra:
            raise SealedSplitError(
                '%s repository names do not match the frozen manifest '
                '(missing %s, extra %s)' %
                (side_name, sorted(missing)[:3], sorted(extra)[:3]))
    return dev, test


def read_ledger(path):
    path = _as_path(path)
    if not path.is_file():
        return []
    entries = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(entries, list):
        raise SealedSplitError('ledger must be a JSON list')
    if not all(isinstance(entry, dict) for entry in entries):
        raise SealedSplitError('ledger entries must be JSON objects')
    return entries


def check_unopened(ledger, manifest_sha256, allow_rerun=False):
    """Refuse a second look unless the rerun is explicit.

    Entries without a manifest digest predate this ledger field. Treat them as
    relevant to every manifest so an older run cannot silently reopen the split.
    """
    earlier = [entry for entry in ledger
               if entry.get('manifest_sha256') in (None, manifest_sha256)]
    if earlier and not allow_rerun:
        raise SealedSplitError(
            'the sealed test set already has a ledger entry; pass --allow-rerun '
            'to score it again and keep the earlier entry')
    return earlier


def write_text_atomic(path, text):
    """Atomically replace a UTF-8 text file and flush it to disk."""
    path = _as_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
                mode='w', encoding='utf-8', newline='', dir=path.parent,
                prefix=path.name + '.', suffix='.tmp', delete=False) as handle:
            temporary = handle.name
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
        if hasattr(os, 'O_DIRECTORY'):
            descriptor = os.open(str(path.parent), os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
    finally:
        if temporary is not None:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass


def write_json_atomic(path, value):
    write_text_atomic(path, json.dumps(value, indent=2, sort_keys=True) + '\n')


def _write_ledger(path, entries):
    write_json_atomic(path, entries)


@contextmanager
def ledger_lock(path):
    """Acquire the cross-process lock shared by scoring and split freezing.

    A sidecar lock remains next to the ledger because replacing the ledger file
    itself would let another process lock a different inode.
    """
    path = _as_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(path.name + '.lock')
    with open(lock_path, 'a+b') as handle:
        try:
            if os.name == 'nt':
                import msvcrt
                handle.seek(0)
                if not handle.read(1):
                    handle.write(b'\0')
                    handle.flush()
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            busy = isinstance(exc, BlockingIOError) or exc.errno in (
                errno.EACCES, errno.EAGAIN, errno.EDEADLK)
            if busy:
                raise SealedSplitError(
                    'a sealed test run or split freeze is already in progress') from exc
            raise
        try:
            yield
        finally:
            if os.name == 'nt':
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


@contextmanager
def reserve_test_run(path, manifest_sha256, allow_rerun=False,
                     manifest_path=None, metadata=None):
    """Durably reserve and hold one sealed scoring run until it finishes."""
    with ledger_lock(path):
        if manifest_path is not None:
            current = json.loads(_as_path(manifest_path).read_text(encoding='utf-8'))
            verify_manifest(current)
            if current['manifest_sha256'] != manifest_sha256:
                raise SealedSplitError(
                    'the frozen manifest changed before the test run could be reserved')
        entries = read_ledger(path)
        check_unopened(entries, manifest_sha256, allow_rerun)
        entry = {
            'run_id': uuid.uuid4().hex,
            'run_at': datetime.now(timezone.utc).isoformat(),
            'manifest_sha256': manifest_sha256,
            'allow_rerun': bool(allow_rerun),
            'status': 'started',
        }
        for key, value in (metadata or {}).items():
            if key in entry:
                raise ValueError('reservation metadata cannot replace %r' % key)
            entry[key] = value
        entries.append(entry)
        _write_ledger(path, entries)
        try:
            yield entry
        except BaseException as exc:
            entry['status'] = 'failed'
            entry['finished_at'] = datetime.now(timezone.utc).isoformat()
            entry['failure_type'] = type(exc).__name__
            try:
                _write_ledger(path, entries)
            except OSError:
                # The durable started entry still blocks an implicit rerun.
                pass
            raise
        else:
            entry['status'] = 'completed'
            entry['finished_at'] = datetime.now(timezone.utc).isoformat()
            _write_ledger(path, entries)


def append_ledger(path, entry):
    """Append one ledger entry under the shared lock with an atomic replacement."""
    with ledger_lock(path):
        entries = read_ledger(path)
        entries.append(dict(entry))
        _write_ledger(path, entries)


def _as_path(path):
    from pathlib import Path
    return Path(path)
