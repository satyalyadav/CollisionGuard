#!/usr/bin/env python3
"""Bounded SWE-rebench same-base pair harvest and replay pilot.

The script selects one pair per repository from the pinned test split, freezes the
selection before reading any merge label, and replays the two code patches against a
tree rebuilt from the exact base commit. Nothing downloaded is executed.

Subcommands:
  build-pool   read the pinned parquet files, build the same-base pair pool
  select       freeze a mixed-overlap pilot after GitHub provenance preflight
  replay       replay the frozen pilot with Git 2.43.0
  verify       replay again and compare with the retained results
  summarize    rebuild the public aggregate from private results

Run network or replay commands under ``timeout -k``. The replay is sequential and
holds a private lock so that two copies cannot run at once.
"""

from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import fcntl
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATASET = 'nebius/SWE-rebench'
REVISION = '89cdfbab4ab1bd8f5a658bb212d1b63624f4f881'
SEED = '20261130'
GIT_VERSION = 'git version 2.43.0'
CATALOG = ROOT / 'data/private/research/swe-rebench-verification-2026-11/catalog-metadata.json'
NATURAL = ROOT / 'data/natural-cohort-2026-11/hf/pairs.csv'
DEFAULT_PARQUET = Path('/tmp/opencode/cg-swe-rebench/data')
PRIVATE = ROOT / 'data/private/research/swe-rebench-external-pairs'
PUBLIC = ROOT / 'data/swe-rebench-external-pairs'
PARQUET_FILES = ['test-00000-of-00002.parquet', 'test-00001-of-00002.parquet']
EXPECTED_ROWS = 21336
EXPECTED_GROUPS = 799
EXPECTED_PAIRS = 999
EXPECTED_REPOS = 321
EXPECTED_PAIR_TASKS = 1691
EXPECTED_OVERLAP = 756
EXPECTED_DISJOINT = 243
EXPECTED_ONE_SHARED = 265
EXPECTED_TWO_PLUS = 491
EXPECTED_NATURAL_ROWS = 673
EXPECTED_NATURAL_REPOS = 616
MAX_REPO_KB = 250_000
MAX_ARCHIVE_BYTES = 128 * 1024 * 1024
MAX_MEMBER_BYTES = 64 * 1024 * 1024
MAX_DECODED_BYTES = 512 * 1024 * 1024
MAX_TREE_ENTRIES = 60_000
MAX_REPAIR_FILES = 32
MIN_PILOT_PAIRS = 12
MAX_PILOT_PAIRS = 24
MIB = 1024 * 1024
DIFF_PATH_RE = re.compile(r'diff --git a/([^ ]+) b/')
HEX_TREE_RE = re.compile(r'^[0-9a-f]{40,64}$')
CONFLICT_STAGE_RE = re.compile(r'^\d{6} [0-9a-f]{40,64} [123]\t(.+)$')
CONFLICT_LINE_RE = re.compile(r'^CONFLICT \([^)]+\): (?:.* in|.* at) (.+)$')


class HarvestError(Exception):
    """A safe-to-report problem with the requested operation."""


class IntegrityError(HarvestError):
    """Pinned inputs or retained evidence disagree."""


class CapacityError(HarvestError):
    """A named byte or entry cap would be exceeded."""


class ProvenanceError(HarvestError):
    """The archive, tree or task row does not match the pinned record."""


class ImmutableSelectionError(HarvestError):
    """A frozen selection would be changed."""


class PatchNotApplicable(HarvestError):
    """A code patch does not apply to the verified base tree."""

    def __init__(self, message, *, exit_code, stderr, patch_sha256):
        super().__init__(message)
        self.exit_code = exit_code
        self.stderr = stderr
        self.patch_sha256 = patch_sha256


class GitHubNotFound(HarvestError):
    """GitHub returned 404 for an object the pin names."""


class GitHubError(HarvestError):
    """gh failed for a reason other than a missing object."""


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def git_blob_sha(data: bytes) -> str:
    return hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()


def canonical_json(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode('utf-8')


def pretty_json(value) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=True) + '\n').encode('utf-8')


def read_json(path: Path):
    return json.loads(path.read_bytes())


def atomic_write(path: Path, data: bytes, mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('wb') as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.chmod(tmp, mode)
    os.replace(tmp, path)


def ensure_private_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or path.is_symlink():
        raise HarvestError(f'not a real directory: {path}')
    if stat.S_IMODE(info.st_mode) & 0o077:
        raise HarvestError(f'private directory has group or other permissions: {path}')


def canonical_pair_key(repo: str, base: str, instances) -> str:
    return '\n'.join([SEED, repo.casefold(), base, *sorted(instances)])


def pair_sha256(repo: str, base: str, instances) -> str:
    return sha256_bytes(canonical_pair_key(repo, base, instances).encode('utf-8'))


def pair_id_for(repo: str, base: str, instances) -> str:
    return 'srb-' + pair_sha256(repo, base, instances)[:16]


def extract_changed_paths(patch: str) -> list[str]:
    return sorted(set(DIFF_PATH_RE.findall(patch or '')))


def parse_iso(value: str):
    try:
        return dt.datetime.fromisoformat(value.replace('Z', '+00:00')).astimezone(dt.timezone.utc)
    except (TypeError, ValueError):
        return None


def load_catalog(path: Path) -> dict:
    rows = read_json(path)
    if not isinstance(rows, list) or len(rows) != EXPECTED_ROWS:
        raise IntegrityError(f'catalog must contain {EXPECTED_ROWS} rows')
    catalog = {}
    for row in rows:
        if not isinstance(row, list) or len(row) != 3:
            raise IntegrityError('catalog row is not [instance_id, repo, base_commit]')
        instance, repo, base = row
        if not all(isinstance(x, str) and x for x in (instance, repo, base)):
            raise IntegrityError('catalog row has an empty field')
        if instance in catalog:
            raise IntegrityError(f'duplicate catalog instance: {instance}')
        catalog[instance] = (repo, base)
    return catalog


def load_natural_repos(path: Path) -> tuple[set[str], set[str]]:
    rows = list(csv.DictReader(path.open(newline='', encoding='utf-8')))
    if len(rows) != EXPECTED_NATURAL_ROWS:
        raise IntegrityError(f'natural cohort must contain {EXPECTED_NATURAL_ROWS} pair rows')
    exact = {row['repo'].strip() for row in rows}
    if not all(exact) or len(exact) != EXPECTED_NATURAL_REPOS:
        raise IntegrityError(f'natural cohort must contain {EXPECTED_NATURAL_REPOS} repositories')
    return exact, {repo.casefold() for repo in exact}


def verify_pin(parquet_dir: Path) -> dict:
    records = []
    base_dir = parquet_dir.parent
    for name in PARQUET_FILES:
        path = parquet_dir / name
        if not path.is_file():
            raise IntegrityError(f'missing pinned parquet file: {path}')
        actual = sha256_file(path)
        meta_path = base_dir / '.cache/huggingface/download/data' / (name + '.metadata')
        pin_verified = False
        if meta_path.is_file():
            lines = meta_path.read_text(encoding='utf-8').splitlines()
            if len(lines) < 2:
                raise IntegrityError(f'incomplete Hugging Face metadata: {meta_path}')
            if lines[0].strip() != REVISION:
                raise IntegrityError(f'parquet revision mismatch for {name}')
            if lines[1].strip() != actual:
                raise IntegrityError(f'parquet digest mismatch for {name}')
            pin_verified = True
        records.append({'name': name, 'bytes': path.stat().st_size, 'sha256': actual,
                        'pin_metadata_sha256_verified': pin_verified})
    tree_record = base_dir / '.cache/huggingface/trees' / (REVISION + '.json')
    tree_sha = None
    if tree_record.is_file():
        tree_sha = sha256_file(tree_record)
    return {'dataset': DATASET, 'revision': REVISION, 'files': records,
            'tree_metadata_sha256': tree_sha}


def load_parquet_tasks(parquet_dir: Path) -> dict:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise HarvestError('pyarrow is required to read the pinned parquet files') from exc
    tasks = {}
    columns = ['instance_id', 'repo', 'base_commit', 'patch', 'test_patch',
               'problem_statement', 'created_at', 'license_name']
    for name in PARQUET_FILES:
        path = parquet_dir / name
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=1024, columns=columns):
            data = batch.to_pydict()
            for idx, instance in enumerate(data['instance_id']):
                if not instance or instance in tasks:
                    raise IntegrityError(f'duplicate or empty instance id: {instance!r}')
                repo = data['repo'][idx]
                base = data['base_commit'][idx]
                patch = data['patch'][idx]
                test_patch = data['test_patch'][idx]
                problem = data['problem_statement'][idx]
                if not repo or not base:
                    raise IntegrityError(f'missing repository or base for {instance}')
                tasks[instance] = {
                    'instance_id': instance,
                    'repo': repo,
                    'base_commit': base,
                    'created_at': data['created_at'][idx],
                    'license_name': data['license_name'][idx],
                    'patch_sha256': sha256_bytes((patch or '').encode('utf-8')),
                    'patch_bytes': len((patch or '').encode('utf-8')),
                    'test_patch_sha256': sha256_bytes((test_patch or '').encode('utf-8')),
                    'test_patch_bytes': len((test_patch or '').encode('utf-8')),
                    'problem_statement_sha256': sha256_bytes((problem or '').encode('utf-8')),
                    'changed_paths': extract_changed_paths(patch or ''),
                }
    if len(tasks) != EXPECTED_ROWS:
        raise IntegrityError(f'parquet row count is {len(tasks)}, expected {EXPECTED_ROWS}')
    return tasks


def task_evidence(task: dict) -> dict:
    return {key: task[key] for key in (
        'instance_id', 'patch_sha256', 'patch_bytes', 'test_patch_sha256',
        'test_patch_bytes', 'problem_statement_sha256', 'created_at', 'license_name')} | {
        'changed_paths_count': len(task['changed_paths'])}


def build_pool(tasks: dict, catalog: dict, natural_ci: set[str], pin: dict) -> dict:
    if set(tasks) != set(catalog):
        raise IntegrityError('parquet and retained catalog instance ids differ')
    for instance, (repo, base) in catalog.items():
        task = tasks[instance]
        if task['repo'] != repo or task['base_commit'] != base:
            raise IntegrityError(f'parquet row disagrees with catalog for {instance}')
    groups = collections.defaultdict(set)
    for instance, task in tasks.items():
        groups[(task['repo'], task['base_commit'])].add(instance)
    multi = {key: sorted(values) for key, values in groups.items() if len(values) >= 2}
    pairs = []
    counts = collections.Counter()
    for (repo, base), instances in sorted(multi.items()):
        for left_index, left in enumerate(instances):
            for right in instances[left_index + 1:]:
                left_task, right_task = tasks[left], tasks[right]
                shared = set(left_task['changed_paths']) & set(right_task['changed_paths'])
                stratum = 'overlap' if shared else 'disjoint'
                counts[stratum] += 1
                if len(shared) == 1:
                    counts['one_shared'] += 1
                if len(shared) >= 2:
                    counts['two_plus'] += 1
                left_time = parse_iso(left_task['created_at'])
                right_time = parse_iso(right_task['created_at'])
                gap = None
                if left_time and right_time:
                    gap = round(abs((left_time - right_time).total_seconds()) / 86400.0, 3)
                pair_sha = pair_sha256(repo, base, [left, right])
                pairs.append({
                    'pair_id': pair_id_for(repo, base, [left, right]),
                    'pair_sha256': pair_sha,
                    'repo': repo,
                    'base_commit': base,
                    'instances': [left, right],
                    'stratum': stratum,
                    'shared_path_count': len(shared),
                    'shared_paths_sha256': sha256_bytes('\0'.join(sorted(shared)).encode('utf-8')),
                    'created_gap_days': gap,
                    'license_complete': bool(left_task['license_name'] and right_task['license_name']),
                    'excluded_natural_cohort': repo.casefold() in natural_ci,
                    'tasks': [task_evidence(left_task), task_evidence(right_task)],
                })
    pair_ids = [pair['pair_id'] for pair in pairs]
    if len(set(pair_ids)) != len(pair_ids):
        raise IntegrityError('pair id collision')
    repo_count = len({pair['repo'] for pair in pairs})
    if (len(multi), len(pairs), repo_count) != (EXPECTED_GROUPS, EXPECTED_PAIRS, EXPECTED_REPOS):
        raise IntegrityError('same-base pool counts differ from the pinned verification')
    if (counts['overlap'], counts['disjoint'], counts['one_shared'], counts['two_plus']) != (
            EXPECTED_OVERLAP, EXPECTED_DISJOINT, EXPECTED_ONE_SHARED, EXPECTED_TWO_PLUS):
        raise IntegrityError('changed-path overlap counts differ from the pinned verification')
    if sum(len(values) for values in multi.values()) != EXPECTED_PAIR_TASKS:
        raise IntegrityError('task count in same-base groups differs from the pinned verification')
    excluded = [pair for pair in pairs if pair['excluded_natural_cohort']]
    kept = [pair for pair in pairs if not pair['excluded_natural_cohort']]
    pool = {
        'schema': 'swe-rebench-external-pairs-pool-v1',
        'generated_at': now(),
        'source': pin,
        'seed': SEED,
        'counts': {
            'catalog_rows': len(tasks),
            'same_base_groups': len(multi),
            'pairs': len(pairs),
            'repositories': repo_count,
            'tasks_in_pairs': sum(len(values) for values in multi.values()),
            'overlap_pairs': counts['overlap'],
            'one_shared_path_pairs': counts['one_shared'],
            'two_plus_shared_path_pairs': counts['two_plus'],
            'disjoint_pairs': counts['disjoint'],
            'license_incomplete_pairs': sum(not pair['license_complete'] for pair in pairs),
            'natural_cohort_repositories': len(natural_ci),
            'excluded_pairs': len(excluded),
            'excluded_repositories': sorted({pair['repo'] for pair in excluded}),
            'pairs_after_exclusion': len(kept),
            'repositories_after_exclusion': len({pair['repo'] for pair in kept}),
        },
        'pairs': pairs,
    }
    pool['pool_sha256'] = sha256_bytes(canonical_json(pairs))
    return pool


def write_pool(pool: dict, path: Path) -> dict:
    ensure_private_dir(path.parent)
    if path.exists():
        old = read_json(path)
        if old.get('pool_sha256') != pool['pool_sha256'] or old.get('counts') != pool['counts']:
            raise IntegrityError('retained pool differs from the recomputed pool')
        return old
    atomic_write(path, pretty_json(pool))
    atomic_write(path.with_name('pool.sha256'), (pool['pool_sha256'] + '\n').encode())
    return pool


# ---------------------------------------------------------------- GitHub via gh

def _gh_env() -> dict:
    env = os.environ.copy()
    env.update({'NO_COLOR': '1', 'GH_PAGER': 'cat', 'GH_PROMPT_DISABLED': '1',
                'GIT_TERMINAL_PROMPT': '0'})
    return env


def _classify_gh_error(stderr: str) -> Exception:
    text = stderr.strip()
    if 'HTTP 404' in text or 'Not Found' in text:
        return GitHubNotFound(text[:500])
    return GitHubError(text[:1000])


def gh_api_json(endpoint: str, cap: int = 64 * MIB, timeout: int = 180) -> tuple[dict, str]:
    proc = subprocess.run(['gh', 'api', endpoint], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          timeout=timeout, env=_gh_env())
    if proc.returncode:
        raise _classify_gh_error(proc.stderr.decode('utf-8', 'replace'))
    if len(proc.stdout) > cap:
        raise CapacityError(f'gh api response for {endpoint} exceeds {cap} bytes')
    try:
        return json.loads(proc.stdout), sha256_bytes(proc.stdout)
    except json.JSONDecodeError as exc:
        raise GitHubError(f'gh api returned invalid JSON for {endpoint}') from exc


def gh_capture(args: list[str], cap: int, timeout: int = 600) -> tuple[bytes, str]:
    proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            start_new_session=True, env=_gh_env())
    digest = hashlib.sha256()
    chunks = []
    total = 0
    try:
        while True:
            chunk = proc.stdout.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > cap:
                raise CapacityError(f'gh response exceeds {cap} bytes')
            digest.update(chunk)
            chunks.append(chunk)
        stderr = proc.stderr.read(8192)
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, 9)
        proc.wait()
        raise GitHubError('gh command timed out')
    except Exception:
        if proc.poll() is None:
            os.killpg(proc.pid, 9)
            proc.wait()
        raise
    if proc.returncode:
        raise _classify_gh_error(stderr.decode('utf-8', 'replace'))
    data = b''.join(chunks)
    if sha256_bytes(data) != digest.hexdigest():
        raise IntegrityError('gh response hash changed while reading')
    return data, digest.hexdigest()


def gh_download(endpoint: str, destination: Path, cap: int, timeout: int = 900) -> dict:
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_name(destination.name + '.part')
    proc = subprocess.Popen(['gh', 'api', endpoint], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, start_new_session=True, env=_gh_env())
    digest = hashlib.sha256()
    total = 0
    try:
        with tmp.open('wb') as handle:
            while True:
                chunk = proc.stdout.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > cap:
                    raise CapacityError(f'download for {endpoint} exceeds {cap} bytes')
                digest.update(chunk)
                handle.write(chunk)
        stderr = proc.stderr.read(8192)
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, 9)
        proc.wait()
        tmp.unlink(missing_ok=True)
        raise GitHubError('gh download timed out')
    except Exception:
        if proc.poll() is None:
            os.killpg(proc.pid, 9)
            proc.wait()
        tmp.unlink(missing_ok=True)
        raise
    if proc.returncode:
        tmp.unlink(missing_ok=True)
        raise _classify_gh_error(stderr.decode('utf-8', 'replace'))
    os.replace(tmp, destination)
    return {'url': f'gh api {endpoint}', 'bytes': total, 'sha256': digest.hexdigest()}


def gh_repo_meta(repo: str) -> tuple[dict, str]:
    return gh_api_json(f'repos/{repo}')


def gh_commit(repo: str, base: str) -> tuple[dict, str]:
    return gh_api_json(f'repos/{repo}/git/commits/{base}')


def gh_tree(repo: str, tree: str) -> tuple[dict, str]:
    return gh_api_json(f'repos/{repo}/git/trees/{tree}?recursive=1', cap=128 * MIB)


def gh_blob(repo: str, blob: str) -> tuple[bytes, str]:
    data, digest = gh_capture(['gh', 'api', f'repos/{repo}/git/blobs/{blob}',
                               '-H', 'Accept: application/vnd.github.raw'], MAX_MEMBER_BYTES)
    if git_blob_sha(data) != blob:
        raise ProvenanceError('GitHub blob content does not match its object id')
    return data, digest


def check_gh_auth() -> None:
    proc = subprocess.run(['gh', 'auth', 'status'], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          env=_gh_env())
    if proc.returncode:
        raise GitHubError('gh is not authenticated for GitHub reads')


# ---------------------------------------------------------------- archive and tree

def validate_repo_path(path: str) -> str:
    if not path or path.startswith('/') or '\\' in path or '\x00' in path:
        raise ProvenanceError('unsafe archive path')
    parts = path.split('/')
    if any(part in ('', '.', '..', '.git') for part in parts):
        raise ProvenanceError('unsafe archive path component')
    return path


def build_archive_entries(archive: Path, repo: Path, work: Path) -> dict:
    work.mkdir(parents=True, exist_ok=True)
    links = work / '.cg-links'
    links.mkdir()
    items = []
    seen = set()
    total = 0
    root = None
    with tarfile.open(archive, 'r:gz') as tar:
        for member in tar:
            name = member.name
            if not name:
                continue
            parts = name.split('/')
            if root is None:
                root = parts[0]
            if parts[0] != root:
                raise ProvenanceError('archive has more than one top-level entry')
            rel = '/'.join(parts[1:])
            if not rel:
                continue
            rel = validate_repo_path(rel)
            if member.isdir():
                continue
            if rel in seen:
                raise ProvenanceError(f'duplicate archive path: {rel}')
            seen.add(rel)
            if len(seen) > MAX_TREE_ENTRIES:
                raise CapacityError('archive exceeds the entry cap')
            if member.issym():
                data = os.fsencode(member.linkname)
                mode = '120000'
                hash_path = links / str(len(items))
                hash_path.write_bytes(data)
            elif member.isfile():
                handle = tar.extractfile(member)
                if handle is None:
                    raise ProvenanceError('archive member has no content')
                data = handle.read(MAX_MEMBER_BYTES + 1)
                if len(data) > MAX_MEMBER_BYTES:
                    raise CapacityError('archive member exceeds the member cap')
                mode = '100755' if member.mode & 0o111 else '100644'
                hash_path = work / rel
                hash_path.parent.mkdir(parents=True, exist_ok=True)
                hash_path.write_bytes(data)
            else:
                raise ProvenanceError('unsupported archive entry type')
            total += len(data)
            if total > MAX_DECODED_BYTES:
                raise CapacityError('archive exceeds the decoded byte cap')
            if '\n' in rel:
                raise ProvenanceError('archive path contains a line feed')
            items.append((rel, mode, hash_path))
    if root is None or not items:
        raise ProvenanceError('empty archive')
    paths = [os.fspath(item[2].absolute()) for item in items]
    payload = ('\n'.join(paths) + '\n').encode('utf-8', 'surrogateescape')
    proc = _git_raw(repo, 'hash-object', '-w', '--stdin-paths', input=payload, cwd=work)
    if proc.returncode:
        detail = proc.stderr.decode('utf-8', 'replace')[:1000]
        raise ProvenanceError('git hash-object failed for the archive: ' + detail)
    hashes = proc.stdout.decode('ascii', 'replace').splitlines()
    if len(hashes) != len(items):
        raise ProvenanceError('git hash-object returned the wrong number of objects')
    entries = {}
    for (rel, mode, _), blob in zip(items, hashes):
        if not HEX_TREE_RE.match(blob):
            raise ProvenanceError('git hash-object returned an invalid object id')
        entries[rel] = (mode, blob)
    return entries


def tree_from_entries(repo: Path, entries: dict) -> str:
    _git(repo, 'read-tree', '--empty')
    index = bytearray()
    for path in sorted(entries):
        mode, blob = entries[path]
        index.extend(mode.encode() + b' ' + blob.encode() + b'\t' + os.fsencode(path) + b'\0')
    _git(repo, 'update-index', '-z', '--index-info', input=bytes(index))
    tree = _git(repo, 'write-tree').stdout.decode().strip()
    if not HEX_TREE_RE.match(tree):
        raise ProvenanceError('git write-tree returned an invalid tree id')
    return tree


def expected_tree_entries(tree_json: dict) -> dict:
    if tree_json.get('truncated'):
        raise CapacityError('GitHub recursive tree is truncated')
    entries = {}
    for item in tree_json.get('tree', []):
        kind = item.get('type')
        path = item.get('path')
        if kind == 'tree':
            continue
        if kind != 'blob':
            raise ProvenanceError('tree contains a gitlink or unsupported object')
        mode = item.get('mode')
        if mode not in ('100644', '100755', '120000'):
            raise ProvenanceError('tree contains an unsupported file mode')
        entries[validate_repo_path(path)] = {
            'mode': mode,
            'sha': item['sha'],
            'size': item.get('size'),
        }
    return entries


# ---------------------------------------------------------------- git and replay

def _git_env(home: Path) -> dict:
    env = os.environ.copy()
    env.update({
        'HOME': str(home),
        'GIT_CONFIG_NOSYSTEM': '1',
        'GIT_CONFIG_GLOBAL': '/dev/null',
        'GIT_TERMINAL_PROMPT': '0',
        'GIT_ASKPASS': '/bin/true',
        'GIT_AUTHOR_NAME': 'CollisionGuard',
        'GIT_AUTHOR_EMAIL': 'collisionguard@example.invalid',
        'GIT_COMMITTER_NAME': 'CollisionGuard',
        'GIT_COMMITTER_EMAIL': 'collisionguard@example.invalid',
        'LC_ALL': 'C',
        'TZ': 'UTC',
    })
    return env


def _git_raw(repo: Path, *args, input: bytes | None = None, cwd: Path | None = None,
             timeout: int = 600) -> subprocess.CompletedProcess:
    repo = Path(repo).resolve()
    cwd = Path(cwd).resolve() if cwd is not None else None
    return subprocess.run(
        ['git', '-C', str(repo), '-c', 'core.hooksPath=/dev/null',
         '-c', 'user.name=CollisionGuard', '-c', 'user.email=collisionguard@example.invalid', *args],
        input=input, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=cwd,
        env=_git_env(repo.parent), timeout=timeout)


def _git(repo: Path, *args, input: bytes | None = None, ok=(0,), timeout: int = 600):
    proc = _git_raw(repo, *args, input=input, timeout=timeout)
    if proc.returncode not in ok:
        raise HarvestError(f'git {args[0]} exit {proc.returncode}: '
                           + proc.stderr.decode('utf-8', 'replace')[:1000])
    return proc


def check_git_version() -> str:
    proc = subprocess.run(['git', '--version'], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          env=_git_env(Path('/tmp')))
    version = proc.stdout.decode('utf-8', 'replace').strip()
    if version != GIT_VERSION:
        raise HarvestError(f'Git protocol requires {GIT_VERSION}; found {version}')
    return version


def init_repo(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    empty = path / 'empty-template'
    empty.mkdir(exist_ok=True)
    _git(path, 'init', '-q', '--template=' + str(empty))


def apply_patch(repo: Path, base_tree: str, base_commit: str, patch: bytes) -> dict:
    used = patch
    normalized = False
    _git(repo, 'read-tree', base_tree)
    check = _git(repo, 'apply', '--cached', '--check', '--binary', '-', input=used, ok=(0, 1, 128))
    if check.returncode != 0 and not used.endswith(b'\n'):
        candidate = used + b'\n'
        retry = _git(repo, 'apply', '--cached', '--check', '--binary', '-', input=candidate,
                     ok=(0, 1, 128))
        if retry.returncode == 0:
            used = candidate
            normalized = True
            check = retry
    if check.returncode != 0:
        raise PatchNotApplicable('patch does not apply to the verified base tree',
                                 exit_code=check.returncode,
                                 stderr=check.stderr.decode('utf-8', 'replace')[:2000],
                                 patch_sha256=sha256_bytes(patch))
    applied = _git(repo, 'apply', '--cached', '--binary', '-', input=used, ok=(0, 1, 128))
    if applied.returncode != 0:
        raise PatchNotApplicable('patch failed after a successful check',
                                 exit_code=applied.returncode,
                                 stderr=applied.stderr.decode('utf-8', 'replace')[:2000],
                                 patch_sha256=sha256_bytes(patch))
    tree = _git(repo, 'write-tree').stdout.decode().strip()
    head = _git(repo, 'commit-tree', tree, '-p', base_commit, input=b'agent patch\n').stdout.decode().strip()
    return {'tree': tree, 'head': head, 'normalized_final_newline': normalized,
            'applied_sha256': sha256_bytes(used), 'applied_bytes': len(used)}


def parse_conflict_paths(text: str) -> list[str]:
    paths = set()
    for line in text.splitlines():
        match = CONFLICT_STAGE_RE.match(line) or CONFLICT_LINE_RE.match(line)
        if match:
            paths.add(match.group(1).strip())
    return sorted(paths)


def classify_merge(first: dict, second: dict) -> dict:
    identical = (first['exit'] == second['exit'] and first['stdout'] == second['stdout']
                 and first['stderr'] == second['stderr'])
    result = {'repeat_identical': identical, 'exit_codes': [first['exit'], second['exit']],
              'stdout_sha256': sha256_bytes(first['stdout']),
              'stdout_bytes': len(first['stdout']),
              'stderr_sha256': sha256_bytes(first['stderr']),
              'stdout_first_line_sha256': sha256_bytes(first['stdout'].split(b'\n', 1)[0])}
    if not identical:
        result.update({'status': 'unrepeatable', 'label': None})
        return result
    text = first['stdout'].decode('utf-8', 'surrogateescape')
    first_line = text.split('\n', 1)[0]
    if first['exit'] == 0 and HEX_TREE_RE.match(first_line):
        result.update({'status': 'complete', 'label': 'clean', 'conflict_paths': []})
    elif first['exit'] == 1 and first_line and HEX_TREE_RE.match(first_line):
        paths = parse_conflict_paths(text)
        result.update({'status': 'complete', 'label': 'conflict', 'conflict_paths': paths})
    else:
        result.update({'status': 'unavailable', 'label': None, 'reason': 'merge_tree_exit'})
    return result


def merge_heads(repo: Path, heads: list[str]) -> dict:
    merges = []
    for _ in range(2):
        proc = _git_raw(repo, 'merge-tree', '--write-tree', heads[0], heads[1], timeout=300)
        merges.append({'exit': proc.returncode, 'stdout': proc.stdout, 'stderr': proc.stderr})
    return classify_merge(merges[0], merges[1])


def replay_pair(pair: dict, rows: dict, private: Path, resource_deadline: float | None = None) -> dict:
    started = time.monotonic()
    pair_dir = private / 'work' / pair['pair_id']
    pair_dir.mkdir(parents=True, exist_ok=True)
    result = {
        'schema': 'swe-rebench-external-pairs-replay-v1',
        'pair_id': pair['pair_id'],
        'repo': pair['repo'],
        'base_commit': pair['base_commit'],
        'instances': pair['instances'],
        'stratum': pair['stratum'],
        'selection_pair_sha256': pair['pair_sha256'],
        'started_at': now(),
    }
    try:
        if not pair.get('preflight') or pair['preflight'].get('status') != 'ok':
            raise ProvenanceError('selection has no successful GitHub preflight')
        expected_tree = pair['preflight']['base_tree']
        commit, commit_response_sha = gh_commit(pair['repo'], pair['base_commit'])
        if commit.get('sha') != pair['base_commit']:
            raise ProvenanceError('GitHub commit response names a different revision')
        actual_tree = (commit.get('tree') or {}).get('sha')
        if actual_tree != expected_tree:
            raise ProvenanceError('base tree differs from the frozen preflight tree')
        result['provenance'] = {
            'commit_api': f'repos/{pair["repo"]}/git/commits/{pair["base_commit"]}',
            'commit_response_sha256': commit_response_sha,
            'base_tree': actual_tree,
        }
        archive_dir = private / 'archives'
        archive_dir.mkdir(parents=True, exist_ok=True)
        slug = pair['repo'].replace('/', '__') + '-' + pair['base_commit']
        archive = archive_dir / (slug + '.tar.gz')
        sidecar = archive_dir / (slug + '.json')
        if archive.exists():
            if not sidecar.exists():
                raise ProvenanceError('retained archive has no sidecar')
            info = read_json(sidecar)
            if info.get('sha256') != sha256_file(archive) or info.get('bytes') != archive.stat().st_size:
                raise ProvenanceError('retained archive does not match its sidecar')
        else:
            info = gh_download(f'repos/{pair["repo"]}/tarball/{pair["base_commit"]}',
                               archive, MAX_ARCHIVE_BYTES)
            info.update({'repo': pair['repo'], 'base_commit': pair['base_commit']})
            atomic_write(sidecar, pretty_json(info))
        result['provenance'].update({'archive': info, 'archive_path': str(archive)})

        pair_repo = pair_dir / 'git'
        init_repo(pair_repo)
        work = pair_dir / 'work'
        entries = build_archive_entries(archive, pair_repo, work)
        initial_tree = tree_from_entries(pair_repo, entries)
        supplemented = []
        if initial_tree != expected_tree:
            tree_json, tree_response_sha = gh_tree(pair['repo'], expected_tree)
            expected = expected_tree_entries(tree_json)
            extra = sorted(set(entries) - set(expected))
            if extra:
                raise ProvenanceError('archive contains paths not present in the commit tree')
            missing = sorted(set(expected) - set(entries))
            changed = sorted(path for path in set(entries) & set(expected)
                             if entries[path] != (expected[path]['mode'], expected[path]['sha']))
            if len(missing) + len(changed) > MAX_REPAIR_FILES:
                raise CapacityError('tree mismatch needs more than the repair cap')
            for path in sorted(set(missing) | set(changed)):
                item = expected[path]
                data, response_sha = gh_blob(pair['repo'], item['sha'])
                if item.get('size') is not None and len(data) != item['size']:
                    raise ProvenanceError(f'supplemental blob size mismatch for {path}')
                entries[path] = (item['mode'], item['sha'])
                supplemented.append({'path': path, 'mode': item['mode'], 'bytes': len(data),
                                     'git_blob': item['sha'], 'response_sha256': response_sha})
            result['provenance']['tree_response_sha256'] = tree_response_sha
            initial_tree = tree_from_entries(pair_repo, entries)
        if initial_tree != expected_tree:
            raise ProvenanceError('rebuilt tree does not match the GitHub commit tree')
        shutil.rmtree(work, ignore_errors=True)
        base_commit = _git(pair_repo, 'commit-tree', expected_tree, input=b'verified base\n').stdout.decode().strip()
        result['provenance'].update({
            'initial_tree': initial_tree,
            'tree_verified': True,
            'supplemented': supplemented,
            'supplemented_count': len(supplemented),
        })

        patch_records = []
        heads = []
        for instance, evidence in zip(pair['instances'], pair['tasks']):
            row = rows[instance]
            if row['repo'] != pair['repo'] or row['base_commit'] != pair['base_commit']:
                raise ProvenanceError(f'parquet row disagrees with selection for {instance}')
            for field in ('patch_sha256', 'patch_bytes', 'test_patch_sha256',
                          'test_patch_bytes', 'problem_statement_sha256'):
                if row[field] != evidence[field]:
                    raise ProvenanceError(f'parquet task evidence differs for {instance}')
            patch = (row['patch'] or '').encode('utf-8')
            if sha256_bytes(patch) != evidence['patch_sha256']:
                raise ProvenanceError(f'patch hash differs for {instance}')
            patch_dir = private / 'patches'
            patch_dir.mkdir(parents=True, exist_ok=True)
            patch_path = patch_dir / (sha256_bytes(patch) + '.patch')
            if not patch_path.exists():
                atomic_write(patch_path, patch)
            record = {'instance_id': instance, 'sha256': sha256_bytes(patch), 'bytes': len(patch),
                      'patch_path': str(patch_path), 'changed_paths': len(row['changed_paths'])}
            try:
                applied = apply_patch(pair_repo, expected_tree, base_commit, patch)
            except PatchNotApplicable as exc:
                record.update({'apply': 'failed', 'apply_exit': exc.exit_code,
                               'apply_stderr': exc.stderr,
                               'apply_stderr_sha256': sha256_bytes(exc.stderr.encode())})
                patch_records.append(record)
                result['patches'] = patch_records
                raise
            record.update({'apply': 'ok', 'applied_sha256': applied['applied_sha256'],
                           'applied_bytes': applied['applied_bytes'],
                           'normalized_final_newline': applied['normalized_final_newline'],
                           'applied_tree': applied['tree'], 'head': applied['head']})
            patch_records.append(record)
            heads.append(applied['head'])
        result['patches'] = patch_records

        merged = merge_heads(pair_repo, heads)
        result['merge'] = merged
        result['status'] = merged['status']
        result['label'] = merged.get('label')
        result['conflict_paths'] = merged.pop('conflict_paths', [])
        result['storage'] = {
            'archive_bytes': info['bytes'],
            'patch_bytes': sum(record['bytes'] for record in patch_records),
        }
    except CapacityError as exc:
        result.update({'status': 'capacity', 'label': None, 'error': str(exc)})
    except ProvenanceError as exc:
        result.update({'status': 'provenance_error', 'label': None, 'error': str(exc)})
    except PatchNotApplicable as exc:
        result.update({'status': 'patch_not_applicable', 'label': None, 'error': str(exc),
                       'patch_sha256': exc.patch_sha256, 'patch_exit': exc.exit_code,
                       'patch_stderr': exc.stderr})
    except GitHubNotFound as exc:
        result.update({'status': 'unavailable', 'label': None, 'error': str(exc),
                       'error_kind': 'GitHubNotFound'})
    except GitHubError as exc:
        result.update({'status': 'error', 'label': None, 'error': str(exc),
                       'error_kind': 'GitHubError'})
    except Exception as exc:  # keep the pilot running; the failure stays in the denominator
        result.update({'status': 'error', 'label': None,
                       'error': f'{type(exc).__name__}: {exc}'[:2000],
                       'error_kind': type(exc).__name__})
    finally:
        shutil.rmtree(pair_dir, ignore_errors=True)
        result['duration_s'] = round(time.monotonic() - started, 3)
        result['finished_at'] = now()
        if resource_deadline is not None and time.monotonic() > resource_deadline:
            result.setdefault('notes', []).append('pair finished after the soft deadline')
    return result


# ---------------------------------------------------------------- selection

def preflight_pair(pair: dict) -> dict:
    try:
        meta, _ = gh_repo_meta(pair['repo'])
    except GitHubNotFound:
        return {'status': 'excluded', 'reason': 'repository_not_found'}
    if meta.get('private'):
        return {'status': 'excluded', 'reason': 'private_repository'}
    size = meta.get('size')
    if not isinstance(size, int):
        return {'status': 'excluded', 'reason': 'repository_size_unknown'}
    if size > MAX_REPO_KB:
        return {'status': 'excluded', 'reason': 'repository_too_large', 'repo_size_kb': size}
    try:
        commit, response_sha = gh_commit(pair['repo'], pair['base_commit'])
    except GitHubNotFound:
        return {'status': 'excluded', 'reason': 'base_commit_not_found',
                'repo_size_kb': size}
    tree = (commit.get('tree') or {}).get('sha')
    if commit.get('sha') != pair['base_commit'] or not tree:
        return {'status': 'excluded', 'reason': 'commit_response_mismatch',
                'repo_size_kb': size}
    return {'status': 'ok', 'repo_size_kb': size, 'base_tree': tree,
            'commit_api_sha256': response_sha}


def select_pilot(pool: dict, per_stratum: int = 10, preflight=None) -> dict:
    pairs = [pair for pair in pool['pairs'] if not pair['excluded_natural_cohort']]
    repo_pair_counts = collections.Counter(pair['repo'] for pair in pairs)
    eligible = [pair for pair in pairs
                if repo_pair_counts[pair['repo']] == 1 and pair['license_complete']]
    chosen = []
    skipped = []
    for stratum in ('overlap', 'disjoint'):
        candidates = sorted((pair for pair in eligible if pair['stratum'] == stratum),
                            key=lambda pair: pair['pair_sha256'])
        stratum_chosen = 0
        used_repos = {pair['repo'] for pair in chosen}
        for pair in candidates:
            if pair['repo'] in used_repos:
                continue
            decision = None
            if preflight is not None:
                decision = preflight(pair)
                if decision.get('status') != 'ok':
                    skipped.append({'pair_id': pair['pair_id'], 'repo': pair['repo'],
                                    'stratum': stratum, **decision})
                    continue
            record = dict(pair)
            record['selection_order'] = len(chosen) + 1
            record['preflight'] = decision
            chosen.append(record)
            used_repos.add(pair['repo'])
            stratum_chosen += 1
            if stratum_chosen >= per_stratum:
                break
        if stratum_chosen < per_stratum:
            raise HarvestError(f'only {stratum_chosen} eligible {stratum} pairs; '
                               f'{per_stratum} requested')
    if not MIN_PILOT_PAIRS <= len(chosen) <= MAX_PILOT_PAIRS:
        raise HarvestError(f'pilot size {len(chosen)} is outside {MIN_PILOT_PAIRS}-{MAX_PILOT_PAIRS}')
    pilot_repos = {pair['repo'] for pair in chosen}
    selected_ids = {pair['pair_id'] for pair in chosen}
    holdout = []
    validation = []
    for pair in pairs:
        if pair['repo'] in pilot_repos:
            if pair['pair_id'] not in selected_ids:
                holdout.append(pair['pair_id'])
        else:
            validation.append(pair['pair_id'])
    counts = collections.Counter(pair['stratum'] for pair in chosen)
    selection = {
        'schema': 'swe-rebench-external-pairs-selection-v1',
        'frozen_at': now(),
        'seed': SEED,
        'labels_consulted': False,
        'source': pool['source'],
        'pool_sha256': pool['pool_sha256'],
        'pool_counts': pool['counts'],
        'rule': {
            'pair': 'unordered pairs of distinct tasks with the same exact repository and base',
            'exclusion': 'natural-cohort repositories excluded by case-folded exact repository key',
            'pilot_repositories': 'repositories with exactly one pair in the pool',
            'license': 'both task rows must carry a license_name for pilot selection',
            'strata': 'shared changed path count from the pinned patch, used only as a diagnostic',
            'split': 'repository-level; every pair from a pilot repository is held out of validation',
        },
        'limits': {
            'max_repo_kb': MAX_REPO_KB,
            'max_archive_bytes': MAX_ARCHIVE_BYTES,
            'max_member_bytes': MAX_MEMBER_BYTES,
            'max_decoded_bytes': MAX_DECODED_BYTES,
            'max_tree_entries': MAX_TREE_ENTRIES,
            'max_repair_files': MAX_REPAIR_FILES,
        },
        'pilot_selected': chosen,
        'pilot_selected_count': len(chosen),
        'pilot_strata': dict(counts),
        'pilot_repositories': sorted(pilot_repos),
        'pilot_repo_holdout_pairs': holdout,
        'validation_pairs': validation,
        'validation_pairs_count': len(validation),
        'validation_repositories_count': len({pair['repo'] for pair in pairs
                                              if pair['repo'] not in pilot_repos}),
        'excluded_natural_cohort': [pair['pair_id'] for pair in pool['pairs']
                                    if pair['excluded_natural_cohort']],
        'preflight': {'performed': preflight is not None, 'skipped': skipped},
    }
    return selection


def freeze_selection(selection: dict, path: Path) -> dict:
    ensure_private_dir(path.parent)
    if path.exists():
        old = read_json(path)
        if canonical_json(old) != canonical_json(selection):
            raise ImmutableSelectionError('frozen selection would change')
        return old
    atomic_write(path, pretty_json(selection))
    return selection


def public_selection_summary(selection: dict) -> dict:
    return {
        'schema': 'swe-rebench-external-pairs-selection-summary-v1',
        'generated_at': now(),
        'selection_sha256': sha256_bytes(canonical_json(selection)),
        'seed': selection['seed'],
        'frozen_at': selection['frozen_at'],
        'labels_consulted_for_selection': False,
        'source': selection['source'],
        'pool': selection['pool_counts'],
        'pilot': {
            'selected_pairs': selection['pilot_selected_count'],
            'strata': selection['pilot_strata'],
            'repositories': len(selection['pilot_repositories']),
            'repo_holdout_pairs': len(selection['pilot_repo_holdout_pairs']),
            'preflight_skipped': len(selection['preflight']['skipped']),
        },
        'validation': {
            'pairs': selection['validation_pairs_count'],
            'repositories': selection['validation_repositories_count'],
            'labels_read': False,
        },
        'limits': selection['limits'],
    }


# ---------------------------------------------------------------- replay driver

def load_selected_rows(parquet_dir: Path, instance_ids: list[str]) -> dict:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise HarvestError('pyarrow is required to read the pinned parquet files') from exc
    rows = {}
    columns = ['instance_id', 'repo', 'base_commit', 'patch', 'test_patch',
               'problem_statement', 'created_at', 'license_name']
    for name in PARQUET_FILES:
        table = pq.read_table(parquet_dir / name, columns=columns,
                              filters=[('instance_id', 'in', sorted(instance_ids))])
        data = table.to_pydict()
        for idx, instance in enumerate(data['instance_id']):
            rows[instance] = {
                'instance_id': instance,
                'repo': data['repo'][idx],
                'base_commit': data['base_commit'][idx],
                'created_at': data['created_at'][idx],
                'license_name': data['license_name'][idx],
                'patch': data['patch'][idx],
                'test_patch': data['test_patch'][idx],
                'problem_statement': data['problem_statement'][idx],
                'patch_sha256': sha256_bytes((data['patch'][idx] or '').encode('utf-8')),
                'patch_bytes': len((data['patch'][idx] or '').encode('utf-8')),
                'test_patch_sha256': sha256_bytes((data['test_patch'][idx] or '').encode('utf-8')),
                'test_patch_bytes': len((data['test_patch'][idx] or '').encode('utf-8')),
                'problem_statement_sha256': sha256_bytes(
                    (data['problem_statement'][idx] or '').encode('utf-8')),
                'changed_paths': extract_changed_paths(data['patch'][idx] or ''),
            }
    missing = sorted(set(instance_ids) - set(rows))
    if missing:
        raise IntegrityError(f'selected rows are missing from the pinned parquet: {missing[:5]}')
    return rows


def resource_snapshot() -> dict:
    values = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        key, value = line.split(':', 1)
        values[key] = int(value.strip().split()[0]) * 1024
    return {'mem_available_bytes': values.get('MemAvailable', 0),
            'swap_free_bytes': values.get('SwapFree', 0)}


def check_resources(min_available=512 * MIB, min_swap=128 * MIB) -> dict:
    snapshot = resource_snapshot()
    if snapshot['mem_available_bytes'] < min_available:
        raise HarvestError('memory available is below the replay floor')
    if snapshot['swap_free_bytes'] < min_swap:
        raise HarvestError('free swap is below the replay floor')
    return snapshot


def append_job_log(path: Path, record: dict) -> None:
    ensure_private_dir(path.parent)
    line = canonical_json(record) + b'\n'
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        os.write(fd, line)
        os.fsync(fd)
    finally:
        os.close(fd)


def compare_replay_results(first: dict, second: dict) -> dict:
    def applied_trees(result):
        return [patch.get('applied_tree') for patch in result.get('patches', [])]

    return {
        'status_match': first.get('status') == second.get('status'),
        'label_match': first.get('label') == second.get('label'),
        'base_tree_match': (first.get('provenance', {}).get('base_tree')
                            == second.get('provenance', {}).get('base_tree')),
        'applied_trees_match': applied_trees(first) == applied_trees(second),
        'merge_stdout_sha256_match': (first.get('merge', {}).get('stdout_sha256')
                                      == second.get('merge', {}).get('stdout_sha256')),
        'repeat_identical': second.get('merge', {}).get('repeat_identical'),
        'status': second.get('status'),
        'label': second.get('label'),
    }


def summarize(selection: dict, private: Path) -> dict:
    selected = selection['pilot_selected']
    results = []
    for pair in selected:
        path = private / 'replay' / (pair['pair_id'] + '.json')
        if path.is_file():
            results.append(read_json(path))
    labels = collections.Counter()
    statuses = collections.Counter()
    strata = collections.defaultdict(collections.Counter)
    selected_by_id = {pair['pair_id']: pair for pair in selected}
    for result in results:
        status = result.get('status', 'unknown')
        statuses[status] += 1
        pair = selected_by_id[result['pair_id']]
        strata[pair['stratum']]['pairs'] += 1
        if status == 'complete' and result.get('label') in ('clean', 'conflict'):
            labels[result['label']] += 1
            strata[pair['stratum']][result['label']] += 1
        else:
            strata[pair['stratum']][status] += 1
    not_attempted = len(selected) - len(results)
    if not_attempted:
        statuses['not_attempted'] = not_attempted
    archive_bytes = sum(result.get('storage', {}).get('archive_bytes', 0) for result in results)
    patch_bytes = sum(result.get('storage', {}).get('patch_bytes', 0) for result in results)
    archive_count = len({result.get('provenance', {}).get('archive', {}).get('sha256')
                         for result in results
                         if result.get('provenance', {}).get('archive', {}).get('sha256')})
    patch_count = len({patch.get('sha256') for result in results
                       for patch in result.get('patches', []) if patch.get('sha256')})
    runtime = sum(result.get('duration_s', 0) for result in results)
    reproducibility = None
    reproducibility_path = private / 'reproducibility.json'
    if reproducibility_path.is_file():
        repro = read_json(reproducibility_path)
        reproducibility = {
            'pairs_compared': repro.get('pairs_compared'),
            'exact_matches': repro.get('exact_matches'),
            'runtime_seconds': repro.get('runtime_seconds'),
            'matches_selection_sha256': repro.get('selection_sha256')
            == sha256_bytes(canonical_json(selection)),
            'file_sha256': sha256_file(reproducibility_path),
        }
    return {
        'schema': 'swe-rebench-external-pairs-replay-summary-v1',
        'generated_at': now(),
        'selection_sha256': sha256_bytes(canonical_json(selection)),
        'source': selection['source'],
        'selection': {
            'seed': selection['seed'],
            'frozen_at': selection['frozen_at'],
            'selected_pairs': len(selected),
            'strata': dict(selection['pilot_strata']),
            'pilot_repositories': len(selection['pilot_repositories']),
            'pilot_repo_holdout_pairs': len(selection['pilot_repo_holdout_pairs']),
            'validation_pairs': selection['validation_pairs_count'],
            'validation_repositories': selection['validation_repositories_count'],
            'labels_used_for_selection': False,
            'validation_labels_read': False,
        },
        'pool': selection['pool_counts'],
        'replay': {
            'git_version_required': GIT_VERSION,
            'attempted_pairs': len(results),
            'labels': {'clean': labels['clean'], 'conflict': labels['conflict']},
            'statuses': dict(statuses),
            'by_stratum': {key: dict(value) for key, value in sorted(strata.items())},
            'repeat_identical_merges': sum(1 for result in results
                                           if result.get('merge', {}).get('repeat_identical')),
            'tree_verified_pairs': sum(1 for result in results
                                       if result.get('provenance', {}).get('tree_verified')),
            'runtime_seconds': round(runtime, 3),
            'storage_bytes': {'archives': archive_bytes, 'patches': patch_bytes},
            'retained_archive_files': archive_count,
            'retained_patch_files': patch_count,
            'reproducibility': reproducibility,
        },
        'limits': selection['limits'],
        'no_raw_text_or_patches': True,
        'limitations': [
            'The pilot tests replay plumbing on a small mixed-overlap sample; it does not estimate a conflict rate.',
            'Issue statements are not agent prompts, and the patches are pull-request patches.',
            'A shared base commit does not prove the two tasks were dispatched concurrently.',
            'The validation remainder is unlabeled and must not be used for tuning.',
            'Path overlap strata are diagnostic and are not model inputs or labels.',
        ],
    }


def write_public_summaries(selection: dict, private: Path) -> dict:
    PUBLIC.mkdir(parents=True, exist_ok=True)
    selection_summary = public_selection_summary(selection)
    atomic_write(PUBLIC / 'selection-summary.json', pretty_json(selection_summary), 0o644)
    summary = summarize(selection, private)
    atomic_write(PUBLIC / 'summary.json', pretty_json(summary), 0o644)
    return summary


def cmd_build_pool(args) -> int:
    parquet_dir = Path(args.parquet_dir)
    pin = verify_pin(parquet_dir)
    tasks = load_parquet_tasks(parquet_dir)
    catalog = load_catalog(Path(args.catalog))
    _, natural_ci = load_natural_repos(Path(args.natural))
    pool = build_pool(tasks, catalog, natural_ci, pin)
    retained = write_pool(pool, PRIVATE / 'pool.json')
    print(json.dumps({'pool_sha256': retained['pool_sha256'],
                      'counts': retained['counts']}, indent=2, sort_keys=True))
    return 0


def cmd_select(args) -> int:
    selection_path = PRIVATE / 'selection.json'
    if selection_path.exists():
        selection = read_json(selection_path)
        write_public_summaries(selection, PRIVATE)
        print(json.dumps({'selection': str(selection_path),
                          'selection_sha256': sha256_bytes(canonical_json(selection)),
                          'already_frozen': True}, indent=2))
        return 0
    pool = read_json(PRIVATE / 'pool.json')
    preflight = None if args.no_preflight else preflight_pair
    selection = select_pilot(pool, per_stratum=args.per_stratum, preflight=preflight)
    freeze_selection(selection, selection_path)
    write_public_summaries(selection, PRIVATE)
    print(json.dumps({'selection': str(selection_path),
                      'selection_sha256': sha256_bytes(canonical_json(selection)),
                      'pilot_selected': selection['pilot_selected_count'],
                      'strata': selection['pilot_strata'],
                      'validation_pairs': selection['validation_pairs_count'],
                      'preflight_skipped': len(selection['preflight']['skipped'])}, indent=2))
    return 0


def cmd_replay(args) -> int:
    selection_path = PRIVATE / 'selection.json'
    if not selection_path.exists():
        raise HarvestError('freeze a selection before replay')
    selection = read_json(selection_path)
    if selection.get('labels_consulted') is not False:
        raise IntegrityError('selection was not frozen independently of labels')
    check_git_version()
    check_gh_auth()
    resources = check_resources()
    selected = selection['pilot_selected']
    instance_ids = [instance for pair in selected for instance in pair['instances']]
    rows = load_selected_rows(Path(args.parquet_dir), instance_ids)
    ensure_private_dir(PRIVATE)
    lock_path = PRIVATE / 'replay.lock'
    lock_fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        os.close(lock_fd)
        raise HarvestError('another replay holds the private lock') from exc
    os.ftruncate(lock_fd, 0)
    os.write(lock_fd, f'{os.getpid()}\n'.encode())
    os.fsync(lock_fd)

    started = time.monotonic()
    deadline = started + args.deadline_seconds
    checkpoint_path = PRIVATE / 'replay-checkpoint.json'
    if checkpoint_path.exists():
        checkpoint = read_json(checkpoint_path)
        if checkpoint.get('selection_sha256') != sha256_bytes(canonical_json(selection)):
            raise IntegrityError('checkpoint belongs to a different selection')
    else:
        checkpoint = {'schema': 'swe-rebench-external-pairs-checkpoint-v1',
                      'selection_sha256': sha256_bytes(canonical_json(selection)),
                      'started_at': now(), 'completed': []}
    completed = set(checkpoint['completed'])
    job = {
        'owner': 'implementation-subagent',
        'purpose': 'bounded external SWE-rebench same-base pair replay pilot',
        'pid': os.getpid(),
        'start': now(),
        'deadline': (dt.datetime.now(dt.timezone.utc)
                     + dt.timedelta(seconds=args.deadline_seconds)).isoformat(timespec='seconds'),
        'deadline_seconds': args.deadline_seconds,
        'checkpoint': str(checkpoint_path),
        'safe_stop': f'kill -TERM {os.getpid()}; the checkpoint and completed pair files survive',
        'git_version': GIT_VERSION,
        'selection_sha256': sha256_bytes(canonical_json(selection)),
        'resources': resources,
    }
    atomic_write(PRIVATE / 'job.json', pretty_json(job))
    append_job_log(PRIVATE / 'jobs.jsonl', {'event': 'start', **job})
    consecutive_infrastructure_errors = 0
    stopped = 'completed'
    try:
        for index, pair in enumerate(selected, 1):
            if pair['pair_id'] in completed:
                continue
            if time.monotonic() > deadline:
                stopped = 'deadline_reached'
                break
            try:
                result = replay_pair(pair, rows, PRIVATE, deadline)
            except Exception as exc:
                result = {'schema': 'swe-rebench-external-pairs-replay-v1',
                          'pair_id': pair['pair_id'], 'repo': pair['repo'],
                          'base_commit': pair['base_commit'], 'instances': pair['instances'],
                          'stratum': pair['stratum'], 'status': 'error', 'label': None,
                          'error': f'{type(exc).__name__}: {exc}'[:2000],
                          'error_kind': type(exc).__name__, 'started_at': now(),
                          'finished_at': now(), 'duration_s': 0}
            replay_path = PRIVATE / 'replay' / (pair['pair_id'] + '.json')
            atomic_write(replay_path, pretty_json(result))
            completed.add(pair['pair_id'])
            checkpoint.update({'completed': sorted(completed), 'updated_at': now()})
            atomic_write(checkpoint_path, pretty_json(checkpoint))
            append_job_log(PRIVATE / 'jobs.jsonl', {
                'event': 'pair', 'pair_id': pair['pair_id'], 'index': index,
                'status': result.get('status'), 'label': result.get('label'),
                'duration_s': result.get('duration_s'),
            })
            write_public_summaries(selection, PRIVATE)
            if result.get('status') in ('error', 'unavailable'):
                consecutive_infrastructure_errors += 1
                if consecutive_infrastructure_errors >= 3:
                    stopped = 'infrastructure_errors'
                    break
            else:
                consecutive_infrastructure_errors = 0
    finally:
        checkpoint.update({'finished_at': now(), 'stopped': stopped,
                           'completed_count': len(completed)})
        atomic_write(checkpoint_path, pretty_json(checkpoint))
        summary = write_public_summaries(selection, PRIVATE)
        append_job_log(PRIVATE / 'jobs.jsonl', {
            'event': 'end', 'pid': os.getpid(), 'stopped': stopped,
            'completed_count': len(completed), 'runtime_seconds': round(time.monotonic() - started, 3),
            'labels': summary['replay']['labels'], 'statuses': summary['replay']['statuses'],
        })
        os.close(lock_fd)
    print(json.dumps({'stopped': stopped, 'completed': len(completed),
                      'labels': summary['replay']['labels'],
                      'statuses': summary['replay']['statuses'],
                      'runtime_seconds': summary['replay']['runtime_seconds']}, indent=2))
    return 0 if summary['replay']['attempted_pairs'] else 1


def cmd_verify(args) -> int:
    selection_path = PRIVATE / 'selection.json'
    if not selection_path.exists():
        raise HarvestError('freeze and replay a selection before verification')
    selection = read_json(selection_path)
    check_git_version()
    check_gh_auth()
    check_resources()
    selected = selection['pilot_selected']
    rows = load_selected_rows(Path(args.parquet_dir),
                              [instance for pair in selected for instance in pair['instances']])
    ensure_private_dir(PRIVATE)
    lock_path = PRIVATE / 'replay.lock'
    lock_fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        os.close(lock_fd)
        raise HarvestError('another replay or verification holds the private lock') from exc
    os.ftruncate(lock_fd, 0)
    os.write(lock_fd, f'{os.getpid()}\n'.encode())
    os.fsync(lock_fd)
    temp = Path(tempfile.mkdtemp(prefix='verify-', dir=PRIVATE))
    started = time.monotonic()
    deadline = started + args.deadline_seconds
    try:
        (temp / 'archives').mkdir()
        for path in (PRIVATE / 'archives').glob('*'):
            if path.is_file():
                shutil.copy2(path, temp / 'archives' / path.name)
        records = []
        for pair in selected:
            first_path = PRIVATE / 'replay' / (pair['pair_id'] + '.json')
            if not first_path.is_file():
                raise HarvestError(f'missing first replay result for {pair["pair_id"]}')
            first = read_json(first_path)
            second = replay_pair(pair, rows, temp, deadline)
            record = {'pair_id': pair['pair_id'], **compare_replay_results(first, second)}
            records.append(record)
        exact = sum(1 for record in records
                    if all(record[key] for key in ('status_match', 'label_match',
                                                   'base_tree_match', 'applied_trees_match',
                                                   'merge_stdout_sha256_match')))
        summary = {
            'schema': 'swe-rebench-external-pairs-reproducibility-v1',
            'generated_at': now(),
            'selection_sha256': sha256_bytes(canonical_json(selection)),
            'pairs_compared': len(records),
            'exact_matches': exact,
            'runtime_seconds': round(time.monotonic() - started, 3),
            'records': records,
        }
        atomic_write(PRIVATE / 'reproducibility.json', pretty_json(summary))
        write_public_summaries(selection, PRIVATE)
        print(json.dumps({key: value for key, value in summary.items() if key != 'records'},
                         indent=2, sort_keys=True))
        return 0 if exact == len(records) else 1
    finally:
        shutil.rmtree(temp, ignore_errors=True)
        os.close(lock_fd)


def cmd_summarize(_args) -> int:
    selection = read_json(PRIVATE / 'selection.json')
    summary = write_public_summaries(selection, PRIVATE)
    print(json.dumps(summary['replay'], indent=2, sort_keys=True))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    build = sub.add_parser('build-pool', help='build the pinned same-base pair pool')
    build.add_argument('--parquet-dir', default=str(DEFAULT_PARQUET))
    build.add_argument('--catalog', default=str(CATALOG))
    build.add_argument('--natural', default=str(NATURAL))
    build.set_defaults(func=cmd_build_pool)
    select = sub.add_parser('select', help='freeze the mixed-overlap pilot')
    select.add_argument('--per-stratum', type=int, default=10)
    select.add_argument('--no-preflight', action='store_true',
                        help='skip GitHub provenance checks (tests only)')
    select.set_defaults(func=cmd_select)
    replay = sub.add_parser('replay', help='replay the frozen pilot')
    replay.add_argument('--parquet-dir', default=str(DEFAULT_PARQUET))
    replay.add_argument('--deadline-seconds', type=int, default=3600)
    replay.set_defaults(func=cmd_replay)
    verify = sub.add_parser('verify', help='replay again and compare with retained results')
    verify.add_argument('--parquet-dir', default=str(DEFAULT_PARQUET))
    verify.add_argument('--deadline-seconds', type=int, default=1800)
    verify.set_defaults(func=cmd_verify)
    summarize_cmd = sub.add_parser('summarize', help='rebuild the public aggregate')
    summarize_cmd.set_defaults(func=cmd_summarize)
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except HarvestError as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
