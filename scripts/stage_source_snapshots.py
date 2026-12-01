#!/usr/bin/env python3
"""Stage exact first-parent anchor snapshots for the offline source reader.

Only authenticated read requests are made to GitHub. Repository archives and
the manifest stay in the caller's private cache. The public summary contains
counts and measured resource totals only.
"""

import argparse
import hashlib
import json
import os
import re
import selectors
import signal
import subprocess
import tarfile
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import source_snapshot_experiment as reader
import sol_history_pilot as history


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TABLE = ROOT / "data/private/research/natural-cohort-2026-11/table.json"
SCHEMA = reader.SCHEMA
HISTORY_SCHEMA = history.COLLECTOR_SCHEMA
CUT_BASIS = history.CUT_BASIS
REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
OID_RE = re.compile(r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")
MAX_JSON_BYTES = 8 * 1024 * 1024
MAX_ARCHIVE_BYTES = 24 * 1024 * 1024
MAX_ARCHIVE_SECONDS = 45
MAX_FILES = reader.MAX_FILES
MAX_TOTAL_BYTES = reader.MAX_TOTAL_BYTES
MAX_FILE_BYTES = reader.MAX_FILE_BYTES
STAGING_POLICY_VERSION = "source-staging-verify-omit-oversized-v2"
HASH_CHUNK_BYTES = 64 * 1024


class StageError(ValueError):
    """Source or provenance evidence failed validation."""


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def digest_payload(value):
    body = {key: item for key, item in value.items() if key != "payload_sha256"}
    return hashlib.sha256(canonical_json(body)).hexdigest()


def atomic_json(path, value, mode=0o600):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    document = dict(value)
    document["payload_sha256"] = digest_payload(document)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp",
                                        dir=path.parent)
    try:
        os.fchmod(descriptor, mode)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(canonical_json(document) + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def file_sha256(path):
    hasher = hashlib.sha256()
    size = 0
    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            size += len(block)
            if size > MAX_ARCHIVE_BYTES:
                raise StageError("cached archive exceeds compressed-size cap")
            hasher.update(block)
    return hasher.hexdigest(), size


def sha256_bounded(path, limit):
    hasher = hashlib.sha256()
    size = 0
    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            size += len(block)
            if size > limit:
                raise StageError("normalized snapshot exceeds its output-size cap")
            hasher.update(block)
    return hasher.hexdigest(), size


def _terminate(proc):
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


def _stream_gh(endpoint, destination, *, max_bytes, timeout):
    """Stream one `gh api` response with a hard byte and wall-time cap."""
    # Keep stderr off the pipe so a diagnostic cannot deadlock the capped reader.
    error_file = tempfile.TemporaryFile()
    proc = subprocess.Popen(
        ["gh", "api", endpoint], stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=error_file, start_new_session=True,
    )
    selector = selectors.DefaultSelector()
    selector.register(proc.stdout, selectors.EVENT_READ)
    started = time.monotonic()
    size = 0
    try:
        with Path(destination).open("xb") as output:
            while True:
                remaining = timeout - (time.monotonic() - started)
                if remaining <= 0:
                    raise TimeoutError(f"gh api exceeded {timeout}s")
                ready = selector.select(min(remaining, 0.5))
                if ready:
                    block = os.read(proc.stdout.fileno(), 65536)
                    if not block:
                        break
                    size += len(block)
                    if size > max_bytes:
                        raise StageError(f"gh api response exceeds {max_bytes} bytes")
                    output.write(block)
                elif proc.poll() is not None:
                    # Drain remaining pipe bytes before accepting process exit.
                    block = os.read(proc.stdout.fileno(), 65536)
                    if not block:
                        break
                    size += len(block)
                    if size > max_bytes:
                        raise StageError(f"gh api response exceeds {max_bytes} bytes")
                    output.write(block)
            output.flush()
            os.fsync(output.fileno())
        code = proc.wait(timeout=max(0.1, timeout - (time.monotonic() - started)))
        if code:
            error_file.seek(0)
            detail = error_file.read(2048).decode("utf-8", "replace").strip()
            raise StageError(detail or f"gh api exited {code}")
        return size, time.monotonic() - started
    except Exception:
        _terminate(proc)
        try:
            Path(destination).unlink()
        except FileNotFoundError:
            pass
        raise
    finally:
        selector.close()
        proc.stdout.close()
        error_file.close()


def gh_json(endpoint, timeout=20):
    descriptor, path = tempfile.mkstemp(prefix="cg-gh-json-")
    os.close(descriptor)
    Path(path).unlink()
    try:
        _stream_gh(endpoint, path, max_bytes=MAX_JSON_BYTES, timeout=timeout)
        try:
            return json.loads(Path(path).read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise StageError("GitHub API returned invalid JSON") from exc
    finally:
        try:
            Path(path).unlink()
        except FileNotFoundError:
            pass


def _safe_relative(name):
    if not isinstance(name, str) or not name or "\\" in name:
        raise StageError("archive has an invalid member path")
    if any(part in ("", ".", "..") for part in name.split("/")):
        raise StageError("archive has a traversal or absolute member path")
    path = PurePosixPath(name)
    if path.is_absolute():
        raise StageError("archive has a traversal or absolute member path")
    return path


def _git_blob_oid(data, oid_length):
    header = f"blob {len(data)}\0".encode("ascii")
    if oid_length == 40:
        return hashlib.sha1(header + data).hexdigest()
    return hashlib.sha256(header + data).hexdigest()


def _read_and_hash_member(input_file, size, oid_length, *, retain):
    """Hash a Git blob with bounded reads, retaining only reader-sized files."""
    algorithm = hashlib.sha1 if oid_length == 40 else hashlib.sha256
    hasher = algorithm()
    hasher.update(f"blob {size}\0".encode("ascii"))
    data = bytearray() if retain else None
    remaining = size
    while remaining:
        block = input_file.read(min(HASH_CHUNK_BYTES, remaining))
        if not block:
            raise StageError("archive member size does not match its header")
        hasher.update(block)
        if data is not None:
            data.extend(block)
        remaining -= len(block)
    return hasher.hexdigest(), bytes(data) if data is not None else None


def normalize_and_verify_archive(archive_path, normalized_path, tree_entries):
    """Match every regular Git blob to its pinned tree object before caching."""
    expected = {}
    gitlinks = 0
    for entry in tree_entries:
        if not isinstance(entry, dict):
            raise StageError("recursive tree contains a malformed entry")
        path = _safe_relative(entry.get("path"))
        kind = entry.get("type")
        if kind == "blob":
            oid = entry.get("sha")
            if not isinstance(oid, str) or not OID_RE.fullmatch(oid):
                raise StageError("tree contains an invalid blob object id")
            if path.as_posix() in expected:
                raise StageError("tree contains a duplicate path")
            expected[path.as_posix()] = (oid, entry.get("mode"))
        elif kind == "commit":
            gitlinks += 1
        elif kind != "tree":
            raise StageError("recursive tree contains an unsupported entry type")

    seen = set()
    root = None
    count = 0
    total = 0
    normalized_count = 0
    omitted_oversized_count = 0
    omitted_oversized_bytes = 0
    normalized_path = Path(normalized_path)
    try:
        with tarfile.open(archive_path, mode="r:gz") as source:
            with tarfile.open(normalized_path, mode="w") as target:
                for member in source:
                    member_name = member.name[:-1] if member.isdir() and member.name.endswith("/") else member.name
                    raw = _safe_relative(member_name)
                    if root is None:
                        root = raw.parts[0]
                    if raw.parts[0] != root:
                        raise StageError("archive has more than one root directory")
                    if len(raw.parts) == 1:
                        if not member.isdir():
                            raise StageError("archive root is not a directory")
                        continue
                    rel = PurePosixPath(*raw.parts[1:])
                    rel = _safe_relative(rel.as_posix())
                    if member.isdir():
                        continue
                    if not member.isfile():
                        raise StageError("archive contains a link or special file")
                    name = rel.as_posix()
                    if name in seen:
                        raise StageError("archive contains a duplicate path")
                    seen.add(name)
                    count += 1
                    if count > MAX_FILES:
                        raise StageError("archive exceeds the 100,000-file cap")
                    if member.size < 0:
                        raise StageError("archive member has a negative size")
                    total += member.size
                    if total > MAX_TOTAL_BYTES:
                        raise StageError("archive exceeds the 256 MiB expanded-size cap")
                    input_file = source.extractfile(member)
                    if input_file is None:
                        raise StageError("archive member cannot be read")
                    expected_item = expected.get(name)
                    if expected_item is None:
                        raise StageError("archive contains a path absent from the pinned tree")
                    oid, mode = expected_item
                    if mode == "120000":
                        raise StageError("pinned tree has a symlink unsupported by the reader")
                    is_oversized = member.size > MAX_FILE_BYTES
                    actual_oid, data = _read_and_hash_member(
                        input_file, member.size, len(oid), retain=not is_oversized)
                    if actual_oid != oid:
                        raise StageError("archive file bytes do not match the pinned blob object")
                    if is_oversized:
                        omitted_oversized_count += 1
                        omitted_oversized_bytes += member.size
                        continue
                    info = tarfile.TarInfo(name)
                    info.size = len(data)
                    info.mode = 0o755 if mode == "100755" else 0o644
                    info.mtime = 0
                    import io
                    target.addfile(info, io.BytesIO(data))
                    normalized_count += 1
    except (OSError, tarfile.TarError) as exc:
        raise StageError("cannot read GitHub archive") from exc
    if seen != set(expected):
        raise StageError("archive is incomplete against the non-truncated Git tree")
    return {
        "files": count,
        "expanded_bytes": total,
        "normalized_file_count": normalized_count,
        "omitted_oversized_file_count": omitted_oversized_count,
        "omitted_oversized_bytes": omitted_oversized_bytes,
        "oversized_source_coverage": {
            "verified_omitted_files": omitted_oversized_count,
            "verified_omitted_bytes": omitted_oversized_bytes,
        },
        "gitlinks": gitlinks,
        "blob_count": len(expected),
        "complete_regular_blob_match": True,
        "normalized_snapshot_complete_tree": False,
    }


def _valid_history_record(record, pair, source_pair):
    if record.get("collector_schema") != HISTORY_SCHEMA:
        raise StageError("history record has the wrong collector schema")
    if record.get("cut_basis") != CUT_BASIS:
        raise StageError("history record has the wrong cutoff basis")
    for key in ("instance_id", "repo", "label", "created_a", "created_b"):
        if record.get(key) != pair.get(key):
            raise StageError(f"history record does not match private cohort field {key}")
    for key in ("pr_a", "pr_b", "tree_files", "language"):
        if source_pair.get(key) != pair.get(key) and key != "tree_files":
            raise StageError(f"source manifest does not match private cohort field {key}")
    if (not isinstance(source_pair.get("tree_files"), int)
            or record.get("tree_files") != source_pair.get("tree_files")):
        raise StageError("history record does not match its source manifest tree size")
    if record.get("error") or not record.get("clone_ok"):
        raise StageError("history record did not validate a usable repository clone")
    if record.get("pair_key") != history.pair_key(source_pair):
        raise StageError("history record fingerprint is invalid")
    cut = min(history._timestamp(pair["created_a"]),
              history._timestamp(pair["created_b"]))
    if record.get("cut") != history._iso(cut):
        raise StageError("history cutoff does not match the earlier PR creation")
    anchor = record.get("anchor")
    if not record.get("history_available") or not isinstance(anchor, dict):
        return None
    commit = anchor.get("commit")
    if not isinstance(commit, str) or not OID_RE.fullmatch(commit):
        raise StageError("history anchor does not contain a full commit id")
    if anchor.get("committed_at") and history._timestamp(anchor["committed_at"]) > cut:
        raise StageError("history anchor commit is after the cutoff")
    return commit


def _private_result_path(cache_dir, instance_id, commit):
    key = hashlib.sha256(f"{instance_id}\0{commit}".encode()).hexdigest()
    return Path(cache_dir) / "snapshots" / f"{key}.tar"


def _history_map(document):
    if not isinstance(document, dict) or document.get("collector_schema") != HISTORY_SCHEMA:
        raise StageError("history document has the wrong collector schema")
    records = document.get("records")
    if not isinstance(records, list):
        raise StageError("history document has no records list")
    output = {}
    for record in records:
        if not isinstance(record, dict):
            raise StageError("history document contains a malformed record")
        instance_id = record.get("instance_id")
        if not isinstance(instance_id, str) or instance_id in output:
            raise StageError("history document contains duplicate or invalid pair ids")
        output[instance_id] = record
    return output


def _load_prior(path, input_sha, source_manifest_sha, table_sha):
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if (document.get("schema") != SCHEMA
            or document.get("input_history_sha256") != input_sha
            or document.get("source_manifest_sha256") != source_manifest_sha
            or document.get("table_sha256") != table_sha
            or document.get("staging_policy_version") not in
            (None, STAGING_POLICY_VERSION)
            or document.get("payload_sha256") != digest_payload(document)):
        return {}
    rows = document.get("pairs")
    if not isinstance(rows, list):
        return {}
    return {row.get("instance_id"): row for row in rows
            if isinstance(row, dict) and isinstance(row.get("instance_id"), str)}


def _compatible_prior_row(row):
    """Accept v2 provenance or verified v1 archives known to contain all blobs."""
    provenance = row.get("provenance")
    if not isinstance(provenance, dict):
        return None
    if provenance.get("staging_policy_version") == STAGING_POLICY_VERSION:
        return dict(row)
    if (provenance.get("complete_regular_blob_match") is not True
            or provenance.get("files") != provenance.get("blob_count")
            or provenance.get("omitted_oversized_file_count", 0) != 0):
        return None
    upgraded = dict(row)
    upgraded_provenance = dict(provenance)
    upgraded_provenance.update({
        "staging_policy_version": STAGING_POLICY_VERSION,
        "normalized_file_count": provenance["files"],
        "omitted_oversized_file_count": 0,
        "omitted_oversized_bytes": 0,
        "oversized_source_coverage": {
            "verified_omitted_files": 0,
            "verified_omitted_bytes": 0,
        },
        "normalized_snapshot_complete_tree": False,
    })
    upgraded["provenance"] = upgraded_provenance
    return upgraded


def _reuse_ready(row, manifest_dir, cache_dir):
    if row.get("stage_status") != "ready":
        return False
    raw = row.get("snapshot_path")
    digest = row.get("snapshot_sha256")
    if not isinstance(raw, str) or not isinstance(digest, str):
        return False
    raw_path = Path(raw)
    if raw_path.is_absolute():
        return False
    path = Path(manifest_dir) / raw_path
    try:
        resolved = path.resolve(strict=True)
        if not resolved.is_relative_to(Path(cache_dir).resolve()):
            return False
    except (OSError, RuntimeError):
        return False
    if path.is_symlink() or not path.is_file():
        return False
    try:
        actual, _size = sha256_bounded(path, MAX_TOTAL_BYTES + 64 * 1024**2)
        return actual == digest
    except (OSError, StageError):
        return False


def _stage_one(record, pair, source_pair, cache_dir, manifest_dir):
    started = time.monotonic()
    result = {
        "instance_id": pair["instance_id"], "repo": pair["repo"],
        "task_a_id": f"pr:{pair['pr_a']}", "task_b_id": f"pr:{pair['pr_b']}",
        "stage_status": "staging_error", "anchor_commit": None,
        "tree_oid": None, "snapshot_kind": None, "snapshot_path": None,
        "snapshot_sha256": None, "exclusion_reason": None,
    }
    commit = _valid_history_record(record, pair, source_pair)
    if commit is None:
        result.update(stage_status="no_anchor", exclusion_reason="history_no_anchor")
        result["elapsed_seconds"] = round(time.monotonic() - started, 3)
        return result
    result["anchor_commit"] = commit
    repo = pair["repo"]
    if not REPO_RE.fullmatch(repo):
        raise StageError("cohort row has an invalid GitHub repository slug")
    api_commit = gh_json(f"repos/{repo}/git/commits/{commit}")
    if api_commit.get("sha") != commit:
        raise StageError("GitHub commit API did not confirm the pinned commit id")
    tree = api_commit.get("tree")
    tree_oid = tree.get("sha") if isinstance(tree, dict) else None
    if not isinstance(tree_oid, str) or not OID_RE.fullmatch(tree_oid):
        raise StageError("GitHub commit API did not return a valid tree id")
    result["tree_oid"] = tree_oid
    tree_doc = gh_json(f"repos/{repo}/git/trees/{tree_oid}?recursive=1")
    if tree_doc.get("sha") != tree_oid or tree_doc.get("truncated") is not False:
        raise StageError("recursive tree was truncated or did not match the commit tree")
    entries = tree_doc.get("tree")
    if not isinstance(entries, list):
        raise StageError("recursive tree API returned no entries")

    output_path = _private_result_path(cache_dir, pair["instance_id"], commit)
    output_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(output_path.parent, 0o700)
    descriptor, raw_archive = tempfile.mkstemp(prefix=".archive-", suffix=".part",
                                               dir=output_path.parent)
    os.close(descriptor)
    Path(raw_archive).unlink()
    descriptor, normalized = tempfile.mkstemp(prefix=".normalized-", suffix=".part",
                                              dir=output_path.parent)
    os.close(descriptor)
    Path(normalized).unlink()
    try:
        received, elapsed = _stream_gh(
            f"repos/{repo}/tarball/{commit}", raw_archive,
            max_bytes=MAX_ARCHIVE_BYTES, timeout=MAX_ARCHIVE_SECONDS)
        raw_sha, _ = file_sha256(raw_archive)
        try:
            verification = normalize_and_verify_archive(raw_archive, normalized,
                                                        entries)
        except Exception as exc:
            exc.archive_bytes_received = received
            exc.archive_request_seconds = elapsed
            raise
        normalized_sha, normalized_bytes = sha256_bounded(
            normalized, MAX_TOTAL_BYTES + 64 * 1024**2)
        os.chmod(normalized, 0o600)
        os.replace(normalized, output_path)
        result.update({
            "stage_status": "ready", "snapshot_kind": "tar",
            "snapshot_path": Path(os.path.relpath(output_path, manifest_dir)).as_posix(),
            "snapshot_sha256": normalized_sha,
            "provenance": {
                "method": "gh_api_commit_tree_and_pinned_tarball",
                "staging_policy_version": STAGING_POLICY_VERSION,
                "commit_api_sha": commit, "tree_api_sha": tree_oid,
                "tree_entry_count": len(entries),
                "raw_archive_sha256": raw_sha,
                "raw_archive_bytes": received,
                "normalized_snapshot_bytes": normalized_bytes,
                "archive_request_seconds": round(elapsed, 3),
                **verification,
                "evidence_limit": (
                    "Every regular blob in the non-truncated recursive Git tree "
                    "matched the original archive bytes by Git object id. Files "
                    "over the reader's per-file limit were omitted from the "
                    "normalized snapshot after verification. The normalized "
                    "snapshot is not a complete repository tree. Gitlinks were "
                    "counted but their submodule contents were not staged."
                ),
            },
        })
    finally:
        for candidate in (raw_archive, normalized):
            try:
                Path(candidate).unlink()
            except FileNotFoundError:
                pass
    result["elapsed_seconds"] = round(time.monotonic() - started, 3)
    return result


def stage(history_path, table_path, source_manifest_path, cache_dir,
          manifest_out, public_out=None, limit=None, offline_results=None,
          prior_manifest_path=None):
    history_path = Path(history_path).resolve()
    table_path = Path(table_path).resolve()
    source_manifest_path = Path(source_manifest_path).resolve()
    cache_dir = Path(cache_dir).resolve()
    manifest_out = Path(manifest_out).resolve()
    history_bytes = history_path.read_bytes()
    source_manifest_bytes = source_manifest_path.read_bytes()
    table_bytes = table_path.read_bytes()
    history_doc = json.loads(history_bytes)
    source_manifest = json.loads(source_manifest_bytes)
    table = json.loads(table_bytes)
    reader.verify_table(table)
    history_by_id = _history_map(history_doc)
    if not isinstance(source_manifest, list):
        raise StageError("source manifest must be a JSON list")
    source_by_id = {}
    for source_pair in source_manifest:
        if not isinstance(source_pair, dict):
            raise StageError("source manifest contains a malformed row")
        instance_id = source_pair.get("instance_id")
        if not isinstance(instance_id, str) or instance_id in source_by_id:
            raise StageError("source manifest contains duplicate or invalid pair ids")
        source_by_id[instance_id] = source_pair
    input_sha = hashlib.sha256(history_bytes).hexdigest()
    source_manifest_sha = hashlib.sha256(source_manifest_bytes).hexdigest()
    table_sha = table["table_sha256"]
    pair_by_id = {row["instance_id"]: row for row in table["pairs"]}
    selected_ids = list(history_by_id)
    if limit is not None:
        selected_ids = selected_ids[:limit]
    prior = _load_prior(prior_manifest_path or manifest_out, input_sha,
                        source_manifest_sha, table_sha)
    cache_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(cache_dir, 0o700)
    rows = []
    for instance_id in selected_ids:
        record = history_by_id[instance_id]
        pair = pair_by_id.get(instance_id)
        source_pair = source_by_id.get(instance_id)
        if pair is None:
            row = {"instance_id": instance_id, "stage_status": "staging_error",
                   "exclusion_reason": "pair_not_in_verified_table"}
        elif source_pair is None:
            row = {"instance_id": instance_id, "repo": pair["repo"],
                   "stage_status": "staging_error",
                   "exclusion_reason": "source_manifest_missing_pair"}
        else:
            started = time.monotonic()
            old = prior.get(instance_id)
            compatible_old = _compatible_prior_row(old) if old else None
            if (compatible_old
                    and compatible_old.get("anchor_commit") == (record.get("anchor") or {}).get("commit")
                    and _reuse_ready(compatible_old, manifest_out.parent, cache_dir)):
                row = compatible_old
                row["cache_reused"] = True
            else:
                try:
                    row = _stage_one(record, pair, source_pair, cache_dir,
                                     manifest_out.parent)
                except (StageError, OSError, TimeoutError, subprocess.SubprocessError) as exc:
                    elapsed = time.monotonic() - started
                    row = {
                        "instance_id": instance_id, "repo": pair["repo"],
                        "task_a_id": f"pr:{pair['pr_a']}",
                        "task_b_id": f"pr:{pair['pr_b']}",
                        "stage_status": "staging_error",
                        "anchor_commit": (record.get("anchor") or {}).get("commit"),
                        "tree_oid": None, "snapshot_kind": None,
                        "snapshot_path": None, "snapshot_sha256": None,
                        "exclusion_reason": exclusion_code(exc),
                        "archive_bytes_received": getattr(
                            exc, "archive_bytes_received", 0),
                        "archive_request_seconds": getattr(
                            exc, "archive_request_seconds", 0.0),
                        "elapsed_seconds": round(elapsed, 3),
                    }
                    row["error"] = str(exc)[:300]
        rows.append(row)
        document = {"schema": SCHEMA,
                    "staging_policy_version": STAGING_POLICY_VERSION,
                    "input_history_sha256": input_sha,
                    "source_manifest_sha256": source_manifest_sha,
                    "table_sha256": table_sha,
                    "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "pairs": list(rows)}
        atomic_json(manifest_out, document)
    if public_out:
        stage_manifest_sha = hashlib.sha256(manifest_out.read_bytes()).hexdigest()
        summary = public_summary(rows, input_sha, table_sha,
                                 source_manifest_sha, offline_results,
                                 stage_manifest_sha)
        atomic_json(public_out, summary, mode=0o644)
    return rows


def public_summary(rows, history_sha, table_sha, source_manifest_sha=None,
                   offline_results=None, stage_manifest_sha=None):
    statuses = {}
    reasons = {}
    for row in rows:
        status = row.get("stage_status", "staging_error")
        statuses[status] = statuses.get(status, 0) + 1
        reason = row.get("exclusion_reason")
        if reason:
            reasons[reason] = reasons.get(reason, 0) + 1
    provenance = [row.get("provenance", {}) for row in rows]
    archives = [item for item in provenance if item]
    attempt_bytes = sum(row.get("archive_bytes_received", 0)
                        or row.get("provenance", {}).get("raw_archive_bytes", 0)
                        for row in rows)
    attempt_seconds = sum(row.get("archive_request_seconds", 0)
                          or row.get("provenance", {}).get("archive_request_seconds", 0)
                          for row in rows)
    summary = {
        "schema": SCHEMA,
        "staging_policy_version": STAGING_POLICY_VERSION,
        "history_collector_schema": HISTORY_SCHEMA,
        "cut_basis": CUT_BASIS,
        "history_input_sha256": history_sha,
        "source_manifest_sha256": source_manifest_sha,
        "cohort_table_sha256": table_sha,
        "scope": {"pairs": len(rows), "repositories": len({row.get("repo") for row in rows if row.get("repo")})},
        "staging_status_counts": dict(sorted(statuses.items())),
        "exclusion_reason_counts": dict(sorted(reasons.items())),
        "verified_archive_count": len(archives),
        "reused_snapshot_count": sum(bool(row.get("cache_reused")) for row in rows),
        "verified_blob_count": sum(item.get("blob_count", 0) for item in archives),
        "normalized_file_count": sum(item.get("normalized_file_count", 0) for item in archives),
        "omitted_oversized_source_file_count": sum(
            item.get("omitted_oversized_file_count", 0) for item in archives),
        "omitted_oversized_source_bytes": sum(
            item.get("omitted_oversized_bytes", 0) for item in archives),
        "gitlink_count": sum(item.get("gitlinks", 0) for item in archives),
        "archive_bytes_received": attempt_bytes,
        "archive_measurement_scope": (
            "Counts one recorded archive body per pair: saved provenance for "
            "ready rows, including reused snapshots, and the last received body "
            "for validation errors. It omits "
            "earlier discarded retry bodies, GitHub metadata "
            "JSON, HTTP headers, TLS, and transport overhead."
        ),
        "cached_snapshot_bytes": sum(
            row.get("provenance", {}).get("normalized_snapshot_bytes", 0)
            for row in rows if row.get("stage_status") == "ready"),
        "archive_seconds_total": round(attempt_seconds, 3),
        "elapsed_seconds_total": round(sum(row.get("elapsed_seconds", 0) for row in rows), 3),
        "evidence": ((
            "GitHub commit and non-truncated recursive tree API responses were "
            "checked for each archive accepted as ready. Every regular Git "
            "blob in each input archive matched by object id. Oversized source "
            "files were verified and omitted from normalized reader snapshots. "
            "Normalized snapshots are not complete repository trees. Gitlinks "
            "were not fetched."
        ) if archives else (
            "No archive provenance was verified because all rows were excluded "
            "before archive staging."
        )),
    }
    if offline_results:
        summary["offline_reader"] = summarize_offline_results(
            offline_results, stage_manifest_sha)
    return summary


def summarize_offline_results(path, expected_manifest_sha=None):
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if document.get("schema") != reader.OUTPUT_SCHEMA or not isinstance(document.get("rows"), list):
        raise StageError("offline reader output has the wrong schema")
    manifest_sha = document.get("manifest_sha256")
    if (expected_manifest_sha is not None
            and manifest_sha != expected_manifest_sha):
        raise StageError("offline reader output is for a different stage manifest")
    rows = document["rows"]
    statuses = {}
    candidate_count_a = 0
    candidate_count_b = 0
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("status"), str):
            raise StageError("offline reader output contains a malformed row")
        statuses[row["status"]] = statuses.get(row["status"], 0) + 1
        candidate_count_a += len(row.get("candidates_a", []))
        candidate_count_b += len(row.get("candidates_b", []))
    return {
        "schema": reader.OUTPUT_SCHEMA,
        "manifest_sha256": manifest_sha,
        "pairs": len(rows),
        "status_counts": dict(sorted(statuses.items())),
        "candidate_entries_a": candidate_count_a,
        "candidate_entries_b": candidate_count_b,
    }


def exclusion_code(exc):
    message = str(exc)
    if "512 KiB" in message:
        return "reader_file_size_limit"
    if "256 MiB" in message:
        return "reader_expanded_size_limit"
    if "100,000-file cap" in message:
        return "reader_file_count_limit"
    if isinstance(exc, TimeoutError):
        return "request_timeout"
    if "archive" in message.lower():
        return "archive_validation_failed"
    if "tree" in message.lower() or "commit" in message.lower():
        return "provenance_check_failed"
    return "staging_error"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", required=True, help="history collector JSON")
    parser.add_argument("--source-manifest", required=True,
                        help="private input manifest used by the history collector")
    parser.add_argument("--table", default=str(DEFAULT_TABLE), help="private verified cohort table")
    parser.add_argument("--cache-dir", required=True, help="private cache directory")
    parser.add_argument("--manifest-out", required=True, help="private stage manifest")
    parser.add_argument("--prior-manifest",
                        help="compatible prior manifest whose verified snapshots may be reused")
    parser.add_argument("--public-out", help="aggregate-only public JSON summary")
    parser.add_argument("--offline-results", help="private offline-reader shard JSON for aggregate counts")
    parser.add_argument("--limit", type=int, help="stage at most the first N records")
    args = parser.parse_args(argv)
    try:
        rows = stage(args.history, args.table, args.source_manifest,
                     args.cache_dir, args.manifest_out, args.public_out,
                     args.limit, args.offline_results, args.prior_manifest)
    except (StageError, OSError, json.JSONDecodeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(public_summary(rows,
                                    hashlib.sha256(Path(args.history).read_bytes()).hexdigest(),
                                    json.loads(Path(args.table).read_text())["table_sha256"],
                                    hashlib.sha256(Path(args.source_manifest).read_bytes()).hexdigest(),
                                    args.offline_results,
                                    hashlib.sha256(Path(args.manifest_out).read_bytes()).hexdigest()
                                    if args.offline_results else None),
                      sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
