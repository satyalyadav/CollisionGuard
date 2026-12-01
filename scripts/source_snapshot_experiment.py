#!/usr/bin/env python3
"""Extract deterministic task-to-source retrieval features from local snapshots.

The input manifest is produced while staging exact anchor snapshots. This
consumer is offline: it reads the verified private cohort table and local
archives or directories, and never reads labels or changed-path fields.

Task text defaults to linked issue titles and bodies. The
``--text-variant pr_title`` option uses PR titles only and is a retrospective
comparison: those titles are written after coding starts. The variant is part
of the shard configuration and output, so resume and aggregation never mix
the two.
"""

import argparse
import ast
import hashlib
import json
import os
import re
import stat
import sys
import tarfile
import tempfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]

SCHEMA = "source-snapshot-stage-v1"
OUTPUT_SCHEMA = "source-retrieval-shard-v1"
VERSION = "source-retrieval-1"
DEFAULT_TABLE = ROOT / "data/private/research/natural-cohort-2026-11/table.json"
STAGING_STATUSES = {"ready", "no_anchor", "snapshot_missing", "staging_error"}
# "issue" keeps the original linked-issue input. "pr_title" is a separate,
# retrospective variant: PR titles are written after coding starts.
DEFAULT_TEXT_VARIANT = "issue"
TEXT_VARIANTS = ("issue", "pr_title")

# Fixed caps keep malformed archives and oversized repositories bounded.
MAX_ARCHIVE_BYTES = 2 * 1024**3
MAX_FILES = 100_000
MAX_TOTAL_BYTES = 256 * 1024**2
MAX_FILE_BYTES = 512 * 1024
MAX_TASK_CHARS = 20_000
MAX_TASK_TOKENS = 300
MAX_FILE_TOKENS = 12_000
TOP_CANDIDATES = 20

SOURCE_SUFFIXES = {
    ".py", ".pyi", ".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx",
    ".java", ".go", ".rs", ".c", ".h", ".cc", ".cpp", ".hpp",
    ".cs", ".rb", ".php", ".swift", ".kt", ".kts", ".scala",
    ".sh", ".bash", ".sql", ".vue", ".svelte", ".html", ".css",
    ".scss", ".lua", ".ex", ".exs", ".erl", ".hrl", ".pl", ".r",
    ".m", ".mm", ".dart", ".groovy", ".tf", ".proto",
}
SOURCE_NAMES = {"makefile", "dockerfile", "cmakelists.txt", "justfile"}
SKIP_DIRS = {".git", ".hg", ".svn", "node_modules", ".venv", "venv",
             "__pycache__", "dist", "build", "coverage"}
STOP_WORDS = set("""a an and are as at be by can do for from had has have how
if in into is it of on or that the their then there this to was were what when
where which who will with work use using used make add update change fix new
support need should could would not file files code source""".split())
TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{1,}")
DECL_RE = re.compile(
    r"\b(?:class|interface|struct|enum|trait|function|func|def|fn|type)"
    r"\s+([A-Za-z_$][A-Za-z0-9_$]*)"
)


class InputError(ValueError):
    """An input does not meet the staged snapshot contract."""


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def verify_table(table):
    """Apply the private cohort table's canonical digest check.

    This mirrors ``build_natural_cohort.verify_table`` without importing that
    module, whose optional DuckDB dependency is only needed to build the table.
    """
    expected = table.get("table_sha256")
    body = {key: value for key, value in table.items()
            if key not in ("table_sha256", "built_at")}
    actual = hashlib.sha256(canonical_json(body)).hexdigest()
    if expected != actual:
        raise InputError(f"table digest mismatch: saved {expected}, computed {actual}")


def sha256_file(path):
    digest = hashlib.sha256()
    size = 0
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > MAX_ARCHIVE_BYTES:
                raise InputError("archive exceeds the 2 GiB compressed-size cap")
            digest.update(chunk)
    return digest.hexdigest()


def _safe_member_path(name):
    if not isinstance(name, str) or not name or "\\" in name:
        raise InputError("snapshot contains an invalid member path")
    path = PurePosixPath(name)
    if path.is_absolute() or any(part in ("", ".", "..") for part in path.parts):
        raise InputError(f"snapshot contains an unsafe member path: {name!r}")
    return path


def _ignored_path(path):
    return any(part.lower() in SKIP_DIRS for part in path.parts)


def _is_source(path):
    return path.suffix.lower() in SOURCE_SUFFIXES or path.name.lower() in SOURCE_NAMES


def _frame_tree_item(digest, path, data):
    name = path.as_posix().encode("utf-8")
    digest.update(len(name).to_bytes(4, "big"))
    digest.update(name)
    digest.update(len(data).to_bytes(8, "big"))
    digest.update(data)


def _decode_source(data):
    if b"\x00" in data:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def load_directory_snapshot(root, expected_sha, return_digest=False):
    """Hash a directory's file contents and load bounded source text."""
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise InputError(f"snapshot directory does not exist: {root}")
    digest = hashlib.sha256()
    sources = {}
    seen_files = 0
    total_bytes = 0
    for current, dirs, names in os.walk(root, topdown=True, followlinks=False):
        current_path = Path(current)
        dirs[:] = sorted(name for name in dirs if name.lower() not in SKIP_DIRS)
        for name in dirs:
            child = current_path / name
            if child.is_symlink():
                raise InputError(f"snapshot contains a symlink directory: {child}")
        for name in sorted(names):
            path = current_path / name
            relative = path.relative_to(root)
            if _ignored_path(PurePosixPath(relative.as_posix())):
                continue
            if path.is_symlink():
                raise InputError(f"snapshot contains a symlink file: {relative}")
            mode = path.lstat().st_mode
            if not stat.S_ISREG(mode):
                raise InputError(f"snapshot contains a non-regular file: {relative}")
            seen_files += 1
            if seen_files > MAX_FILES:
                raise InputError("snapshot exceeds the 100,000-file cap")
            size = path.stat().st_size
            if size > MAX_FILE_BYTES:
                raise InputError(f"snapshot file exceeds the 512 KiB cap: {relative}")
            total_bytes += size
            if total_bytes > MAX_TOTAL_BYTES:
                raise InputError("snapshot exceeds the 256 MiB expanded-size cap")
            data = path.read_bytes()
            _frame_tree_item(digest, PurePosixPath(relative.as_posix()), data)
            if _is_source(PurePosixPath(relative.as_posix())):
                text = _decode_source(data)
                if text is not None:
                    sources[relative.as_posix()] = text
    actual = digest.hexdigest()
    if expected_sha is not None and actual != expected_sha:
        raise InputError(f"snapshot directory digest mismatch: {actual}")
    if return_digest:
        return sources, actual
    return sources


def load_archive_snapshot(path, expected_sha):
    """Read source members without extracting an untrusted tar archive."""
    path = Path(path)
    actual = sha256_file(path)
    if actual != expected_sha:
        raise InputError(f"snapshot archive digest mismatch: {actual}")
    sources = {}
    seen = set()
    total_bytes = 0
    count = 0
    try:
        with tarfile.open(path, mode="r|*") as archive:
            for member in archive:
                if member.isdir():
                    _safe_member_path(member.name.rstrip("/"))
                    continue
                member_path = _safe_member_path(member.name)
                if not member.isfile():
                    raise InputError(f"snapshot has a link or special file: {member.name}")
                if member_path.as_posix() in seen:
                    raise InputError(f"snapshot has a duplicate member: {member.name}")
                seen.add(member_path.as_posix())
                count += 1
                if count > MAX_FILES:
                    raise InputError("snapshot exceeds the 100,000-file cap")
                if member.size < 0 or member.size > MAX_FILE_BYTES:
                    raise InputError(f"snapshot file exceeds the 512 KiB cap: {member.name}")
                total_bytes += member.size
                if total_bytes > MAX_TOTAL_BYTES:
                    raise InputError("snapshot exceeds the 256 MiB expanded-size cap")
                if _ignored_path(member_path):
                    continue
                handle = archive.extractfile(member)
                if handle is None:
                    raise InputError(f"snapshot member cannot be read: {member.name}")
                data = handle.read(MAX_FILE_BYTES + 1)
                if len(data) != member.size:
                    raise InputError(f"snapshot member size mismatch: {member.name}")
                if _is_source(member_path):
                    text = _decode_source(data)
                    if text is not None:
                        sources[member_path.as_posix()] = text
    except (tarfile.TarError, OSError) as exc:
        if isinstance(exc, InputError):
            raise
        raise InputError(f"cannot read snapshot archive: {exc}") from exc
    if not sources:
        return {}
    return sources


def snapshot_sources(row, manifest_dir):
    kind = row.get("snapshot_kind")
    raw_path = row.get("snapshot_path")
    expected = row.get("snapshot_sha256")
    if not isinstance(raw_path, str) or not raw_path:
        raise InputError("snapshot_path must be a non-empty path")
    if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise InputError("snapshot_sha256 must be a lowercase SHA-256 digest")
    path = Path(raw_path)
    if not path.is_absolute():
        path = manifest_dir / path
    if kind == "directory":
        return load_directory_snapshot(path, expected)
    if kind == "tar":
        return load_archive_snapshot(path, expected)
    raise InputError("snapshot_kind must be 'tar' or 'directory'")


def task_tokens(text):
    text = text[:MAX_TASK_CHARS]
    result = set()
    for raw in TOKEN_RE.findall(text):
        pieces = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", raw).lower()
        pieces = pieces.replace("_", " ").split()
        for piece in pieces:
            if len(piece) > 2 and piece not in STOP_WORDS:
                result.add(piece)
                if len(result) >= MAX_TASK_TOKENS:
                    return result
    return result


def source_symbols(path, text):
    """Use Python AST names where possible and lexical declarations elsewhere."""
    symbols = set()
    if path.lower().endswith((".py", ".pyi")):
        try:
            tree = ast.parse(text)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                      ast.ClassDef)):
                    symbols.add(node.name.lower())
                    symbols.update(task_tokens(node.name))
        except (SyntaxError, ValueError, RecursionError):
            pass
    if not symbols:
        for name in DECL_RE.findall(text):
            symbols.add(name.lower())
            symbols.update(task_tokens(name))
    return symbols


def _tokenize_source(text):
    result = set()
    for raw in TOKEN_RE.findall(text):
        pieces = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", raw).lower()
        pieces = pieces.replace("_", " ").split()
        result.update(piece for piece in pieces if len(piece) > 2)
        if len(result) >= MAX_FILE_TOKENS:
            break
    return result


def rank_candidates(text, sources):
    query = task_tokens(text)
    if not query:
        return []
    candidates = []
    for path in sorted(sources):
        path_terms = task_tokens(path.replace("/", " ").replace(".", " "))
        body_terms = _tokenize_source(sources[path])
        symbols = source_symbols(path, sources[path])
        content_hits = len(query & body_terms)
        path_hits = len(query & path_terms)
        symbol_hits = len(query & symbols)
        content_score = content_hits / len(query)
        path_score = path_hits / max(1, len(path_terms))
        symbol_score = symbol_hits / len(query)
        score = 0.60 * content_score + 0.25 * path_score + 0.15 * symbol_score
        if score > 0:
            candidates.append({
                "path": path,
                "score": round(score, 8),
                "content_score": round(content_score, 8),
                "path_score": round(path_score, 8),
                "symbol_score": round(symbol_score, 8),
                "matched_symbol_count": symbol_hits,
            })
    candidates.sort(key=lambda item: (-item["score"], item["path"]))
    return candidates[:TOP_CANDIDATES]


def pair_features(candidates_a, candidates_b):
    ranks_a = {item["path"]: index + 1 for index, item in enumerate(candidates_a)}
    ranks_b = {item["path"]: index + 1 for index, item in enumerate(candidates_b)}
    shared = sorted(set(ranks_a) & set(ranks_b),
                    key=lambda path: (max(ranks_a[path], ranks_b[path]),
                                      ranks_a[path] + ranks_b[path], path))
    top_shared = [path for path in shared
                  if ranks_a[path] <= 5 and ranks_b[path] <= 5]
    package_a = {str(PurePosixPath(path).parent) for path in ranks_a}
    package_b = {str(PurePosixPath(path).parent) for path in ranks_b}
    union = set(ranks_a) | set(ranks_b)
    return {
        "candidate_overlap_count": len(shared),
        "candidate_overlap_jaccard": round(len(shared) / len(union), 8) if union else 0.0,
        "shared_top5_count": len(top_shared),
        "shared_package_count": len(package_a & package_b),
        "best_shared_rank_sum": min(
            (ranks_a[path] + ranks_b[path] for path in shared), default=None),
    }, shared


def repository_shard(repo, shard_count):
    digest = hashlib.sha256(repo.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % shard_count


def validate_manifest(manifest, table):
    if not isinstance(manifest, dict):
        raise InputError("manifest must be a JSON object")
    if manifest.get("schema") != SCHEMA:
        raise InputError(f"manifest schema must be {SCHEMA}")
    pairs = manifest.get("pairs")
    if not isinstance(pairs, list) or not pairs:
        raise InputError("manifest pairs must be a non-empty list")
    if not isinstance(table, dict) or not isinstance(table.get("pairs"), list):
        raise InputError("verified table has no pairs list")
    table_pairs = {}
    for row in table["pairs"]:
        if not isinstance(row, dict) or not isinstance(row.get("instance_id"), str):
            raise InputError("verified table contains a malformed pair")
        if row["instance_id"] in table_pairs:
            raise InputError("verified table contains duplicate pair IDs")
        table_pairs[row["instance_id"]] = row
    seen = set()
    for row in pairs:
        if not isinstance(row, dict):
            raise InputError("each manifest pair must be an object")
        instance_id = row.get("instance_id")
        if not isinstance(instance_id, str) or instance_id in seen:
            raise InputError("pair instance_id values must be unique strings")
        seen.add(instance_id)
        pair = table_pairs.get(instance_id)
        if pair is None:
            raise InputError(f"unknown pair ID: {instance_id}")
        if row.get("repo") != pair["repo"]:
            raise InputError(f"repository mismatch for {instance_id}")
        if (row.get("task_a_id") != f"pr:{pair['pr_a']}"
                or row.get("task_b_id") != f"pr:{pair['pr_b']}"):
            raise InputError(f"task ID mismatch for {instance_id}")
        stage_status = row.get("stage_status", "ready")
        if stage_status not in STAGING_STATUSES:
            raise InputError(f"invalid stage_status for {instance_id}")
        for key in ("anchor_commit", "tree_oid"):
            value = row.get(key)
            if value is not None and (not isinstance(value, str) or not re.fullmatch(
                    r"(?:[0-9a-f]{40}|[0-9a-f]{64})", value)):
                raise InputError(f"{key} must be a full lowercase object ID")
        if stage_status == "ready" and not row.get("anchor_commit"):
            raise InputError(f"ready row has no anchor_commit: {instance_id}")
        if stage_status == "ready" and not row.get("tree_oid"):
            raise InputError(f"ready row has no tree_oid: {instance_id}")
    return table_pairs


def _source_text(pair, side, text_variant=DEFAULT_TEXT_VARIANT):
    if text_variant == "issue":
        title = pair.get(f"issue_title_{side}")
        body = pair.get(f"issue_body_{side}")
    elif text_variant == "pr_title":
        title = pair.get(f"title_{side}")
        body = None
    else:
        raise InputError(f"unknown text variant: {text_variant}")
    if not isinstance(title, str) or not title.strip():
        return ""
    text = title.strip()
    if isinstance(body, str) and body.strip():
        text += "\n" + body.strip()
    return text[:MAX_TASK_CHARS]


def _record(row, pair, sources, text_variant=DEFAULT_TEXT_VARIANT):
    text_a = _source_text(pair, "a", text_variant)
    text_b = _source_text(pair, "b", text_variant)
    if not text_a or not text_b:
        return {"instance_id": row["instance_id"], "repo": row["repo"],
                "status": "missing_issue_text"}
    candidates_a = rank_candidates(text_a, sources)
    candidates_b = rank_candidates(text_b, sources)
    features, shared = pair_features(candidates_a, candidates_b)
    if not candidates_a or not candidates_b:
        status = "no_candidates"
    else:
        status = "ok"
    return {
        "instance_id": row["instance_id"],
        "repo": row["repo"],
        "status": status,
        "anchor_commit": row["anchor_commit"],
        "tree_oid": row["tree_oid"],
        "snapshot_sha256": row["snapshot_sha256"],
        "source_file_count": len(sources),
        "task_text_sha256": {
            "a": hashlib.sha256(text_a.encode("utf-8")).hexdigest(),
            "b": hashlib.sha256(text_b.encode("utf-8")).hexdigest(),
        },
        "features": features,
        "shared_candidate_paths": shared,
        "candidates_a": candidates_a,
        "candidates_b": candidates_b,
    }


def config_hash(manifest_hash, table_hash, shard_index, shard_count,
                text_variant=DEFAULT_TEXT_VARIANT):
    if text_variant not in TEXT_VARIANTS:
        raise InputError(f"unknown text variant: {text_variant}")
    config = {
        "version": VERSION,
        "schema": OUTPUT_SCHEMA,
        "manifest_sha256": manifest_hash,
        "table_sha256": table_hash,
        "shard_index": shard_index,
        "shard_count": shard_count,
        "text_variant": text_variant,
        "limits": {
            "archive_bytes": MAX_ARCHIVE_BYTES,
            "files": MAX_FILES,
            "expanded_bytes": MAX_TOTAL_BYTES,
            "file_bytes": MAX_FILE_BYTES,
            "task_chars": MAX_TASK_CHARS,
            "task_tokens": MAX_TASK_TOKENS,
            "file_tokens": MAX_FILE_TOKENS,
            "top_candidates": TOP_CANDIDATES,
        },
        "score_weights": [0.60, 0.25, 0.15],
    }
    return hashlib.sha256(canonical_json(config)).hexdigest()


def _payload_digest(document):
    body = {key: value for key, value in document.items()
            if key != "payload_sha256"}
    return hashlib.sha256(canonical_json(body)).hexdigest()


def _read_resumable(path, expected_config, expected_ids, expected_variant):
    if not path.is_file():
        return {}
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if (document.get("schema") != OUTPUT_SCHEMA
            or document.get("text_variant") != expected_variant
            or document.get("config_sha256") != expected_config
            or document.get("payload_sha256") != _payload_digest(document)):
        return {}
    rows = document.get("rows")
    if not isinstance(rows, list):
        return {}
    by_id = {row.get("instance_id"): row for row in rows
             if isinstance(row, dict) and row.get("status") == "ok"}
    if not set(by_id).issubset(expected_ids):
        return {}
    return by_id


def atomic_json(path, document):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path.parent, 0o700)
    body = dict(document)
    body["payload_sha256"] = _payload_digest(body)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.",
                                              suffix=".tmp", dir=path.parent)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(canonical_json(body) + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def run_shard(manifest_path, table_path, output_dir, shard_index, shard_count,
              text_variant=DEFAULT_TEXT_VARIANT):
    if text_variant not in TEXT_VARIANTS:
        raise InputError(f"unknown text variant: {text_variant}")
    manifest_path = Path(manifest_path).resolve()
    table_path = Path(table_path).resolve()
    output_dir = Path(output_dir).resolve()
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    table = json.loads(table_path.read_text(encoding="utf-8"))
    if not isinstance(table, dict):
        raise InputError("verified table must be a JSON object")
    verify_table(table)
    table_pairs = validate_manifest(manifest, table)
    if shard_count < 1 or shard_index < 0 or shard_index >= shard_count:
        raise InputError("shard index must be in [0, shard count)")
    selected = [row for row in manifest["pairs"]
                if repository_shard(row["repo"], shard_count) == shard_index]
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    config = config_hash(manifest_hash, table["table_sha256"],
                         shard_index, shard_count, text_variant)
    output_path = output_dir / f"shard-{shard_index:02d}-of-{shard_count:02d}.json"
    expected_ids = {row["instance_id"] for row in selected}
    prior = _read_resumable(output_path, config, expected_ids, text_variant)
    output_rows = []
    source_cache = {}
    manifest_dir = manifest_path.parent
    for row in selected:
        pair = table_pairs[row["instance_id"]]
        stage_status = row.get("stage_status", "ready")
        if stage_status != "ready":
            record = {"instance_id": row["instance_id"], "repo": row["repo"],
                      "status": f"staging_{stage_status}"}
            output_rows.append(record)
            continue
        try:
            cache_key = (row["snapshot_kind"], row["snapshot_path"],
                         row["snapshot_sha256"])
            if cache_key not in source_cache:
                source_cache[cache_key] = snapshot_sources(row, manifest_dir)
            existing = prior.get(row["instance_id"])
            if existing:
                output_rows.append(existing)
                continue
            record = _record(row, pair, source_cache[cache_key], text_variant)
        except (InputError, OSError, KeyError, tarfile.TarError) as exc:
            record = {"instance_id": row["instance_id"], "repo": row["repo"],
                      "status": "snapshot_error", "error": str(exc)[:500]}
        output_rows.append(record)
    document = {
        "schema": OUTPUT_SCHEMA,
        "version": VERSION,
        "text_variant": text_variant,
        "manifest_sha256": manifest_hash,
        "table_sha256": table["table_sha256"],
        "config_sha256": config,
        "shard_index": shard_index,
        "shard_count": shard_count,
        "expected_pair_count": len(selected),
        "rows": sorted(output_rows, key=lambda row: row["instance_id"]),
    }
    atomic_json(output_path, document)
    return output_path, document


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hash-directory", help="print a directory snapshot digest")
    parser.add_argument("--manifest", help="local staging manifest")
    parser.add_argument("--table", default=str(DEFAULT_TABLE),
                        help="verified private natural-cohort table")
    parser.add_argument("--output-dir",
                        help="private output directory, created mode 0700")
    parser.add_argument("--shard-index", type=int)
    parser.add_argument("--shard-count", type=int, default=32)
    parser.add_argument("--text-variant", choices=TEXT_VARIANTS,
                        default=DEFAULT_TEXT_VARIANT,
                        help="task text input: linked issue text (default) "
                             "or PR titles (retrospective)")
    args = parser.parse_args(argv)
    if args.hash_directory:
        try:
            _sources, digest = load_directory_snapshot(
                args.hash_directory, None, return_digest=True)
        except (InputError, OSError) as exc:
            parser.error(str(exc))
        print(digest)
        return 0
    if not args.manifest or not args.output_dir or args.shard_index is None:
        parser.error("--manifest, --output-dir, and --shard-index are required")
    try:
        path, document = run_shard(args.manifest, args.table, args.output_dir,
                                   args.shard_index, args.shard_count,
                                   args.text_variant)
    except (InputError, OSError, json.JSONDecodeError, ValueError) as exc:
        parser.error(str(exc))
    counts = defaultdict(int)
    for row in document["rows"]:
        counts[row["status"]] += 1
    print(json.dumps({"output": str(path), "shard": args.shard_index,
                      "text_variant": args.text_variant,
                      "pairs": len(document["rows"]),
                      "statuses": dict(sorted(counts.items()))},
                     sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
