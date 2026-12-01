#!/usr/bin/env python3
"""Seal and score two pre-start, read-only repository planning records."""

from __future__ import annotations

import argparse
import ast
import base64
import datetime as dt
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import tempfile
import unicodedata
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Callable


SCHEMA = "collisionguard-plan-v1"
SEAL_SCHEMA = "collisionguard-plan-overlap-seal-v1"
MAX_PLAN_BYTES = 64 * 1024
MAX_BRIEF_BYTES = 1024 * 1024
MAX_TREE_BYTES = 64 * 1024 * 1024
MAX_SOURCE_BYTES = 2 * 1024 * 1024
MAX_STAGING_METADATA_BYTES = 16 * 1024 * 1024
MAX_SNAPSHOT_TOTAL_BYTES = 64 * 1024 * 1024
MAX_SNAPSHOT_FILE_BYTES = 16 * 1024 * 1024
MAX_SNAPSHOT_ENTRIES = 25_000
SNAPSHOT_FILE_MODE_MAP = {0o444: "100644", 0o555: "100755"}
SNAPSHOT_DIRECTORY_MODE = 0o555
MAX_PATHS_PER_SIDE = 20
MAX_SYMBOLS_PER_PATH = 12
MAX_BASELINE_PATHS = 100
SYMBOL_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")
OBJECT_ID_RE = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})")

PLANNER_PROMPT_TEMPLATE = """You are a read-only repository planner. Before any coding starts, inspect only the repository tree pinned below and the one task brief included below. Predict the repository-relative file paths this task is likely to edit. For each path, name up to 12 symbols that already exist at the pinned base and that the task is likely to change. A path likely to be added should have an empty symbols list. Do not predict the other task, assess overlap, assign confidence, give reasons, or include prose. You may abstain if the brief and pinned tree do not support a useful prediction. Do not edit files, run repository scripts or tests, access network resources, or inspect other task briefs, private evidence, patches, or outcome labels.

Return exactly one compact UTF-8 JSON object with this schema and key order:
{{"schema":"collisionguard-plan-v1","task_id":{task_id_json},"base_commit":{base_commit_json},"base_tree":{base_tree_json},"status":"PREDICTIONS","predictions":[{{"path":"src/module.py","symbols":["Module.method"]}}]}}

Use status PREDICTIONS with one to {max_paths} entries, or status ABSTAIN with an empty predictions array. Each entry must have exactly path and symbols. Use at most {max_symbols} distinct symbols per path. Names must be dotted ASCII identifiers relative to the file, such as Module.method, with no module prefix. Sort paths and symbols in ascending Unicode order. Do not add confidence, rationale, timestamps, markdown, or extra keys. The operator will validate this contract.

Task ID: {task_id}
Pinned base commit: {base_commit}
Pinned base tree: {base_tree}

Task brief begins
{task_brief}
Task brief ends
"""


class ForecastError(Exception):
    """Invalid planning record, provenance, or private output destination."""


class SourceTooLargeError(ForecastError):
    """Source blob exceeded the bounded AST inspection size."""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _id_hash(value: str) -> str:
    return _sha256(value.encode("utf-8"))


def _duplicate_rejecting_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise ForecastError("planner JSON contains a duplicate key")
        value[key] = item
    return value


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _render_prompt(task_id: str, base_commit: str, base_tree: str, task_brief: str) -> bytes:
    return PLANNER_PROMPT_TEMPLATE.format(
        max_paths=MAX_PATHS_PER_SIDE,
        max_symbols=MAX_SYMBOLS_PER_PATH,
        task_id=task_id,
        base_commit=base_commit,
        base_tree=base_tree,
        task_brief=task_brief,
        task_id_json=json.dumps(task_id, ensure_ascii=False),
        base_commit_json=json.dumps(base_commit),
        base_tree_json=json.dumps(base_tree),
    ).encode("utf-8")


def _safe_task_id(value: str, label: str) -> str:
    if not value or value != value.strip() or len(value) > 240 or any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ForecastError(f"{label} must be a nonempty, trimmed identifier without control characters")
    return value


def _is_within(path: Path, directory: Path) -> bool:
    try:
        return os.path.commonpath((os.fspath(path), os.fspath(directory))) == os.fspath(directory)
    except ValueError:
        return False


def _require_private_directory(path: Path, label: str) -> Path:
    try:
        info = path.stat()
    except OSError as exc:
        raise ForecastError(f"{label} directory is unavailable") from exc
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) & 0o077:
        raise ForecastError(f"{label} directory must be owned by the current user and private (mode 0700 or stricter)")
    return path.resolve()


def _read_private_input(path: Path, label: str, limit: int) -> bytes:
    try:
        info = path.lstat()
    except OSError as exc:
        raise ForecastError(f"cannot read {label}") from exc
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) & 0o077:
        raise ForecastError(f"{label} must be a current-user-owned private regular file")
    _require_private_directory(path.parent, f"{label} parent")
    try:
        with path.open("rb") as stream:
            data = stream.read(limit + 1)
    except OSError as exc:
        raise ForecastError(f"cannot read {label}") from exc
    if len(data) > limit:
        raise ForecastError(f"{label} exceeds the size limit")
    return data


def _require_external_path(path: Path, repo_root: Path, label: str) -> None:
    resolved = path.resolve(strict=False)
    if _is_within(resolved, repo_root):
        raise ForecastError(f"{label} must be outside the pinned source repository")


def _git(repo: Path, args: list[str], *, output_limit: int = MAX_TREE_BYTES) -> bytes:
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": tempfile.gettempdir(),
        "LC_ALL": "C",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_OPTIONAL_LOCKS": "0",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_NO_REPLACE_OBJECTS": "1",
        "GIT_NO_LAZY_FETCH": "1",
    }
    try:
        result = subprocess.run(
            ["git", "-C", os.fspath(repo), "-c", "core.quotepath=false", *args],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=env,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ForecastError("a read-only pinned-tree Git query failed") from exc
    if result.returncode != 0 or len(result.stdout) > output_limit:
        raise ForecastError("a read-only pinned-tree Git query failed or exceeded its output limit")
    return result.stdout


def _resolve_pin(repo_arg: Path, base_commit: str) -> tuple[Path, str, bytes, dict[str, dict[str, str]]]:
    if not OBJECT_ID_RE.fullmatch(base_commit):
        raise ForecastError("base commit must be a full lowercase Git object ID")
    try:
        repo_root = repo_arg.resolve(strict=True)
    except OSError as exc:
        raise ForecastError("source repository is unavailable") from exc
    if not repo_root.is_dir():
        raise ForecastError("source repository must be a directory")
    resolved_commit = _git(repo_root, ["rev-parse", "--verify", "--end-of-options", f"{base_commit}^{{commit}}"], output_limit=256).decode("ascii", "strict").strip()
    if resolved_commit != base_commit:
        raise ForecastError("base commit does not resolve to the supplied full commit ID")
    tree_id = _git(repo_root, ["rev-parse", "--verify", "--end-of-options", f"{base_commit}^{{tree}}"], output_limit=256).decode("ascii", "strict").strip()
    if not OBJECT_ID_RE.fullmatch(tree_id):
        raise ForecastError("pinned commit has an invalid tree ID")
    raw_tree = _git(repo_root, ["ls-tree", "-rz", "--full-tree", base_commit])
    entries: dict[str, dict[str, str]] = {}
    for record in raw_tree.split(b"\0"):
        if not record:
            continue
        try:
            metadata, raw_path = record.split(b"\t", 1)
            mode, object_type, object_id = metadata.decode("ascii").split(" ")
            path = raw_path.decode("utf-8", "strict")
        except (ValueError, UnicodeDecodeError) as exc:
            raise ForecastError("pinned tree contains an unsupported path or Git record") from exc
        if _canonical_repo_path(path) is None:
            continue
        entries[path] = {"mode": mode, "type": object_type, "oid": object_id}
    return repo_root, tree_id, raw_tree, entries


def _strict_metadata_json(raw: bytes, label: str) -> dict[str, Any]:
    try:
        value = json.loads(raw.decode("utf-8", "strict"), object_pairs_hook=_duplicate_rejecting_object)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ForecastError(f"{label} is not valid UTF-8 JSON") from exc
    if type(value) is not dict:
        raise ForecastError(f"{label} must be a JSON object")
    return value


def _git_sha1_object(kind: str, data: bytes) -> str:
    header = f"{kind} {len(data)}\0".encode("ascii")
    return hashlib.sha1(header + data).hexdigest()


def _read_snapshot_file(path: Path, expected_mode: int) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise ForecastError("snapshot contains an unreadable file or symlink") from exc
    try:
        before = os.fstat(fd)
        if not stat.S_ISREG(before.st_mode) or before.st_uid != os.getuid() or stat.S_IMODE(before.st_mode) != expected_mode:
            raise ForecastError("snapshot file mode or owner differs from the staged regular-file metadata")
        if before.st_size > MAX_SNAPSHOT_FILE_BYTES:
            raise ForecastError("snapshot file exceeds the per-file byte limit")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            data = stream.read(MAX_SNAPSHOT_FILE_BYTES + 1)
        after = os.fstat(fd)
        if len(data) != before.st_size or len(data) > MAX_SNAPSHOT_FILE_BYTES:
            raise ForecastError("snapshot file changed or exceeded its byte limit while being read")
        if (before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
            after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns
        ):
            raise ForecastError("snapshot file changed while being read")
        return data
    finally:
        os.close(fd)


def _resolve_snapshot(
    snapshot_arg: Path,
    tree_manifest_path: Path,
    base_provenance_path: Path,
) -> tuple[str, str, dict[str, dict[str, str]], dict[str, bytes], dict[str, Any]]:
    try:
        root_stat = snapshot_arg.lstat()
        snapshot_root = snapshot_arg.resolve(strict=True)
    except OSError as exc:
        raise ForecastError("local snapshot root is unavailable") from exc
    if (
        stat.S_ISLNK(root_stat.st_mode)
        or not stat.S_ISDIR(root_stat.st_mode)
        or root_stat.st_uid != os.getuid()
        or stat.S_IMODE(root_stat.st_mode) != SNAPSHOT_DIRECTORY_MODE
    ):
        raise ForecastError("snapshot root must be a current-user-owned read-only 0555 directory")
    _require_private_directory(snapshot_root.parent, "snapshot parent")
    _require_external_path(tree_manifest_path, snapshot_root, "tree manifest")
    _require_external_path(base_provenance_path, snapshot_root, "base provenance")
    manifest_raw = _read_private_input(tree_manifest_path, "snapshot tree manifest", MAX_STAGING_METADATA_BYTES)
    provenance_raw = _read_private_input(base_provenance_path, "snapshot base provenance", MAX_PLAN_BYTES)
    manifest = _strict_metadata_json(manifest_raw, "snapshot tree manifest")
    provenance = _strict_metadata_json(provenance_raw, "snapshot base provenance")

    base_commit = provenance.get("commit")
    tree_id = manifest.get("sha")
    if type(base_commit) is not str or not re.fullmatch(r"[0-9a-f]{40}", base_commit):
        raise ForecastError("staging provenance must pin a full SHA-1 commit ID")
    if type(tree_id) is not str or not re.fullmatch(r"[0-9a-f]{40}", tree_id):
        raise ForecastError("staging tree manifest must pin a full SHA-1 tree ID")
    if (
        provenance.get("match") is not True
        or provenance.get("tree") != tree_id
        or provenance.get("expected_tree") != tree_id
    ):
        raise ForecastError("staging commit/tree provenance does not match the recursive tree manifest")
    if manifest.get("truncated") is not False or type(manifest.get("tree")) is not list:
        raise ForecastError("snapshot tree manifest must be complete and recursive")
    if len(manifest["tree"]) > MAX_SNAPSHOT_ENTRIES:
        raise ForecastError("snapshot manifest exceeds the entry limit")

    staged: dict[str, dict[str, str]] = {}
    for item in manifest["tree"]:
        if type(item) is not dict or not {"path", "mode", "type", "sha"}.issubset(item):
            raise ForecastError("snapshot tree entries must include path, mode, type, and sha")
        path = item["path"]
        mode = item["mode"]
        kind = item["type"]
        oid = item["sha"]
        if _canonical_repo_path(path) is None or len(path.split("/")) > 128 or ".git" in path.split("/"):
            raise ForecastError("snapshot manifest contains a noncanonical or over-deep path")
        if path in staged:
            raise ForecastError("snapshot manifest contains duplicate paths")
        if type(oid) is not str or not re.fullmatch(r"[0-9a-f]{40}", oid):
            raise ForecastError("snapshot manifest contains an invalid Git SHA-1 object ID")
        if kind == "tree" and mode == "040000":
            pass
        elif kind == "blob" and mode in ("100644", "100755"):
            pass
        else:
            raise ForecastError("snapshot manifest contains a symlink, gitlink, or unsupported mode")
        staged[path] = {"mode": mode, "type": kind, "oid": oid}

    for path, item in staged.items():
        parents = path.split("/")[:-1]
        for depth in range(1, len(parents) + 1):
            parent = "/".join(parents[:depth])
            parent_item = staged.get(parent)
            if parent_item is None or parent_item["type"] != "tree":
                raise ForecastError("snapshot manifest omits a parent directory")

    actual: dict[str, dict[str, Any]] = {}
    blobs: dict[str, bytes] = {}
    total_bytes = 0

    def scan(directory: Path, prefix: str = "") -> None:
        nonlocal total_bytes
        try:
            before_directory = directory.lstat()
        except OSError as exc:
            raise ForecastError("cannot inspect snapshot directory metadata") from exc
        if (
            not stat.S_ISDIR(before_directory.st_mode)
            or before_directory.st_uid != os.getuid()
            or stat.S_IMODE(before_directory.st_mode) != SNAPSHOT_DIRECTORY_MODE
        ):
            raise ForecastError("snapshot directories must be current-user-owned read-only 0555 directories")
        try:
            with os.scandir(directory) as iterator:
                children = sorted(iterator, key=lambda item: item.name)
        except OSError as exc:
            raise ForecastError("cannot enumerate the complete snapshot tree") from exc
        for child in children:
            path = f"{prefix}/{child.name}" if prefix else child.name
            if _canonical_repo_path(path) is None or len(path.split("/")) > 128 or ".git" in path.split("/"):
                raise ForecastError("snapshot contains a noncanonical path")
            try:
                info = child.stat(follow_symlinks=False)
            except OSError as exc:
                raise ForecastError("cannot inspect snapshot entry metadata") from exc
            if stat.S_ISLNK(info.st_mode):
                raise ForecastError("snapshot contains a symlink")
            if len(actual) >= MAX_SNAPSHOT_ENTRIES:
                raise ForecastError("snapshot exceeds the entry limit")
            if stat.S_ISDIR(info.st_mode):
                actual[path] = {"mode": "040000", "type": "tree", "oid": ""}
                scan(Path(child.path), path)
                continue
            if not stat.S_ISREG(info.st_mode):
                raise ForecastError("snapshot contains a non-regular filesystem entry")
            local_mode = stat.S_IMODE(info.st_mode)
            mode = SNAPSHOT_FILE_MODE_MAP.get(local_mode)
            if mode is None:
                raise ForecastError("snapshot regular files must have fixed read-only 0444 or 0555 modes")
            data = _read_snapshot_file(Path(child.path), local_mode)
            total_bytes += len(data)
            if total_bytes > MAX_SNAPSHOT_TOTAL_BYTES:
                raise ForecastError("snapshot exceeds the total byte limit")
            oid = _git_sha1_object("blob", data)
            actual[path] = {"mode": mode, "type": "blob", "oid": oid}
            blobs[path] = data
        try:
            after_directory = directory.lstat()
        except OSError as exc:
            raise ForecastError("snapshot directory changed while being read") from exc
        if (
            before_directory.st_ino,
            before_directory.st_size,
            before_directory.st_mtime_ns,
            before_directory.st_ctime_ns,
        ) != (
            after_directory.st_ino,
            after_directory.st_size,
            after_directory.st_mtime_ns,
            after_directory.st_ctime_ns,
        ):
            raise ForecastError("snapshot directory changed while being read")

    scan(snapshot_root)
    if set(actual) != set(staged):
        raise ForecastError("snapshot filesystem paths do not exactly match the complete staging manifest")
    for path, item in staged.items():
        found = actual[path]
        if (found["mode"], found["type"]) != (item["mode"], item["type"]):
            raise ForecastError("snapshot entry type or executable mode differs from the staging manifest")
        if item["type"] == "blob" and found["oid"] != item["oid"]:
            raise ForecastError("snapshot file bytes do not match the pinned Git blob object ID")

    children_by_directory: dict[str, list[str]] = {"": []}
    for path, item in staged.items():
        parent = path.rpartition("/")[0]
        children_by_directory.setdefault(parent, []).append(path)
        if item["type"] == "tree":
            children_by_directory.setdefault(path, [])

    computed_directory_ids: dict[str, str] = {}

    def compute_tree(directory: str) -> str:
        records = []
        for child_path in children_by_directory.get(directory, []):
            item = staged[child_path]
            name = child_path.rsplit("/", 1)[-1].encode("utf-8")
            is_tree = item["type"] == "tree"
            oid = compute_tree(child_path) if is_tree else item["oid"]
            if is_tree and oid != item["oid"]:
                raise ForecastError("snapshot subtree hash differs from the staging manifest")
            tree_mode = "40000" if is_tree else item["mode"]
            records.append((name + (b"/" if is_tree else b"\0"), name, tree_mode, oid))
        body = b"".join(mode.encode("ascii") + b" " + name + b"\0" + bytes.fromhex(oid) for _, name, mode, oid in sorted(records))
        oid = _git_sha1_object("tree", body)
        if directory:
            computed_directory_ids[directory] = oid
        return oid

    computed_tree = compute_tree("")
    if computed_tree != tree_id:
        raise ForecastError("snapshot bytes and modes do not produce the pinned Git tree ID")

    entries = {
        path: item
        for path, item in staged.items()
        if item["type"] == "blob"
    }
    inventory = [
        {
            "path": path,
            "mode": staged[path]["mode"],
            "type": staged[path]["type"],
            "oid": computed_directory_ids[path] if staged[path]["type"] == "tree" else actual[path]["oid"],
        }
        for path in sorted(staged)
    ]
    comparison_listing = b"".join(
        f"{item['mode']} {item['type']} {item['oid']}\t{path}".encode("utf-8") + b"\0"
        for path, item in sorted(entries.items(), key=lambda pair: pair[0].encode("utf-8"))
    )
    metadata = {
        "source_transport": "verified_local_snapshot",
        "commit_object_verified": False,
        "tree_identity_verified_from_snapshot_bytes": True,
        "tree_manifest_sha256": _sha256(manifest_raw),
        "tree_manifest_base64": base64.b64encode(manifest_raw).decode("ascii"),
        "base_provenance_sha256": _sha256(provenance_raw),
        "base_provenance_base64": base64.b64encode(provenance_raw).decode("ascii"),
        "snapshot_inventory_sha256": _sha256(_canonical_json_bytes(inventory)),
        "comparison_path_inventory_sha256": _sha256(comparison_listing),
        "snapshot_file_count": sum(item["type"] == "blob" for item in staged.values()),
        "snapshot_directory_count": sum(item["type"] == "tree" for item in staged.values()),
        "snapshot_bytes": total_bytes,
    }
    return base_commit, tree_id, entries, blobs, metadata


def _canonical_repo_path(value: Any) -> str | None:
    if type(value) is not str or not value or "\\" in value or "\0" in value:
        return None
    if value.startswith("/") or value.endswith("/") or unicodedata.normalize("NFC", value) != value:
        return None
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        return None
    parts = value.split("/")
    if any(part in ("", ".", "..") for part in parts):
        return None
    return value


def _parse_plan(raw: bytes, *, task_id: str, base_commit: str, base_tree: str) -> dict[str, Any]:
    if not raw or raw.startswith(b"\xef\xbb\xbf"):
        raise ForecastError("planner output must be compact UTF-8 JSON without a BOM")
    try:
        value = json.loads(raw.decode("utf-8", "strict"), object_pairs_hook=_duplicate_rejecting_object, parse_constant=lambda _: (_ for _ in ()).throw(ForecastError("planner JSON contains a non-finite number")))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ForecastError("planner output is not valid UTF-8 JSON") from exc
    if type(value) is not dict or list(value) != ["schema", "task_id", "base_commit", "base_tree", "status", "predictions"]:
        raise ForecastError("planner output has unknown, missing, or misordered top-level fields")
    if value["schema"] != SCHEMA or value["task_id"] != task_id or value["base_commit"] != base_commit or value["base_tree"] != base_tree:
        raise ForecastError("planner output schema, task ID, or pinned base does not match the command")
    status = value["status"]
    predictions = value["predictions"]
    if status not in ("PREDICTIONS", "ABSTAIN") or type(predictions) is not list:
        raise ForecastError("planner status or predictions field is invalid")
    if len(predictions) > MAX_PATHS_PER_SIDE:
        raise ForecastError("planner output exceeds the per-side path limit")
    if (status == "PREDICTIONS" and not predictions) or (status == "ABSTAIN" and predictions):
        raise ForecastError("PREDICTIONS requires paths and ABSTAIN requires an empty path list")
    previous_path = ""
    for prediction in predictions:
        if type(prediction) is not dict or list(prediction) != ["path", "symbols"]:
            raise ForecastError("each prediction must contain exactly path and symbols")
        path = _canonical_repo_path(prediction["path"])
        symbols = prediction["symbols"]
        if path is None or path <= previous_path:
            raise ForecastError("predicted paths must be canonical, unique, and sorted")
        previous_path = path
        if type(symbols) is not list or len(symbols) > MAX_SYMBOLS_PER_PATH:
            raise ForecastError("symbols must be a list within the per-path limit")
        previous_symbol = ""
        for symbol in symbols:
            if type(symbol) is not str or not SYMBOL_RE.fullmatch(symbol) or symbol <= previous_symbol:
                raise ForecastError("symbols must be distinct dotted identifiers in sorted order")
            previous_symbol = symbol
    try:
        canonical = _canonical_json_bytes(value)
    except (TypeError, ValueError) as exc:
        raise ForecastError("planner output cannot be serialized canonically") from exc
    if canonical != raw:
        raise ForecastError("planner output must use the exact compact JSON representation")
    return value


def _python_defined_symbols(source: bytes) -> set[str]:
    tree = ast.parse(source.decode("utf-8", "strict"))
    names: set[str] = set()

    def targets(node: ast.AST) -> list[str]:
        found: list[str] = []
        if isinstance(node, ast.Name):
            found.append(node.id)
        elif isinstance(node, (ast.Tuple, ast.List)):
            for item in node.elts:
                found.extend(targets(item))
        return found

    def collect(body: list[ast.stmt], prefix: str) -> None:
        for node in body:
            if isinstance(node, ast.ClassDef):
                qualified = f"{prefix}.{node.name}" if prefix else node.name
                names.add(qualified)
                collect(node.body, qualified)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                names.add(f"{prefix}.{node.name}" if prefix else node.name)
            elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                assigned = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in assigned:
                    for name in targets(target):
                        names.add(f"{prefix}.{name}" if prefix else name)

    collect(tree.body, "")
    return names


def _read_git_blob(repo: Path, entry: dict[str, str]) -> bytes:
    size = int(_git(repo, ["cat-file", "-s", entry["oid"]], output_limit=128).decode("ascii").strip())
    if size > MAX_SOURCE_BYTES:
        raise SourceTooLargeError("source blob exceeds the symbol-check byte limit")
    return _git(repo, ["cat-file", "blob", entry["oid"]], output_limit=MAX_SOURCE_BYTES)


def _enrich_predictions(
    plan: dict[str, Any],
    entries: dict[str, dict[str, str]],
    read_blob: Callable[[str, dict[str, str]], bytes],
) -> list[dict[str, Any]]:
    enriched = []
    for prediction in plan["predictions"]:
        path = prediction["path"]
        entry = entries.get(path)
        if entry is None:
            symbols = [{"name": name, "evidence": "PATH_NOT_PRESENT_AT_BASE"} for name in prediction["symbols"]]
            enriched.append({"path": path, "path_evidence": "PLANNED_ADDITION", "symbols": symbols})
            continue
        symbols = []
        can_parse_python = path.endswith((".py", ".pyi")) and entry["type"] == "blob" and entry["mode"] in ("100644", "100755")
        definitions: set[str] = set()
        symbol_status = "UNVERIFIED_NON_PYTHON"
        if can_parse_python:
            try:
                source = read_blob(path, entry)
                definitions = _python_defined_symbols(source)
                symbol_status = "AST_CHECKED"
            except SourceTooLargeError:
                symbol_status = "UNVERIFIED_SOURCE_TOO_LARGE"
            except (SyntaxError, UnicodeDecodeError):
                symbol_status = "UNVERIFIED_PYTHON_PARSE"
            except (ForecastError, ValueError):
                symbol_status = "UNVERIFIED_SOURCE_READ"
        elif entry["type"] != "blob" or entry["mode"] == "120000":
            symbol_status = "UNVERIFIED_NON_REGULAR_FILE"
        for name in prediction["symbols"]:
            if symbol_status == "AST_CHECKED":
                evidence = "DEFINED_AT_BASE" if name in definitions else "NOT_FOUND_IN_BASE_AST"
            else:
                evidence = symbol_status
            symbols.append({"name": name, "evidence": evidence})
        enriched.append({"path": path, "path_evidence": "EXISTS_AT_BASE", "symbols": symbols})
    return enriched


def _explicit_path_mentions(entries: dict[str, dict[str, str]], brief: bytes) -> list[str]:
    return sorted(path for path in entries if path.encode("utf-8") in brief)


def _risk_comparison(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> dict[str, Any]:
    by_a = {item["path"]: item for item in a}
    by_b = {item["path"]: item for item in b}
    common_paths = sorted(by_a.keys() & by_b.keys())
    common_symbols = []
    for path in common_paths:
        symbols_a = {item["name"]: item["evidence"] for item in by_a[path]["symbols"]}
        symbols_b = {item["name"]: item["evidence"] for item in by_b[path]["symbols"]}
        for name in sorted(symbols_a.keys() & symbols_b.keys()):
            if symbols_a[name] == symbols_b[name] == "DEFINED_AT_BASE":
                common_symbols.append({"path": path, "symbol": name})
    if common_symbols:
        tier, rank = "COMMON_EXISTING_PATH_AND_SYMBOL", 1
    elif common_paths:
        tier, rank = "COMMON_FILE", 2
    else:
        tier, rank = "NO_PREDICTED_OVERLAP", 3
    return {
        "risk_tier": tier,
        "risk_order_rank": rank,
        "common_existing_path_symbols": common_symbols,
        "common_paths": common_paths,
        "common_path_count_tie_breaker": len(common_paths),
        "tie_breaker_rule": "within a risk tier, more common predicted paths ranks higher",
    }


def _wall_time(value: str, label: str) -> str:
    try:
        parsed = Decimal(value)
    except InvalidOperation as exc:
        raise ForecastError(f"{label} must be a finite nonnegative number of seconds") from exc
    if not parsed.is_finite() or parsed < 0 or parsed > Decimal("86400"):
        raise ForecastError(f"{label} must be between 0 and 86400 seconds")
    return format(parsed.normalize(), "f")


def _atomic_create(path: Path, content: bytes) -> None:
    parent = _require_private_directory(path.parent, "sealed result parent")
    destination = parent / path.name
    if destination.exists() or destination.is_symlink():
        raise ForecastError("sealed result already exists; it will not be overwritten")
    fd, temp_name = tempfile.mkstemp(prefix=".plan-overlap-", dir=parent)
    temp_path = Path(temp_name)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "wb", closefd=True) as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temp_path, destination)
        temp_path.unlink()
        dir_fd = os.open(parent, os.O_RDONLY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except FileExistsError as exc:
        raise ForecastError("sealed result already exists; it will not be overwritten") from exc
    finally:
        if temp_path.exists():
            temp_path.unlink()


def _build_seal(args: argparse.Namespace) -> tuple[dict[str, Any], Path]:
    pair_id = _safe_task_id(args.pair_id, "pair ID")
    task_a_id = _safe_task_id(args.task_a_id, "task A ID")
    task_b_id = _safe_task_id(args.task_b_id, "task B ID")
    if task_a_id == task_b_id:
        raise ForecastError("task IDs must be distinct")
    if not args.confirm_solvers_not_started:
        raise ForecastError("the operator must attest that neither solver has started")
    wall_a = _wall_time(args.wall_time_a_seconds, "task A wall time")
    wall_b = _wall_time(args.wall_time_b_seconds, "task B wall time")
    snapshot_root: Path | None = None
    snapshot_blobs: dict[str, bytes] = {}
    if args.repo is not None:
        if args.base_commit is None or args.tree_manifest is not None or args.base_provenance is not None:
            raise ForecastError("Git checkout mode requires --base-commit and does not accept snapshot provenance")
        repo_root, tree_id, raw_tree, entries = _resolve_pin(args.repo, args.base_commit)
        base_commit = args.base_commit
        source_root = repo_root
        source_record: dict[str, Any] = {
            "source_transport": "git_object_database",
            "commit_object_verified": True,
            "tree_identity_verified_from_git_objects": True,
        }
        path_inventory_sha256 = _sha256(raw_tree)

        def read_blob(_path: str, entry: dict[str, str]) -> bytes:
            return _read_git_blob(repo_root, entry)

    else:
        if args.base_commit is not None:
            raise ForecastError("snapshot mode reads its pinned commit from --base-provenance; omit --base-commit")
        if args.snapshot_root is None or args.tree_manifest is None or args.base_provenance is None:
            raise ForecastError("snapshot mode requires --snapshot-root, --tree-manifest, and --base-provenance")
        base_commit, tree_id, entries, snapshot_blobs, source_record = _resolve_snapshot(
            args.snapshot_root, args.tree_manifest, args.base_provenance
        )
        snapshot_root = args.snapshot_root.resolve(strict=True)
        source_root = snapshot_root
        raw_tree = b""
        path_inventory_sha256 = source_record["comparison_path_inventory_sha256"]

        def read_blob(path: str, _entry: dict[str, str]) -> bytes:
            data = snapshot_blobs[path]
            if len(data) > MAX_SOURCE_BYTES:
                raise SourceTooLargeError("source blob exceeds the symbol-check byte limit")
            return data

    input_paths = {
        "planner A": args.planner_a,
        "planner B": args.planner_b,
        "brief A": args.brief_a,
        "brief B": args.brief_b,
    }
    for label, path in input_paths.items():
        _require_external_path(path, source_root, label)
    output_path = args.out.resolve(strict=False)
    _require_external_path(output_path, source_root, "sealed result")
    planner_a_raw = _read_private_input(args.planner_a, "planner A output", MAX_PLAN_BYTES)
    planner_b_raw = _read_private_input(args.planner_b, "planner B output", MAX_PLAN_BYTES)
    brief_a_raw = _read_private_input(args.brief_a, "task A brief", MAX_BRIEF_BYTES)
    brief_b_raw = _read_private_input(args.brief_b, "task B brief", MAX_BRIEF_BYTES)
    try:
        brief_a = brief_a_raw.decode("utf-8", "strict")
        brief_b = brief_b_raw.decode("utf-8", "strict")
    except UnicodeDecodeError as exc:
        raise ForecastError("task briefs must be UTF-8 text") from exc
    plan_a = _parse_plan(planner_a_raw, task_id=task_a_id, base_commit=base_commit, base_tree=tree_id)
    plan_b = _parse_plan(planner_b_raw, task_id=task_b_id, base_commit=base_commit, base_tree=tree_id)
    predictions_a = _enrich_predictions(plan_a, entries, read_blob)
    predictions_b = _enrich_predictions(plan_b, entries, read_blob)
    explicit_a = _explicit_path_mentions(entries, brief_a_raw)
    explicit_b = _explicit_path_mentions(entries, brief_b_raw)
    explicit_common = sorted(set(explicit_a) & set(explicit_b))
    baseline_tier = "COMMON_FILE" if explicit_common else "NO_PREDICTED_OVERLAP"
    source_path = Path(__file__).resolve()
    try:
        implementation_bytes = source_path.read_bytes()
    except OSError as exc:
        raise ForecastError("cannot hash the forecasting implementation") from exc
    rendered_prompt_a = _render_prompt(task_a_id, base_commit, tree_id, brief_a)
    rendered_prompt_b = _render_prompt(task_b_id, base_commit, tree_id, brief_b)
    now = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    result = {
        "schema": SEAL_SCHEMA,
        "protocol_version": 1,
        "pair_id": pair_id,
        "sealed_at_utc": now,
        "seal_attestation": {
            "solvers_started": False,
            "confirmed_by_operator": True,
            "meaning": "operator confirmed this seal was committed before solver instructions were sent",
        },
        "pin": {
            "base_commit": base_commit,
            "base_commit_id_sha256": _id_hash(base_commit),
            "base_tree": tree_id,
            "base_tree_id_sha256": _id_hash(tree_id),
            "source_transport": source_record["source_transport"],
            "commit_object_verified": source_record["commit_object_verified"],
            "git_ls_tree_bytes_sha256": _sha256(raw_tree) if args.repo is not None else None,
            "snapshot_inventory_sha256": source_record.get("snapshot_inventory_sha256"),
        },
        "source": source_record,
        "implementation": {
            "script_sha256": _sha256(implementation_bytes),
            "planner_prompt_template_sha256": _sha256(PLANNER_PROMPT_TEMPLATE.encode("utf-8")),
        },
        "tasks": {
            "a": {
                "task_id": task_a_id,
                "task_id_sha256": _id_hash(task_a_id),
                "wall_time_seconds": wall_a,
                "planner_output_sha256": _sha256(planner_a_raw),
                "planner_output_base64": base64.b64encode(planner_a_raw).decode("ascii"),
                "brief_sha256": _sha256(brief_a_raw),
                "brief_base64": base64.b64encode(brief_a_raw).decode("ascii"),
                "rendered_prompt_sha256": _sha256(rendered_prompt_a),
                "rendered_prompt_base64": base64.b64encode(rendered_prompt_a).decode("ascii"),
                "planner_status": plan_a["status"],
                "predictions": predictions_a,
            },
            "b": {
                "task_id": task_b_id,
                "task_id_sha256": _id_hash(task_b_id),
                "wall_time_seconds": wall_b,
                "planner_output_sha256": _sha256(planner_b_raw),
                "planner_output_base64": base64.b64encode(planner_b_raw).decode("ascii"),
                "brief_sha256": _sha256(brief_b_raw),
                "brief_base64": base64.b64encode(brief_b_raw).decode("ascii"),
                "rendered_prompt_sha256": _sha256(rendered_prompt_b),
                "rendered_prompt_base64": base64.b64encode(rendered_prompt_b).decode("ascii"),
                "planner_status": plan_b["status"],
                "predictions": predictions_b,
            },
        },
        "scoring": {
            "risk_order": ["COMMON_EXISTING_PATH_AND_SYMBOL", "COMMON_FILE", "NO_PREDICTED_OVERLAP"],
            "tie_breaker": "common predicted path count descending within tier",
            "comparison": _risk_comparison(predictions_a, predictions_b),
        },
        "baseline_comparison_inputs": {
            "method_id": "exact_repository_path_substring_overlap_v1",
            "rule": "A pinned-tree path is mentioned if its UTF-8 bytes occur anywhere in that task's exact UTF-8 brief bytes.",
            "path_inventory_sha256": path_inventory_sha256,
            "task_a_brief_sha256": _sha256(brief_a_raw),
            "task_b_brief_sha256": _sha256(brief_b_raw),
            "task_a_explicit_paths": explicit_a[:MAX_BASELINE_PATHS],
            "task_a_explicit_path_count": len(explicit_a),
            "task_a_paths_truncated": len(explicit_a) > MAX_BASELINE_PATHS,
            "task_b_explicit_paths": explicit_b[:MAX_BASELINE_PATHS],
            "task_b_explicit_path_count": len(explicit_b),
            "task_b_paths_truncated": len(explicit_b) > MAX_BASELINE_PATHS,
            "common_explicit_paths": explicit_common[:MAX_BASELINE_PATHS],
            "common_explicit_path_count": len(explicit_common),
            "common_paths_truncated": len(explicit_common) > MAX_BASELINE_PATHS,
            "risk_tier": baseline_tier,
            "outcome_labels_read": False,
        },
    }
    return result, output_path


def combine_command(args: argparse.Namespace) -> int:
    result, output_path = _build_seal(args)
    content = json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False).encode("utf-8") + b"\n"
    _atomic_create(output_path, content)
    print(json.dumps({"sealed": True, "output_sha256": _sha256(content), "risk_tier": result["scoring"]["comparison"]["risk_tier"], "risk_order_rank": result["scoring"]["comparison"]["risk_order_rank"]}, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    combine = subparsers.add_parser("combine", help="validate, score, and privately seal two recorded planner outputs")
    source = combine.add_mutually_exclusive_group(required=True)
    source.add_argument("--repo", type=Path, help="read-only Git checkout containing the pinned commit object")
    source.add_argument("--snapshot-root", type=Path, help="read-only extracted snapshot directory without .git")
    combine.add_argument("--base-commit", help="full lowercase commit object ID, required with --repo")
    combine.add_argument("--tree-manifest", type=Path, help="complete recursive GitHub tree JSON, required with --snapshot-root")
    combine.add_argument("--base-provenance", type=Path, help="private staging base-check JSON, required with --snapshot-root")
    combine.add_argument("--pair-id", required=True)
    combine.add_argument("--task-a-id", required=True)
    combine.add_argument("--task-b-id", required=True)
    combine.add_argument("--planner-a", type=Path, required=True)
    combine.add_argument("--planner-b", type=Path, required=True)
    combine.add_argument("--brief-a", type=Path, required=True)
    combine.add_argument("--brief-b", type=Path, required=True)
    combine.add_argument("--wall-time-a-seconds", required=True, help="operator-recorded planner A wall time")
    combine.add_argument("--wall-time-b-seconds", required=True, help="operator-recorded planner B wall time")
    combine.add_argument("--out", type=Path, required=True, help="new private result path; existing files are never replaced")
    combine.add_argument("--confirm-solvers-not-started", action="store_true", help="attest that no solver instruction has been sent")
    combine.set_defaults(func=combine_command)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (ForecastError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
