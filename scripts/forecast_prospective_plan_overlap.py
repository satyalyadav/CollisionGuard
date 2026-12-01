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
from typing import Any


SCHEMA = "collisionguard-plan-v1"
SEAL_SCHEMA = "collisionguard-plan-overlap-seal-v1"
MAX_PLAN_BYTES = 64 * 1024
MAX_BRIEF_BYTES = 1024 * 1024
MAX_TREE_BYTES = 64 * 1024 * 1024
MAX_SOURCE_BYTES = 2 * 1024 * 1024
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


def _enrich_predictions(plan: dict[str, Any], entries: dict[str, dict[str, str]], repo: Path) -> list[dict[str, Any]]:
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
                size = int(_git(repo, ["cat-file", "-s", entry["oid"]], output_limit=128).decode("ascii").strip())
                if size > MAX_SOURCE_BYTES:
                    symbol_status = "UNVERIFIED_SOURCE_TOO_LARGE"
                else:
                    source = _git(repo, ["cat-file", "blob", entry["oid"]], output_limit=MAX_SOURCE_BYTES)
                    try:
                        definitions = _python_defined_symbols(source)
                        symbol_status = "AST_CHECKED"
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
    repo_root, tree_id, raw_tree, entries = _resolve_pin(args.repo, args.base_commit)
    input_paths = {
        "planner A": args.planner_a,
        "planner B": args.planner_b,
        "brief A": args.brief_a,
        "brief B": args.brief_b,
    }
    for label, path in input_paths.items():
        _require_external_path(path, repo_root, label)
    output_path = args.out.resolve(strict=False)
    _require_external_path(output_path, repo_root, "sealed result")
    planner_a_raw = _read_private_input(args.planner_a, "planner A output", MAX_PLAN_BYTES)
    planner_b_raw = _read_private_input(args.planner_b, "planner B output", MAX_PLAN_BYTES)
    brief_a_raw = _read_private_input(args.brief_a, "task A brief", MAX_BRIEF_BYTES)
    brief_b_raw = _read_private_input(args.brief_b, "task B brief", MAX_BRIEF_BYTES)
    try:
        brief_a = brief_a_raw.decode("utf-8", "strict")
        brief_b = brief_b_raw.decode("utf-8", "strict")
    except UnicodeDecodeError as exc:
        raise ForecastError("task briefs must be UTF-8 text") from exc
    plan_a = _parse_plan(planner_a_raw, task_id=task_a_id, base_commit=args.base_commit, base_tree=tree_id)
    plan_b = _parse_plan(planner_b_raw, task_id=task_b_id, base_commit=args.base_commit, base_tree=tree_id)
    predictions_a = _enrich_predictions(plan_a, entries, repo_root)
    predictions_b = _enrich_predictions(plan_b, entries, repo_root)
    explicit_a = _explicit_path_mentions(entries, brief_a_raw)
    explicit_b = _explicit_path_mentions(entries, brief_b_raw)
    explicit_common = sorted(set(explicit_a) & set(explicit_b))
    baseline_tier = "COMMON_FILE" if explicit_common else "NO_PREDICTED_OVERLAP"
    source_path = Path(__file__).resolve()
    try:
        implementation_bytes = source_path.read_bytes()
    except OSError as exc:
        raise ForecastError("cannot hash the forecasting implementation") from exc
    rendered_prompt_a = _render_prompt(task_a_id, args.base_commit, tree_id, brief_a)
    rendered_prompt_b = _render_prompt(task_b_id, args.base_commit, tree_id, brief_b)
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
            "base_commit": args.base_commit,
            "base_commit_id_sha256": _id_hash(args.base_commit),
            "base_tree": tree_id,
            "base_tree_id_sha256": _id_hash(tree_id),
            "git_ls_tree_bytes_sha256": _sha256(raw_tree),
        },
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
            "path_inventory_sha256": _sha256(raw_tree),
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
    combine.add_argument("--repo", type=Path, required=True, help="read-only local repository containing the pinned Git object")
    combine.add_argument("--base-commit", required=True, help="full lowercase commit object ID pinned before planning")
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
