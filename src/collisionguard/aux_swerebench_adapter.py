"""Verified adapter from the private acquisition manifest to a ranker stage.

The acquisition worker writes ``collisionguard-aux-swe-rebench-manifest-v1``;
the frozen ranker expects ``aux-swerebench-dev-manifest-v1``. This module
verifies the acquisition pins and maps only complete assigned rows. It never
fills a missing row and never manufactures a task to satisfy 64/32.

The derived stage is private. It contains the task text and changed paths that
the frozen ranker needs, so it must stay under the private acquisition
directory. The public experiment output remains aggregate only.
"""

from __future__ import annotations

import hashlib
import json
import os
import stat
import unicodedata
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

ACQUISITION_SCHEMA = "collisionguard-aux-swe-rebench-manifest-v1"
DERIVED_SCHEMA = "aux-swerebench-dev-manifest-v1"
ASSIGNED_FIT = 64
ASSIGNED_CHECK = 32
ASSIGNED_TOTAL = ASSIGNED_FIT + ASSIGNED_CHECK
MIN_CHECK = 16

SOURCE_SUFFIXES = {
    ".py": "Python", ".pyx": "Python", ".pyi": "Python",
    ".js": "JavaScript", ".jsx": "JavaScript",
    ".ts": "TypeScript", ".tsx": "TypeScript",
    ".go": "Go", ".rs": "Rust", ".java": "Java", ".kt": "Kotlin",
    ".rb": "Ruby", ".php": "PHP", ".c": "C", ".h": "C",
    ".cc": "C++", ".cpp": "C++", ".hpp": "C++", ".cs": "C#",
    ".swift": "Swift", ".scala": "Scala", ".m": "Objective-C",
    ".r": "R", ".jl": "Julia", ".lua": "Lua", ".sh": "Shell",
    ".pl": "Perl", ".ex": "Elixir", ".exs": "Elixir",
}


class AdapterError(ValueError):
    """The acquisition stage or a derived stage failed verification."""


def canonical_bytes(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tree_digest(paths) -> str:
    """The frozen ranker's tree inventory digest."""
    return sha256_bytes("\n".join(sorted(paths)).encode("utf-8"))


def canonical_path(value) -> str | None:
    """Match the approved canonical repository-relative path validator."""
    if type(value) is not str or not value or "\\" in value or "\0" in value:
        return None
    if value.startswith("/") or value.endswith("/"):
        return None
    if unicodedata.normalize("NFC", value) != value:
        return None
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        return None
    parts = value.split("/")
    if any(part in ("", ".", "..") for part in parts):
        return None
    return value


def safe_relative_path(value, label: str) -> str:
    path = canonical_path(value)
    if path is None:
        raise AdapterError(f"{label} is not a safe relative path")
    return path


def infer_language(paths) -> str:
    counts: dict[str, int] = {}
    for path in paths:
        language = SOURCE_SUFFIXES.get(PurePosixPath(path).suffix.lower())
        if language:
            counts[language] = counts.get(language, 0) + 1
    if not counts:
        return "unknown"
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]


def _load_json(path) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AdapterError(f"cannot read JSON: {path}") from exc


def _self_digest(document: dict, field: str, extra_fields=()) -> str:
    body = {key: value for key, value in document.items()
            if key != field and key not in extra_fields}
    return sha256_bytes(canonical_bytes(body))


def verify_self_digest(document: dict, field: str, label: str,
                       extra_fields=()) -> str:
    expected = document.get(field)
    if not isinstance(expected, str) or not expected:
        raise AdapterError(f"{label} has no {field}")
    if _self_digest(document, field, extra_fields) != expected:
        # The freeze checkpoint included the staged JSONL digest in the file
        # but hashed the payload before adding it.
        if field == "checkpoint_sha256" and _self_digest(
                document, field, tuple(extra_fields) + ("staged_jsonl_sha256",)
        ) == expected:
            return expected
        raise AdapterError(f"{label} {field} does not match its payload")
    return expected


def _roles(manifest: dict) -> dict:
    roles = manifest.get("roles", manifest.get("role_counts"))
    if not isinstance(roles, dict):
        raise AdapterError("acquisition manifest has no role counts")
    return {str(key): int(value) for key, value in roles.items()}


def _row_changed_paths(row: dict) -> list[str] | None:
    changed = row.get("changed_paths")
    if changed is not None:
        if not isinstance(changed, list):
            return None
        return list(changed)
    in_base = row.get("in_base_target_paths")
    out_base = row.get("out_of_base_target_paths")
    if isinstance(in_base, list) and isinstance(out_base, list):
        return list(in_base) + list(out_base)
    return None


def _usable(row: dict) -> tuple[dict | None, str | None]:
    role = row.get("role")
    if role not in ("fit", "task_localization_check"):
        return None, "unknown_role"
    split = "fit" if role == "fit" else "check"
    if row.get("split") not in (None, split):
        return None, "split_role_mismatch"
    if row.get("tree_status") != "complete":
        return None, "tree_not_complete"
    paths = row.get("blob_paths")
    if not isinstance(paths, list) or not paths:
        return None, "tree_inventory_missing"
    if any(canonical_path(path) is None for path in paths):
        return None, "tree_inventory_invalid"
    if len(paths) != len(set(paths)):
        return None, "tree_inventory_duplicate"
    tree_paths = sorted(paths)
    expected_blob_digest = sha256_bytes(canonical_bytes(tree_paths))
    if row.get("blob_paths_sha256") != expected_blob_digest:
        return None, "tree_inventory_digest_mismatch"
    prompt = row.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        return None, "prompt_missing"
    prompt_status = row.get("prompt_status")
    if prompt_status in ("not_read", None):
        return None, "prompt_not_read"
    if row.get("reference_patch_status") not in (None, "usable"):
        return None, "reference_patch_unusable"
    changed = _row_changed_paths(row)
    if changed is None:
        return None, "changed_paths_not_materialized"
    normalized = []
    for value in changed:
        path = canonical_path(value)
        if path is None:
            return None, "changed_path_invalid"
        normalized.append(path)
    changed_paths = sorted(set(normalized))
    if not changed_paths:
        return None, "changed_paths_empty"
    base_commit = row.get("base_commit")
    repo = row.get("repo")
    instance = row.get("instance_id")
    if not all(isinstance(value, str) and value
               for value in (base_commit, repo, instance)):
        return None, "identity_missing"
    language = row.get("language")
    if not isinstance(language, str) or not language.strip():
        language = infer_language(tree_paths)
    return {
        "task_id": instance,
        "split": split,
        "repo": repo,
        "base_commit": base_commit,
        "tree_sha256": tree_digest(tree_paths),
        "tree_paths": tree_paths,
        "task_text": prompt,
        "changed_paths": changed_paths,
        "language": language,
    }, None


def read_acquisition(stage, manifest_path, manifest_sha256) -> dict:
    """Verify the acquisition manifest and return its rows and pins."""
    stage = Path(stage)
    if not stage.is_dir():
        raise AdapterError("acquisition stage directory is missing")
    manifest_file = Path(manifest_path)
    raw = manifest_file.read_bytes()
    actual_manifest = sha256_bytes(raw)
    if not manifest_sha256 or actual_manifest != manifest_sha256:
        raise AdapterError("acquisition manifest SHA-256 does not match the pin")
    try:
        manifest = json.loads(raw.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise AdapterError("acquisition manifest is not JSON") from exc
    if manifest.get("schema") != ACQUISITION_SCHEMA:
        raise AdapterError("unexpected acquisition manifest schema")
    for key in ("selection_sha256", "protocol_sha256", "checkpoint_sha256",
                "staged_jsonl_sha256", "request_count_including_prior",
                "prompt_or_patch_values_read"):
        if key not in manifest:
            raise AdapterError(f"acquisition manifest missing {key}")
    if manifest["prompt_or_patch_values_read"] is not True:
        raise AdapterError("acquisition has not read prompt and patch values")
    roles = _roles(manifest)
    if roles != {"fit": ASSIGNED_FIT,
                 "task_localization_check": ASSIGNED_CHECK}:
        raise AdapterError("acquisition role counts are not 64 fit and 32 check")

    staged_file = stage / "staged.jsonl"
    if not staged_file.is_file():
        raise AdapterError("acquisition staged rows are missing")
    staged_sha = sha256_file(staged_file)
    if staged_sha != manifest["staged_jsonl_sha256"]:
        raise AdapterError("acquisition staged rows SHA-256 mismatch")

    checkpoint_file = stage / "checkpoint.json"
    checkpoint = _load_json(checkpoint_file)
    checkpoint_sha = verify_self_digest(
        checkpoint, "checkpoint_sha256", "acquisition checkpoint",
        extra_fields=("staged_jsonl_sha256",))
    if checkpoint_sha != manifest["checkpoint_sha256"]:
        raise AdapterError("acquisition checkpoint does not match the manifest")

    selection = _load_json(stage / "frozen-selection.json")
    selection_sha = verify_self_digest(
        selection, "selection_sha256", "frozen selection")
    if selection_sha != manifest["selection_sha256"]:
        raise AdapterError("frozen selection does not match the manifest")

    protocol = _load_json(stage / "protocol.json")
    protocol_sha = verify_self_digest(
        protocol, "protocol_sha256", "acquisition protocol")
    if protocol_sha != manifest["protocol_sha256"]:
        raise AdapterError("acquisition protocol does not match the manifest")
    if protocol.get("selection_sha256") != selection_sha:
        raise AdapterError("protocol and selection digests disagree")

    exclusion = _load_json(stage / "exclusion-set.json")
    exclusion_sha = verify_self_digest(
        exclusion, "sha256", "acquisition exclusion set")
    if protocol.get("exclusion_set_sha256") != exclusion_sha:
        raise AdapterError("protocol and exclusion digests disagree")
    if manifest.get("exclusion_set_sha256") not in (None, exclusion_sha):
        raise AdapterError("manifest and exclusion digests disagree")

    rows = []
    with staged_file.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise AdapterError(
                    f"acquisition row {number} is not JSON") from exc
    if len(rows) != ASSIGNED_TOTAL:
        raise AdapterError("acquisition stage does not contain 96 assigned rows")
    if [row.get("rank") for row in rows] != list(range(1, 97)):
        raise AdapterError("acquisition ranks are not exactly 1..96")
    if len({row.get("repo") for row in rows}) != ASSIGNED_TOTAL:
        raise AdapterError("acquisition repositories are not distinct")
    selected = selection.get("selected")
    if not isinstance(selected, list) or len(selected) != ASSIGNED_TOTAL:
        raise AdapterError("frozen selection does not contain 96 rows")
    for row, frozen in zip(rows, selected):
        for key in ("rank", "role", "repo", "instance_id", "base_commit"):
            if row.get(key) != frozen.get(key):
                raise AdapterError(f"acquisition row does not match frozen {key}")
    excluded = exclusion.get("repositories")
    if not isinstance(excluded, list):
        raise AdapterError("exclusion set has no repository list")
    excluded_set = {value.casefold() for value in excluded
                    if isinstance(value, str)}
    if {row["repo"].casefold() for row in rows} & excluded_set:
        raise AdapterError("an assigned repository is in the exclusion set")
    return {
        "manifest": manifest,
        "manifest_sha256": actual_manifest,
        "staged_sha256": staged_sha,
        "checkpoint_sha256": checkpoint_sha,
        "selection_sha256": selection_sha,
        "protocol_sha256": protocol_sha,
        "exclusion_sha256": exclusion_sha,
        "excluded_repositories": sorted(excluded_set),
        "rows": rows,
    }


def adapt(acquisition: dict) -> dict:
    """Map complete assigned rows and record genuine attrition."""
    usable = []
    attrition = []
    for row in acquisition["rows"]:
        mapped, reason = _usable(row)
        if mapped is None:
            attrition.append({"role": row.get("role"), "reason": reason})
        else:
            usable.append(mapped)
    fit = [row for row in usable if row["split"] == "fit"]
    check = [row for row in usable if row["split"] == "check"]
    if len(check) < MIN_CHECK:
        raise AdapterError(
            "check attrition is below the 16-task gate: "
            f"{len(check)} of {ASSIGNED_CHECK} check rows are usable")
    if not fit:
        raise AdapterError("no usable fit row")
    if len(fit) > ASSIGNED_FIT:
        raise AdapterError("more usable fit rows than assigned")
    assigned_repositories = {
        row["repo"].casefold() for row in acquisition["rows"]}
    fit_repositories = {row["repo"].casefold() for row in fit}
    check_repositories = {row["repo"].casefold() for row in check}
    if fit_repositories & check_repositories:
        raise AdapterError("fit and check repositories overlap")
    usable_repositories = fit_repositories | check_repositories
    if usable_repositories - assigned_repositories:
        raise AdapterError("usable rows contain an unassigned repository")
    counts = {}
    for item in attrition:
        key = f"{item['role']}:{item['reason']}"
        counts[key] = counts.get(key, 0) + 1
    return {
        "fit": fit,
        "check": check,
        "assigned_fit": ASSIGNED_FIT,
        "assigned_check": ASSIGNED_CHECK,
        "fit_attrition": ASSIGNED_FIT - len(fit),
        "check_attrition": ASSIGNED_CHECK - len(check),
        "attrition_counts": dict(sorted(counts.items())),
        "attrition_rows": attrition,
        "assigned_repositories": len(assigned_repositories),
        "usable_repositories": len(usable_repositories),
        "fit_in_tree_positive_tasks": sum(
            1 for row in fit
            if set(row["changed_paths"]) & set(row["tree_paths"])),
        "check_in_tree_positive_tasks": sum(
            1 for row in check
            if set(row["changed_paths"]) & set(row["tree_paths"])),
    }


def _ensure_private_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or path.is_symlink():
        raise AdapterError("derived stage path is not a real directory")
    if stat.S_IMODE(info.st_mode) & 0o077:
        os.chmod(path, 0o700)


def _atomic_write(path: Path, data: bytes, mode: int = 0o600) -> None:
    temp = path.with_name(path.name + ".tmp")
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.chmod(temp, mode)
    os.replace(temp, path)


def write_derived(stage, out_dir, acquisition: dict, adapted: dict) -> dict:
    """Write a private derived stage and return its manifest and hash."""
    stage = Path(stage)
    out_dir = Path(out_dir)
    if not out_dir.is_absolute():
        out_dir = stage / out_dir
    try:
        out_dir.resolve().relative_to(stage.resolve())
    except ValueError as exc:
        raise AdapterError(
            "derived stage must stay inside the private acquisition stage") from exc
    out_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    _ensure_private_dir(out_dir)
    if (out_dir / "derived-rows.jsonl").exists() or (
            out_dir / "derived-manifest.json").exists():
        raise AdapterError("derived stage already exists; choose a new directory")
    rows = adapted["fit"] + adapted["check"]
    rows_bytes = "".join(
        json.dumps(row, sort_keys=True, separators=(",", ":"),
                   ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
    rows_path = out_dir / "derived-rows.jsonl"
    _atomic_write(rows_path, rows_bytes, 0o600)
    rows_sha = sha256_bytes(rows_bytes)
    per_row_digests = [
        {"task_id": row["task_id"], "tree_sha256": row["tree_sha256"]}
        for row in rows]
    derived_manifest = {
        "schema": DERIVED_SCHEMA,
        "rows_path": "derived-rows.jsonl",
        "rows_sha256": rows_sha,
        "fit_count": len(adapted["fit"]),
        "check_count": len(adapted["check"]),
        "assigned_fit_count": adapted["assigned_fit"],
        "assigned_check_count": adapted["assigned_check"],
        "fit_attrition": adapted["fit_attrition"],
        "check_attrition": adapted["check_attrition"],
        "assigned_repositories": adapted["assigned_repositories"],
        "usable_repositories": adapted["usable_repositories"],
        "fit_in_tree_positive_tasks": adapted["fit_in_tree_positive_tasks"],
        "check_in_tree_positive_tasks": adapted["check_in_tree_positive_tasks"],
        "repositories_disjoint": True,
        "excluded_repositories": {
            "known_full_name_exclusions": acquisition["excluded_repositories"],
        },
        "frozen_before_labels": True,
        "sealed_included": False,
        "acquisition_manifest_sha256": acquisition["manifest_sha256"],
        "acquisition_staged_sha256": acquisition["staged_sha256"],
        "acquisition_checkpoint_sha256": acquisition["checkpoint_sha256"],
        "selection_sha256": acquisition["selection_sha256"],
        "protocol_sha256": acquisition["protocol_sha256"],
        "exclusion_set_sha256": acquisition["exclusion_sha256"],
        "row_tree_digests_sha256": sha256_bytes(
            canonical_bytes(per_row_digests)),
        "attrition_counts": adapted["attrition_counts"],
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "provenance": (
            "derived from the frozen private acquisition stage; unusable "
            "assigned rows are retained as attrition and never replaced"),
    }
    manifest_bytes = (json.dumps(
        derived_manifest, sort_keys=True, indent=2) + "\n").encode("utf-8")
    manifest_path = out_dir / "derived-manifest.json"
    _atomic_write(manifest_path, manifest_bytes, 0o600)
    return {
        "out_dir": str(out_dir),
        "rows_path": str(rows_path),
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_bytes(manifest_bytes),
        "derived_manifest": derived_manifest,
    }


def read_derived(stage, manifest_path, manifest_sha256) -> dict:
    """Verify a derived stage for the attrition-tolerant runner."""
    stage = Path(stage)
    manifest_file = Path(manifest_path)
    raw = manifest_file.read_bytes()
    actual = sha256_bytes(raw)
    if not manifest_sha256 or actual != manifest_sha256:
        raise AdapterError("derived manifest SHA-256 does not match the pin")
    try:
        manifest = json.loads(raw.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise AdapterError("derived manifest is not JSON") from exc
    if manifest.get("schema") != DERIVED_SCHEMA:
        raise AdapterError("unexpected derived manifest schema")
    for key in ("rows_path", "rows_sha256", "fit_count", "check_count",
                "assigned_fit_count", "assigned_check_count",
                "fit_attrition", "check_attrition", "selection_sha256",
                "protocol_sha256", "acquisition_manifest_sha256"):
        if key not in manifest:
            raise AdapterError(f"derived manifest missing {key}")
    fit_count = manifest["fit_count"]
    check_count = manifest["check_count"]
    if not isinstance(fit_count, int) or not isinstance(check_count, int):
        raise AdapterError("derived split counts are not integers")
    if fit_count + manifest["fit_attrition"] != ASSIGNED_FIT:
        raise AdapterError("derived fit denominator does not match 64 assigned")
    if check_count + manifest["check_attrition"] != ASSIGNED_CHECK:
        raise AdapterError("derived check denominator does not match 32 assigned")
    if fit_count < 1:
        raise AdapterError("derived stage has no fit row")
    if check_count < MIN_CHECK:
        raise AdapterError("derived stage has fewer than 16 check rows")
    rows_path = stage / manifest["rows_path"]
    if not rows_path.is_file():
        raise AdapterError("derived rows are missing")
    if sha256_file(rows_path) != manifest["rows_sha256"]:
        raise AdapterError("derived rows SHA-256 mismatch")
    rows = []
    with rows_path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise AdapterError(f"derived row {number} is not JSON") from exc
    fit = [row for row in rows if row.get("split") == "fit"]
    check = [row for row in rows if row.get("split") == "check"]
    if len(fit) != fit_count or len(check) != check_count:
        raise AdapterError("derived row counts do not match the manifest")
    if len(rows) != fit_count + check_count:
        raise AdapterError("derived row has an unknown split")
    if len({row.get("task_id") for row in rows}) != len(rows):
        raise AdapterError("derived task IDs are not unique")
    fit_repos = {row.get("repo", "").casefold() for row in fit}
    check_repos = {row.get("repo", "").casefold() for row in check}
    if fit_repos & check_repos:
        raise AdapterError("derived fit and check repositories overlap")
    excluded = manifest.get("excluded_repositories") or {}
    excluded_values = set()
    if isinstance(excluded, dict):
        for values in excluded.values():
            if isinstance(values, list):
                excluded_values.update(
                    value.casefold() for value in values
                    if isinstance(value, str))
    if (fit_repos | check_repos) & excluded_values:
        raise AdapterError("derived repository is in an excluded set")
    for row in rows:
        paths = row.get("tree_paths")
        if not isinstance(paths, list) or not paths:
            raise AdapterError("derived row has no tree inventory")
        if any(canonical_path(path) is None for path in paths):
            raise AdapterError("derived row has an invalid tree path")
        if len(paths) != len(set(paths)):
            raise AdapterError("derived row has a duplicate tree path")
        if tree_digest(paths) != row.get("tree_sha256"):
            raise AdapterError("derived row tree digest mismatch")
        changed = row.get("changed_paths")
        if not isinstance(changed, list) or any(
                canonical_path(path) is None for path in changed):
            raise AdapterError("derived row has an invalid changed-path list")
    return {
        "manifest": manifest,
        "manifest_sha256": actual,
        "fit": fit,
        "check": check,
        "fit_repositories": len(fit_repos),
        "check_repositories": len(check_repos),
        "rows_sha256": manifest["rows_sha256"],
    }
