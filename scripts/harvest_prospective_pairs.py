#!/usr/bin/env python3
"""Privately freeze, verify, and replay one prospective task pair.

The ledger contains prompts, local paths, and completion evidence references. Keep
it in a user-owned directory with mode 0700; the tool enforces private modes on
the ledger directory, ledger, and lock file. Pair outputs can use linked worktrees
or captured patches from a read-only frozen checkout.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import fcntl
import hashlib
import json
import os
import re
import selectors
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Iterator


PROTOCOL = "prospective-pairs-v1"
PATCH_REPLAY_METHOD_VERSION = "patch-replay-v2"
PATCH_HISTORY_BOUNDARY_POLICY = "verified-frozen-base-only"
MAX_BRIEF_BYTES = 128 * 1024
MAX_CHOICES_BYTES = 64 * 1024
MAX_EVIDENCE_BYTES = 16 * 1024 * 1024
MAX_PATCH_BYTES = 8 * 1024 * 1024
MAX_GIT_OUTPUT_BYTES = 2 * 1024 * 1024
MAX_MARKER_SCAN_BYTES = 16 * 1024 * 1024
MAX_LINE_PATHS = 500
MAX_TIMEOUT_SECONDS = 180
CODE_SUFFIXES = {
    ".c", ".cc", ".clj", ".cljs", ".cljc", ".cpp", ".cs", ".cxx",
    ".dart", ".ex", ".exs", ".go", ".h", ".hh", ".hpp", ".hs", ".java",
    ".jl", ".js", ".jsx", ".kt", ".kts", ".lua", ".m", ".mm", ".php",
    ".pl", ".pm", ".py", ".pyi", ".r", ".rb", ".rs", ".scala", ".sc",
    ".sh", ".sql", ".swift", ".ts", ".tsx", ".vue", ".v", ".vh", ".vhd",
    ".vhdl", ".wasm", ".zsh",
}
HUNK_RE = re.compile(rb"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
MARKER_RE = re.compile(r"^(<{7,}|={7,}|>{7,})(?: .*)?$")


class HarvestError(RuntimeError):
    """A safe-to-display problem with the requested operation."""


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _timestamp(value: str, field: str) -> dt.datetime:
    try:
        parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise HarvestError(f"{field} must be an ISO-8601 timestamp with a timezone") from exc
    if parsed.tzinfo is None:
        raise HarvestError(f"{field} must include a timezone")
    return parsed.astimezone(dt.timezone.utc)


def _path_text(path: Path) -> str:
    return os.fspath(path.absolute())


def _safe_private_parent(ledger: Path) -> Path:
    path = Path(os.path.abspath(os.fspath(ledger)))
    parent = path.parent
    try:
        parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        info = parent.stat()
    except OSError as exc:
        raise HarvestError("cannot access the private ledger directory") from exc
    if parent.is_symlink() or not stat.S_ISDIR(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o700:
        raise HarvestError("ledger directory must be a real directory with no group or other permissions (mode 0700)")
    if path.is_symlink():
        raise HarvestError("ledger must not be a symbolic link")
    return path


@contextlib.contextmanager
def _locked_ledger(ledger: Path, *, create: bool = False) -> Iterator[tuple[int, list[dict[str, Any]]]]:
    path = _safe_private_parent(ledger)
    lock_path = path.with_name(path.name + ".lock")
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
    try:
        lock_fd = os.open(lock_path, flags, 0o600)
    except OSError as exc:
        raise HarvestError("cannot safely open the ledger lock file") from exc
    try:
        if stat.S_IMODE(os.fstat(lock_fd).st_mode) != 0o600:
            raise HarvestError("ledger lock file is not private (mode 0600 required)")
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        ledger_flags = os.O_RDWR | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
        if create:
            ledger_flags |= os.O_CREAT
        try:
            ledger_fd = os.open(path, ledger_flags, 0o600)
        except OSError as exc:
            raise HarvestError("cannot safely open the ledger") from exc
        try:
            info = os.fstat(ledger_fd)
            if not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600:
                raise HarvestError("ledger must be a regular private file (mode 0600 required)")
            rows: list[dict[str, Any]] = []
            with os.fdopen(os.dup(ledger_fd), "rb") as stream:
                for line_number, line in enumerate(stream, 1):
                    if not line.endswith(b"\n"):
                        raise HarvestError(f"ledger ends with an incomplete row at line {line_number}; preserve it and investigate")
                    try:
                        row = json.loads(line)
                    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                        raise HarvestError(f"ledger has invalid JSON at line {line_number}") from exc
                    row_hash = row.pop("row_sha256", None)
                    if row_hash != _sha256(_canonical(row)):
                        raise HarvestError(f"ledger checksum mismatch at line {line_number}")
                    row["row_sha256"] = row_hash
                    rows.append(row)
            yield ledger_fd, rows
        finally:
            os.close(ledger_fd)
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)


def _append_event(ledger_fd: int, event: dict[str, Any]) -> dict[str, Any]:
    row = dict(event)
    row["row_sha256"] = _sha256(_canonical(event))
    payload = _canonical(row) + b"\n"
    written = 0
    while written < len(payload):
        written += os.write(ledger_fd, payload[written:])
    os.fsync(ledger_fd)
    return row


def _events(rows: list[dict[str, Any]], kind: str, pair_id: str) -> list[dict[str, Any]]:
    return [row for row in rows if row.get("event") == kind and row.get("pair_id") == pair_id]


def _freeze_row(rows: list[dict[str, Any]], pair_id: str) -> dict[str, Any]:
    matches = _events(rows, "freeze", pair_id)
    if len(matches) != 1:
        raise HarvestError("pair has no unique frozen plan")
    return matches[0]


def _run_git(
    cwd: Path,
    args: list[str],
    *,
    timeout: float = 30,
    env: dict[str, str] | None = None,
    output_limit: int = MAX_GIT_OUTPUT_BYTES,
) -> dict[str, Any]:
    """Run Git without a shell, with a deadline and bounded captured output."""
    child_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": tempfile.gettempdir(),
        "LC_ALL": "C",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_ATTR_NOSYSTEM": "1",
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_OPTIONAL_LOCKS": "0",
        "GIT_LFS_SKIP_SMUDGE": "1",
        "GIT_AUTHOR_NAME": "CollisionGuard replay",
        "GIT_AUTHOR_EMAIL": "collisionguard@example.invalid",
        "GIT_COMMITTER_NAME": "CollisionGuard replay",
        "GIT_COMMITTER_EMAIL": "collisionguard@example.invalid",
    }
    if env:
        child_env.update(env)
    argv = ["git", "-C", os.fspath(cwd), *args]
    try:
        process = subprocess.Popen(
            argv,
            cwd=cwd,
            env=child_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
    except OSError:
        return {"argv": argv, "returncode": 127, "stdout": b"", "stderr": b"git could not start", "timed_out": False, "truncated": False}

    selector = selectors.DefaultSelector()
    captured = {"stdout": bytearray(), "stderr": bytearray()}
    truncated = False
    assert process.stdout is not None and process.stderr is not None
    selector.register(process.stdout, selectors.EVENT_READ, "stdout")
    selector.register(process.stderr, selectors.EVENT_READ, "stderr")
    deadline = time.monotonic() + timeout
    timed_out = False
    try:
        while selector.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                break
            for key, _ in selector.select(remaining):
                chunk = os.read(key.fd, 64 * 1024)
                if not chunk:
                    selector.unregister(key.fileobj)
                    continue
                dest = captured[key.data]
                room = max(0, output_limit - len(dest))
                if room:
                    dest.extend(chunk[:room])
                if len(chunk) > room:
                    truncated = True
        if timed_out:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
    finally:
        selector.close()
        process.stdout.close()
        process.stderr.close()
    return {
        "argv": argv,
        "returncode": process.returncode if process.returncode is not None else 124,
        "stdout": bytes(captured["stdout"]),
        "stderr": bytes(captured["stderr"]),
        "timed_out": timed_out,
        "truncated": truncated,
    }


def _git_text(cwd: Path, args: list[str], *, timeout: float = 30) -> str:
    result = _run_git(cwd, args, timeout=timeout)
    if result["returncode"] != 0 or result["timed_out"] or result["truncated"]:
        raise HarvestError("a required Git provenance check failed")
    return result["stdout"].decode("utf-8", "strict").strip()


def _git_bytes(cwd: Path, args: list[str], *, timeout: float = 30) -> bytes:
    result = _run_git(cwd, args, timeout=timeout)
    if result["returncode"] != 0 or result["timed_out"] or result["truncated"]:
        raise HarvestError("a required Git provenance check failed")
    return result["stdout"]


def _repo_root(path: Path) -> Path:
    try:
        root = _git_text(path, ["rev-parse", "--show-toplevel"])
    except (HarvestError, OSError) as exc:
        raise HarvestError("repository path is not a readable Git worktree") from exc
    return Path(root).resolve()


def _require_ledger_outside_repo(ledger: Path, repo_root: Path) -> None:
    ledger_path = Path(os.path.abspath(os.fspath(ledger))).resolve(strict=False)
    root_path = repo_root.resolve()
    try:
        inside = os.path.commonpath([os.fspath(ledger_path), os.fspath(root_path)]) == os.fspath(root_path)
    except ValueError:
        inside = False
    if inside:
        raise HarvestError("private ledger must be stored outside the source repository")


def _digest_file(path: Path, limit: int) -> tuple[str, int]:
    digest = hashlib.sha256()
    count = 0
    try:
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(64 * 1024), b""):
                count += len(block)
                if count > limit:
                    raise HarvestError("an input file exceeds the declared size limit")
                digest.update(block)
    except OSError as exc:
        raise HarvestError("cannot read a required private input file") from exc
    return digest.hexdigest(), count


def _read_limited_file(path: Path, limit: int) -> bytes:
    try:
        with path.open("rb") as stream:
            data = stream.read(limit + 1)
    except OSError as exc:
        raise HarvestError("cannot read a required private input file") from exc
    if len(data) > limit:
        raise HarvestError("an input file exceeds the declared size limit")
    return data


def _private_capture_file(path: Path, limit: int, *, missing_ok: bool = False) -> bytes | None:
    """Read one private regular file without following a final-component symlink."""
    try:
        parent = path.parent
        parent_info = parent.lstat()
        if parent.is_symlink() or not stat.S_ISDIR(parent_info.st_mode) or stat.S_IMODE(parent_info.st_mode) != 0o700:
            raise HarvestError("capture inputs must be in a private directory with mode 0700")
        try:
            info = path.lstat()
        except FileNotFoundError:
            if missing_ok:
                return None
            raise HarvestError("a required private capture input is unavailable")
        if not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) & 0o077:
            raise HarvestError("capture inputs must be private regular files")
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(path, flags)
    except HarvestError:
        raise
    except OSError as exc:
        raise HarvestError("cannot safely open a private capture input") from exc
    try:
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode) or stat.S_IMODE(opened.st_mode) & 0o077:
            raise HarvestError("capture inputs must be private regular files")
        chunks: list[bytes] = []
        count = 0
        while count <= limit:
            block = os.read(fd, min(64 * 1024, limit + 1 - count))
            if not block:
                break
            chunks.append(block)
            count += len(block)
        if count > limit:
            raise HarvestError("a private capture input exceeds its declared size limit")
        return b"".join(chunks)
    except OSError as exc:
        raise HarvestError("cannot read a private capture input") from exc
    finally:
        os.close(fd)


def _patch_archive_dir(ledger: Path, *, create: bool) -> Path:
    path = Path(os.path.abspath(os.fspath(ledger) + ".patches"))
    try:
        if create:
            path.mkdir(mode=0o700, exist_ok=True)
        info = path.lstat()
    except OSError as exc:
        raise HarvestError("cannot access the private patch archive") from exc
    if path.is_symlink() or not stat.S_ISDIR(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o700:
        raise HarvestError("patch archive must be a real private directory with mode 0700")
    return path


def _store_patch_artifact(ledger: Path, data: bytes) -> tuple[Path, str]:
    archive = _patch_archive_dir(ledger, create=True)
    digest = _sha256(data)
    target = archive / f"{digest}.patch"
    if target.exists() or target.is_symlink():
        existing = _private_capture_file(target, MAX_PATCH_BYTES)
        if existing != data:
            raise HarvestError("content-addressed patch evidence does not match its hash")
        return target, digest

    temporary: Path | None = None
    try:
        fd, name = tempfile.mkstemp(prefix=f".{digest}.", suffix=".tmp", dir=archive)
        temporary = Path(name)
        os.fchmod(fd, 0o600)
        try:
            written = 0
            while written < len(data):
                written += os.write(fd, data[written:])
            os.fsync(fd)
        finally:
            os.close(fd)
        try:
            os.link(temporary, target, follow_symlinks=False)
        except FileExistsError:
            existing = _private_capture_file(target, MAX_PATCH_BYTES)
            if existing != data:
                raise HarvestError("content-addressed patch evidence does not match its hash")
        directory_fd = os.open(archive, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except HarvestError:
        raise
    except OSError as exc:
        raise HarvestError("cannot store immutable patch evidence") from exc
    finally:
        if temporary is not None:
            with contextlib.suppress(FileNotFoundError):
                temporary.unlink()
    return target, digest


def freeze_pair(
    *,
    ledger: Path,
    repo: Path,
    pair_id: str,
    base_commit: str,
    planning_cutoff: str,
    task_a_id: str,
    brief_a_file: Path,
    task_b_id: str,
    brief_b_file: Path,
    choices_file: Path,
    confirm_neither_started: bool,
) -> dict[str, Any]:
    if not confirm_neither_started:
        raise HarvestError("freeze requires explicit confirmation that neither agent has started")
    if not pair_id or not task_a_id or not task_b_id or task_a_id == task_b_id:
        raise HarvestError("pair and task IDs must be nonempty, and task IDs must differ")
    cutoff = _timestamp(planning_cutoff, "planning cutoff")
    if cutoff > dt.datetime.now(dt.timezone.utc):
        raise HarvestError("planning cutoff cannot be in the future")
    root = _repo_root(repo.resolve())
    _require_ledger_outside_repo(ledger, root)
    object_format = _git_text(root, ["rev-parse", "--show-object-format"])
    expected_hex = {"sha1": 40, "sha256": 64}.get(object_format)
    if expected_hex is None or not re.fullmatch(r"[0-9a-fA-F]{%d}" % expected_hex, base_commit):
        raise HarvestError("base must be a full commit object ID in the repository's object format")
    base = base_commit.lower()
    resolved = _git_text(root, ["rev-parse", "--verify", f"{base}^{{commit}}"])
    tree = _git_text(root, ["rev-parse", "--verify", f"{base}^{{tree}}"])
    if resolved.lower() != base:
        raise HarvestError("base commit did not resolve to the exact supplied object ID")
    brief_a = _read_limited_file(brief_a_file, MAX_BRIEF_BYTES)
    brief_b = _read_limited_file(brief_b_file, MAX_BRIEF_BYTES)
    if not brief_a.strip() or not brief_b.strip():
        raise HarvestError("each task brief must be nonempty and at most 128 KiB")
    try:
        text_a, text_b = brief_a.decode("utf-8"), brief_b.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise HarvestError("task briefs must be UTF-8 text") from exc
    if " ".join(text_a.split()).casefold() == " ".join(text_b.split()).casefold():
        raise HarvestError("task briefs must differ after whitespace and case normalization")
    choices_raw = _read_limited_file(choices_file, MAX_CHOICES_BYTES)
    if not choices_raw:
        raise HarvestError("choices file must be nonempty and at most 64 KiB")
    try:
        choices = json.loads(choices_raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HarvestError("choices file must contain valid JSON") from exc
    if not isinstance(choices, dict) or not choices:
        raise HarvestError("choices JSON must be a nonempty object")
    frozen = {
        "protocol": PROTOCOL,
        "pair_id": pair_id,
        "repository": {
            "path": _path_text(root),
            "git_common_dir": _path_text(Path(_git_text(root, ["rev-parse", "--path-format=absolute", "--git-common-dir"])).resolve()),
            "object_dir": _path_text(Path(_git_text(root, ["rev-parse", "--path-format=absolute", "--git-path", "objects"])).resolve()),
            "object_format": object_format,
            "base_commit": base,
            "base_tree": tree,
            "git_version": _git_text(root, ["--version"]),
        },
        "planning_cutoff_utc": cutoff.isoformat().replace("+00:00", "Z"),
        "not_started_attestation": "operator-confirmed-before-dispatch",
        "tasks": [
            {"task_id": task_a_id, "brief": text_a, "brief_sha256": _sha256(brief_a)},
            {"task_id": task_b_id, "brief": text_b, "brief_sha256": _sha256(brief_b)},
        ],
        "choices": choices,
        "choices_sha256": _sha256(_canonical(choices)),
    }
    identity = _sha256(_canonical(frozen))
    with _locked_ledger(ledger, create=True) as (fd, rows):
        existing = _events(rows, "freeze", pair_id)
        if existing:
            if len(existing) == 1 and existing[0].get("freeze_sha256") == identity:
                return {"reused": True, "pair_id": pair_id, "freeze_sha256": identity}
            raise HarvestError("pair already has a different frozen plan; the ledger is append-only")
        event = {"event": "freeze", "recorded_at_utc": _now(), "freeze_sha256": identity, **frozen}
        _append_event(fd, event)
    return {"reused": False, "pair_id": pair_id, "freeze_sha256": identity}


def _task(freeze: dict[str, Any], task_id: str) -> dict[str, Any]:
    matches = [task for task in freeze["tasks"] if task["task_id"] == task_id]
    if len(matches) != 1:
        raise HarvestError("task ID is not present exactly once in the frozen pair")
    return matches[0]


def _start_evidence(freeze: dict[str, Any], task_id: str, worktree: Path) -> dict[str, Any]:
    task = _task(freeze, task_id)
    repo = _repo_root(worktree.resolve())
    repository = freeze["repository"]
    if _path_text(repo) == repository["path"]:
        raise HarvestError("use a separate worktree, not the frozen source checkout")
    base = repository["base_commit"]
    head = _git_text(repo, ["rev-parse", "--verify", "HEAD^{commit}"]).lower()
    tree = _git_text(repo, ["rev-parse", "--verify", "HEAD^{tree}"]).lower()
    status = _git_bytes(repo, ["status", "--porcelain=v1", "-z", "--untracked-files=all", "--ignored=matching"])
    object_format = _git_text(repo, ["rev-parse", "--show-object-format"])
    common_dir = Path(_git_text(repo, ["rev-parse", "--path-format=absolute", "--git-common-dir"])).resolve()
    object_dir = Path(_git_text(repo, ["rev-parse", "--path-format=absolute", "--git-path", "objects"])).resolve()
    if object_format != repository["object_format"]:
        raise HarvestError("starting worktree uses a different Git object format")
    if head != base or tree != repository["base_tree"]:
        raise HarvestError("starting worktree must have the exact frozen HEAD and tree")
    if status:
        raise HarvestError("starting worktree must have a clean index, worktree, and no untracked files")
    if _path_text(common_dir) != repository["git_common_dir"] or _path_text(object_dir) != repository["object_dir"]:
        raise HarvestError("starting worktree must use the frozen repository's object store")
    return {
        "task_id": task_id,
        "brief_sha256": task["brief_sha256"],
        "worktree_path": _path_text(repo),
        "git_common_dir": _path_text(common_dir),
        "object_dir": _path_text(object_dir),
        "base_commit": base,
        "base_tree": repository["base_tree"],
        "head_commit": head,
        "head_tree": tree,
        "provenance": {"clean_worktree": True, "head_is_frozen_base": True},
    }


def record_start(
    *, ledger: Path, pair_id: str, task_id: str, worktree: Path, confirm_agent_not_started: bool,
) -> dict[str, Any]:
    if not confirm_agent_not_started:
        raise HarvestError("start capture requires confirmation that the assigned agent has not started")
    with _locked_ledger(ledger) as (fd, rows):
        freeze = _freeze_row(rows, pair_id)
        _require_ledger_outside_repo(ledger, Path(freeze["repository"]["path"]))
        state = _start_evidence(freeze, task_id, worktree)
        identity = _sha256(_canonical(state))
        if any(
            row.get("task_id") != task_id and row.get("worktree_path") == state["worktree_path"]
            for row in _events(rows, "start", pair_id)
        ):
            raise HarvestError("each task must use its own worktree")
        existing = [row for row in _events(rows, "start", pair_id) if row.get("task_id") == task_id]
        if existing:
            if len(existing) == 1 and existing[0].get("start_sha256") == identity:
                return {"reused": True, "pair_id": pair_id, "task_id": task_id, "start_sha256": identity}
            raise HarvestError("task already has a different start capture; the ledger is append-only")
        event = {
            "event": "start",
            "pair_id": pair_id,
            "recorded_at_utc": _now(),
            "agent_not_started_attestation": "operator-confirmed",
            "start_sha256": identity,
            **state,
        }
        _append_event(fd, event)
    return {"reused": False, "pair_id": pair_id, "task_id": task_id, "start_sha256": identity}


def _verify_patch_seed(freeze: dict[str, Any], *, timeout: float = 30) -> dict[str, Any]:
    repository = freeze["repository"]
    try:
        root = _repo_root(Path(repository["path"]))
        version = _git_text(root, ["--version"], timeout=timeout)
        object_format = _git_text(root, ["rev-parse", "--show-object-format"], timeout=timeout)
        head = _git_text(root, ["rev-parse", "--verify", "HEAD^{commit}"], timeout=timeout).lower()
        head_tree = _git_text(root, ["rev-parse", "--verify", "HEAD^{tree}"], timeout=timeout).lower()
        base_tree = _git_text(root, ["rev-parse", "--verify", f"{repository['base_commit']}^{{tree}}"], timeout=timeout).lower()
        common_dir = Path(_git_text(root, ["rev-parse", "--path-format=absolute", "--git-common-dir"], timeout=timeout)).resolve()
        object_dir = Path(_git_text(root, ["rev-parse", "--path-format=absolute", "--git-path", "objects"], timeout=timeout)).resolve()
        status = _git_bytes(root, ["status", "--porcelain=v1", "-z", "--untracked-files=all", "--ignored=matching"], timeout=timeout)
    except (HarvestError, OSError, KeyError) as exc:
        raise HarvestError("the frozen source repository could not be verified") from exc
    if _path_text(root) != repository["path"]:
        raise HarvestError("the frozen source repository path changed")
    if object_format != repository["object_format"]:
        raise HarvestError("the frozen source repository uses a different object format")
    if head != repository["base_commit"] or head_tree != repository["base_tree"] or base_tree != repository["base_tree"]:
        raise HarvestError("the frozen source repository no longer has the captured base commit and tree")
    if _path_text(common_dir) != repository["git_common_dir"] or _path_text(object_dir) != repository["object_dir"]:
        raise HarvestError("the frozen source repository object store changed")
    if status:
        raise HarvestError("the frozen source repository is no longer clean")
    if version != repository["git_version"]:
        raise HarvestError("Git version differs from the frozen source version")
    return {"git_version": version, "object_format": object_format, "head_commit": head, "head_tree": head_tree}


def _patch_slot_path(path: Path, repo_root: Path, *, require_absent: bool) -> Path:
    raw = Path(os.path.abspath(os.fspath(path)))
    try:
        parent_info = raw.parent.lstat()
        if raw.parent.is_symlink() or not stat.S_ISDIR(parent_info.st_mode) or stat.S_IMODE(parent_info.st_mode) != 0o700:
            raise HarvestError("patch output slots must use an existing private directory with mode 0700")
        normalized = raw.parent.resolve() / raw.name
    except OSError as exc:
        raise HarvestError("cannot access a private patch output directory") from exc
    if require_absent and (normalized.exists() or normalized.is_symlink()):
        raise HarvestError("patch output slots must not exist before dispatch")
    _require_ledger_outside_repo(normalized, repo_root)
    return normalized


def _patch_slots_row(rows: list[dict[str, Any]], pair_id: str) -> dict[str, Any]:
    matches = _events(rows, "patch_slots", pair_id)
    if len(matches) != 1:
        raise HarvestError("pair has no unique pre-dispatch patch-slot capture")
    return matches[0]


def _patch_slots_identity(row: dict[str, Any]) -> str:
    keys = ("slots", "freeze_sha256", "base_commit", "base_tree", "not_started_attestation")
    try:
        return _sha256(_canonical({key: row[key] for key in keys}))
    except (KeyError, TypeError) as exc:
        raise HarvestError("patch-slot capture is incomplete") from exc


def prepare_patch_slots(
    *, ledger: Path, pair_id: str, patch_a_file: Path, patch_b_file: Path,
    confirm_neither_started: bool,
) -> dict[str, Any]:
    if not confirm_neither_started:
        raise HarvestError("patch-slot capture requires confirmation that neither agent has started")
    with _locked_ledger(ledger) as (fd, rows):
        freeze = _freeze_row(rows, pair_id)
        repository = Path(freeze["repository"]["path"])
        _require_ledger_outside_repo(ledger, repository)
        if _events(rows, "start", pair_id) or _events(rows, "head", pair_id):
            raise HarvestError("patch capture cannot be mixed with worktree start or head records")
        _verify_patch_seed(freeze)
        task_a, task_b = freeze["tasks"]
        existing = _events(rows, "patch_slots", pair_id)
        path_a = _patch_slot_path(patch_a_file, repository, require_absent=not existing)
        path_b = _patch_slot_path(patch_b_file, repository, require_absent=not existing)
        if path_a == path_b:
            raise HarvestError("each task must have a separate patch output slot")
        state = {
            "slots": [
                {"task_id": task_a["task_id"], "brief_sha256": task_a["brief_sha256"], "patch_path": _path_text(path_a)},
                {"task_id": task_b["task_id"], "brief_sha256": task_b["brief_sha256"], "patch_path": _path_text(path_b)},
            ],
            "freeze_sha256": freeze["freeze_sha256"],
            "base_commit": freeze["repository"]["base_commit"],
            "base_tree": freeze["repository"]["base_tree"],
            "not_started_attestation": "operator-confirmed-before-dispatch",
        }
        identity = _sha256(_canonical(state))
        if existing:
            if (
                len(existing) == 1
                and existing[0].get("slots_sha256") == identity
                and existing[0].get("slots_sha256") == _patch_slots_identity(existing[0])
            ):
                return {"reused": True, "pair_id": pair_id, "slots_sha256": identity}
            raise HarvestError("patch slots already have a different capture; the ledger is append-only")
        if _events(rows, "patch", pair_id):
            raise HarvestError("patch captures already exist without their pre-dispatch slots")
        event = {
            "event": "patch_slots",
            "pair_id": pair_id,
            "recorded_at_utc": _now(),
            "slots_sha256": identity,
            **state,
        }
        _append_event(fd, event)
    return {"reused": False, "pair_id": pair_id, "slots_sha256": identity}


def capture_patch(
    *, ledger: Path, pair_id: str, task_id: str, completed_at: str,
    completion_evidence: Path, confirm_first_output: bool,
) -> dict[str, Any]:
    if not confirm_first_output:
        raise HarvestError("patch capture requires confirmation that this is the task's first completed output")
    with _locked_ledger(ledger) as (fd, rows):
        freeze = _freeze_row(rows, pair_id)
        repository = Path(freeze["repository"]["path"])
        _require_ledger_outside_repo(ledger, repository)
        _require_ledger_outside_repo(completion_evidence, repository)
        if _events(rows, "start", pair_id) or _events(rows, "head", pair_id):
            raise HarvestError("patch capture cannot be mixed with worktree start or head records")
        slots = _patch_slots_row(rows, pair_id)
        if slots.get("slots_sha256") != _patch_slots_identity(slots):
            raise HarvestError("patch slots do not match their recorded identity")
        slot_matches = [row for row in slots["slots"] if row.get("task_id") == task_id]
        if len(slot_matches) != 1:
            raise HarvestError("task ID is not present exactly once in the captured patch slots")
        slot = slot_matches[0]
        task = _task(freeze, task_id)
        if slot.get("brief_sha256") != task["brief_sha256"] or slots.get("freeze_sha256") != freeze["freeze_sha256"]:
            raise HarvestError("patch slot is not bound to the frozen task and plan")
        completion_time = _timestamp(completed_at, "completion time")
        freeze_time = _timestamp(freeze["recorded_at_utc"], "freeze record time")
        slots_time = _timestamp(slots["recorded_at_utc"], "patch-slot capture time")
        if completion_time <= max(freeze_time, slots_time) or completion_time > dt.datetime.now(dt.timezone.utc):
            raise HarvestError("completion time must be after freeze and patch-slot capture, and not in the future")

        evidence_raw = _private_capture_file(completion_evidence, MAX_EVIDENCE_BYTES)
        assert evidence_raw is not None
        if not evidence_raw:
            raise HarvestError("completion evidence must not be empty")
        evidence = {
            "path": _path_text(completion_evidence.resolve()),
            "sha256": _sha256(evidence_raw),
            "bytes": len(evidence_raw),
        }
        patch_path = Path(slot["patch_path"])
        patch_raw = _private_capture_file(patch_path, MAX_PATCH_BYTES, missing_ok=True)
        artifact_path: Path | None = None
        patch_sha: str | None = None
        if patch_raw is None:
            capture_status = "PATCH_UNAVAILABLE"
            patch_bytes = None
        else:
            patch_bytes = len(patch_raw)
            patch_sha = _sha256(patch_raw)
            capture_status = "PATCH_EMPTY" if not patch_raw else "CAPTURED"
            artifact_path = Path(os.path.abspath(os.fspath(ledger) + ".patches")) / f"{patch_sha}.patch"
        state = {
            "task_id": task_id,
            "brief_sha256": task["brief_sha256"],
            "slots_sha256": slots["slots_sha256"],
            "patch_capture_status": capture_status,
            "patch": {
                "source_path": _path_text(patch_path),
                "sha256": patch_sha,
                "bytes": patch_bytes,
                "artifact_path": _path_text(artifact_path) if artifact_path else None,
            },
            "completed_at_utc": completion_time.isoformat().replace("+00:00", "Z"),
            "completion_evidence": evidence,
            "first_output_attestation": "operator-confirmed-first-completed-patch",
        }
        identity = _sha256(_canonical(state))
        existing = [row for row in _events(rows, "patch", pair_id) if row.get("task_id") == task_id]
        if existing:
            if len(existing) == 1 and existing[0].get("patch_capture_sha256") == identity:
                return {
                    "reused": True,
                    "pair_id": pair_id,
                    "task_id": task_id,
                    "capture_status": capture_status,
                    "patch_sha256": patch_sha,
                    "qualifies": capture_status == "CAPTURED",
                }
            raise HarvestError("task already has a different patch capture; the ledger is append-only")
        if patch_raw is not None:
            _store_patch_artifact(ledger, patch_raw)
        event = {
            "event": "patch",
            "pair_id": pair_id,
            "recorded_at_utc": _now(),
            "patch_capture_sha256": identity,
            **state,
        }
        _append_event(fd, event)
    return {
        "reused": False,
        "pair_id": pair_id,
        "task_id": task_id,
        "capture_status": capture_status,
        "patch_sha256": patch_sha,
        "qualifies": capture_status == "CAPTURED",
    }


def _head_evidence(
    freeze: dict[str, Any], start: dict[str, Any], task_id: str, worktree: Path,
    completed_at: str, completion_evidence: Path,
) -> dict[str, Any]:
    task = _task(freeze, task_id)
    completion_time = _timestamp(completed_at, "completion time")
    freeze_time = _timestamp(freeze["recorded_at_utc"], "freeze record time")
    start_time = _timestamp(start["recorded_at_utc"], "start capture time")
    if completion_time <= max(freeze_time, start_time) or completion_time > dt.datetime.now(dt.timezone.utc):
        raise HarvestError("completion time must be after freeze and start capture, and not in the future")
    repo = _repo_root(worktree.resolve())
    if _path_text(repo) != start["worktree_path"]:
        raise HarvestError("completed output must come from the same worktree captured before start")
    base = freeze["repository"]["base_commit"]
    base_tree = freeze["repository"]["base_tree"]
    object_format = _git_text(repo, ["rev-parse", "--show-object-format"])
    if object_format != freeze["repository"]["object_format"]:
        raise HarvestError("worktree uses a different Git object format")
    head = _git_text(repo, ["rev-parse", "--verify", "HEAD^{commit}"]).lower()
    head_tree = _git_text(repo, ["rev-parse", "--verify", "HEAD^{tree}"]).lower()
    status = _git_bytes(repo, ["status", "--porcelain=v1", "-z", "--untracked-files=all"])
    if status:
        raise HarvestError("completed worktree must have a clean index and worktree")
    if head == base:
        raise HarvestError("completed output must advance beyond the frozen base")
    recorded_base_tree = _git_text(repo, ["rev-parse", "--verify", f"{base}^{{tree}}"])
    if recorded_base_tree.lower() != base_tree:
        raise HarvestError("worktree's base tree differs from the frozen tree")
    ancestor = _run_git(repo, ["merge-base", "--is-ancestor", base, head])
    if ancestor["returncode"] != 0 or ancestor["timed_out"]:
        raise HarvestError("completed head is not verified as a descendant of the frozen base")
    common = _git_text(repo, ["merge-base", "--all", base, head]).splitlines()
    if common != [base]:
        raise HarvestError("completed head does not have the frozen base as its sole base")
    changed = _git_bytes(repo, ["diff-tree", "--no-commit-id", "--name-only", "-r", "-z", base, head])
    changed_paths = [os.fsdecode(path) for path in changed.split(b"\0") if path]
    if not changed_paths or head_tree == base_tree:
        raise HarvestError("completed head has no tree change from the frozen base")
    if _git_bytes(repo, ["rev-list", "--merges", f"{base}..{head}"]).strip():
        raise HarvestError("completed output contains a merge commit after the frozen base")
    try:
        object_dir = Path(_git_text(repo, ["rev-parse", "--path-format=absolute", "--git-path", "objects"])).resolve()
        common_dir = Path(_git_text(repo, ["rev-parse", "--path-format=absolute", "--git-common-dir"])).resolve()
    except HarvestError as exc:
        raise HarvestError("could not capture Git object-store provenance") from exc
    if _path_text(object_dir) != start["object_dir"] or _path_text(common_dir) != start["git_common_dir"]:
        raise HarvestError("completed output no longer uses the captured Git object store")
    evidence_sha, evidence_bytes = _digest_file(completion_evidence, MAX_EVIDENCE_BYTES)
    return {
        "task_id": task_id,
        "start_sha256": start["start_sha256"],
        "brief_sha256": task["brief_sha256"],
        "completed_at_utc": completion_time.isoformat().replace("+00:00", "Z"),
        "completion_evidence": {"path": _path_text(completion_evidence.resolve()), "sha256": evidence_sha, "bytes": evidence_bytes},
        "worktree_path": _path_text(repo),
        "git_common_dir": _path_text(common_dir),
        "object_dir": _path_text(object_dir),
        "base_commit": base,
        "base_tree": base_tree,
        "head_commit": head,
        "head_tree": head_tree,
        "changed_paths": changed_paths,
        "provenance": {
            "clean_worktree": True,
            "base_is_ancestor": True,
            "sole_base": base,
        },
    }


def record_head(
    *, ledger: Path, pair_id: str, task_id: str, worktree: Path,
    completed_at: str, completion_evidence: Path,
) -> dict[str, Any]:
    with _locked_ledger(ledger) as (fd, rows):
        freeze = _freeze_row(rows, pair_id)
        _require_ledger_outside_repo(ledger, Path(freeze["repository"]["path"]))
        starts = [row for row in _events(rows, "start", pair_id) if row.get("task_id") == task_id]
        if len(starts) != 1:
            raise HarvestError("record-head requires one clean pre-start capture for that task")
        evidence = _head_evidence(freeze, starts[0], task_id, worktree, completed_at, completion_evidence)
        identity = _sha256(_canonical(evidence))
        existing = [row for row in _events(rows, "head", pair_id) if row.get("task_id") == task_id]
        if existing:
            if len(existing) == 1 and existing[0].get("head_sha256") == identity:
                return {"reused": True, "pair_id": pair_id, "task_id": task_id, "head_sha256": identity}
            raise HarvestError("task already has a different recorded head; the ledger is append-only")
        event = {"event": "head", "pair_id": pair_id, "recorded_at_utc": _now(), "head_sha256": identity, **evidence}
        _append_event(fd, event)
    return {"reused": False, "pair_id": pair_id, "task_id": task_id, "head_sha256": identity}


def _validate_recorded_head(freeze: dict[str, Any], start: dict[str, Any], row: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    try:
        repo = _repo_root(Path(row["worktree_path"]))
        if row.get("start_sha256") != start.get("start_sha256"):
            reasons.append(f"{row['task_id']}: completed head is not bound to its start capture")
        if row["worktree_path"] != start["worktree_path"]:
            reasons.append(f"{row['task_id']}: start and completion used different worktrees")
        head = _git_text(repo, ["rev-parse", "--verify", "HEAD^{commit}"]).lower()
        tree = _git_text(repo, ["rev-parse", "--verify", "HEAD^{tree}"]).lower()
        status = _git_bytes(repo, ["status", "--porcelain=v1", "-z", "--untracked-files=all"])
        if head != row["head_commit"] or tree != row["head_tree"]:
            reasons.append(f"{row['task_id']}: worktree head changed after capture")
        if status:
            reasons.append(f"{row['task_id']}: worktree is no longer clean")
        verified_tree = _git_text(repo, ["rev-parse", "--verify", f"{freeze['repository']['base_commit']}^{{tree}}"])
        if verified_tree.lower() != freeze["repository"]["base_tree"]:
            reasons.append(f"{row['task_id']}: frozen base tree no longer verifies")
        merge_bases = _git_text(repo, ["merge-base", "--all", freeze["repository"]["base_commit"], row["head_commit"]]).splitlines()
        if merge_bases != [freeze["repository"]["base_commit"]]:
            reasons.append(f"{row['task_id']}: common-base provenance changed")
        if _path_text(Path(_git_text(repo, ["rev-parse", "--path-format=absolute", "--git-path", "objects"])).resolve()) != row["object_dir"]:
            reasons.append(f"{row['task_id']}: Git object store changed after capture")
        if _path_text(Path(_git_text(repo, ["rev-parse", "--path-format=absolute", "--git-common-dir"])).resolve()) != start["git_common_dir"]:
            reasons.append(f"{row['task_id']}: worktree no longer uses the captured repository")
        evidence = row["completion_evidence"]
        digest, size = _digest_file(Path(evidence["path"]), MAX_EVIDENCE_BYTES)
        if digest != evidence["sha256"] or size != evidence["bytes"]:
            reasons.append(f"{row['task_id']}: completion evidence changed after capture")
    except (HarvestError, OSError, KeyError):
        reasons.append(f"{row.get('task_id', 'task')}: provenance could not be reverified")
    return reasons


def _nul_paths(data: bytes) -> list[str]:
    return [os.fsdecode(item) for item in data.split(b"\0") if item]


def _conflict_paths(data: bytes) -> list[str]:
    paths = []
    for record in data.split(b"\0"):
        if not record:
            continue
        _metadata, separator, path = record.partition(b"\t")
        if separator:
            paths.append(os.fsdecode(path))
    return sorted(set(paths))


def _marker_regions(path: Path) -> tuple[int | None, bool]:
    try:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode):
            return 0, False
        with path.open("rb") as stream:
            raw = stream.read(MAX_MARKER_SCAN_BYTES + 1)
    except OSError:
        return 0, False
    truncated = len(raw) > MAX_MARKER_SCAN_BYTES
    try:
        lines = raw[:MAX_MARKER_SCAN_BYTES].decode("utf-8", "strict").splitlines()
    except UnicodeDecodeError:
        return 0, truncated
    regions = 0
    state = 0
    for line in lines:
        match = MARKER_RE.match(line)
        if not match:
            continue
        token = match.group(1)
        if token.startswith("<") and state == 0:
            state = 1
        elif token.startswith("=") and state == 1:
            state = 2
        elif token.startswith(">") and state == 2:
            regions += 1
            state = 0
    if truncated and regions == 0:
        return None, True
    return regions, truncated


def _changed_paths(repo: Path, base: str, head: str, timeout: float) -> list[str]:
    data = _git_bytes(repo, ["diff", "--no-renames", "--name-only", "-z", base, head], timeout=timeout)
    return _nul_paths(data)


def _hunks(repo: Path, base: str, head: str, path: str, timeout: float) -> tuple[list[dict[str, int]], bool]:
    result = _run_git(
        repo,
        ["-c", "core.quotePath=false", "diff", "--no-ext-diff", "--no-textconv", "--no-renames", "--no-color", "--unified=0", base, head, "--", path],
        timeout=timeout,
    )
    if result["returncode"] != 0 or result["timed_out"] or result["truncated"]:
        return [], False
    ranges: list[dict[str, int]] = []
    for line in result["stdout"].splitlines():
        match = HUNK_RE.match(line)
        if not match:
            continue
        old_start = int(match.group(1))
        old_count = int(match.group(2) or b"1")
        if old_count:
            ranges.append({"start": old_start, "end": old_start + old_count - 1, "insert": 0})
        else:
            ranges.append({"start": old_start, "end": old_start, "insert": 1})
    return ranges, True


def _line_overlaps(
    repo: Path, base: str, head_a: str, head_b: str, common_paths: list[str], deadline: float,
) -> dict[str, Any]:
    if len(common_paths) > MAX_LINE_PATHS:
        return {"status": "unavailable", "reason": "common changed paths exceed the line-label bound", "overlaps": []}
    overlaps: list[dict[str, Any]] = []
    for path in common_paths:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return {"status": "unavailable", "reason": "line-label deadline expired", "overlaps": []}
        ranges_a, ok_a = _hunks(repo, base, head_a, path, min(20, remaining))
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return {"status": "unavailable", "reason": "line-label deadline expired", "overlaps": []}
        ranges_b, ok_b = _hunks(repo, base, head_b, path, min(20, remaining))
        if not ok_a or not ok_b:
            return {"status": "unavailable", "reason": "Git could not produce a bounded zero-context diff", "overlaps": []}
        for left in ranges_a:
            for right in ranges_b:
                if left["insert"] and right["insert"]:
                    overlap = left["start"] == right["start"]
                elif left["insert"]:
                    overlap = right["start"] <= left["start"] <= right["end"] + 1
                elif right["insert"]:
                    overlap = left["start"] <= right["start"] <= left["end"] + 1
                else:
                    overlap = max(left["start"], right["start"]) <= min(left["end"], right["end"])
                if overlap:
                    overlaps.append({"path": path, "a_base_range": left, "b_base_range": right})
    return {"status": "complete", "reason": None, "overlaps": overlaps}


def _direct_parent_evidence(repo: Path, commit: str, expected_parent: str, timeout: float) -> dict[str, Any]:
    result = _run_git(repo, ["cat-file", "-p", f"{commit}^{{commit}}"], timeout=timeout, output_limit=64 * 1024)
    header = result["stdout"].split(b"\n\n", 1)[0]
    parents: list[str] = []
    for line in header.splitlines():
        if line.startswith(b"parent "):
            try:
                parent = line[7:].decode("ascii").lower()
            except UnicodeDecodeError:
                parent = "invalid"
            parents.append(parent if re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", parent) else "invalid")
    return {
        "commit": commit,
        "expected_parent": expected_parent,
        "parents": parents,
        "returncode": result["returncode"],
        "timed_out": result["timed_out"],
        "truncated": result["truncated"],
        "verified": (
            result["returncode"] == 0 and not result["timed_out"] and not result["truncated"]
            and parents == [expected_parent]
        ),
    }


def _write_history_boundary(repo: Path, base_commit: str) -> dict[str, Any]:
    shallow_file = repo / ".git" / "shallow"
    expected = (base_commit + "\n").encode("ascii")
    if shallow_file.exists():
        return {"installed": False, "shallow_commits": [], "shallow_file_sha256": None}
    shallow_file.write_bytes(expected)
    actual = shallow_file.read_bytes()
    return {
        "installed": actual == expected,
        "shallow_commits": actual.decode("ascii", "replace").splitlines() if actual == expected else [],
        "shallow_file_sha256": _sha256(actual),
    }


def _replay_once(
    root: Path,
    object_dirs: list[str],
    object_format: str,
    head_a: str,
    head_b: str,
    timeout: float,
    *,
    history_boundary_commit: str | None = None,
) -> dict[str, Any]:
    temp = Path(tempfile.mkdtemp(prefix="cg-prospective-merge-", dir=root))
    try:
        init = ["init", "--quiet"]
        if object_format == "sha256":
            init.append("--object-format=sha256")
        init.append(os.fspath(temp))
        init_result = _run_git(temp, init, timeout=timeout)
        if init_result["returncode"] != 0 or init_result["timed_out"]:
            return {"status": "GIT_ERROR", "stage": "init", "returncode": init_result["returncode"], "stdout": init_result["stdout"].decode("utf-8", "replace"), "stderr": init_result["stderr"].decode("utf-8", "replace")}
        alternates = temp / ".git" / "objects" / "info" / "alternates"
        alternates.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        alternates.write_text("".join(os.path.realpath(item) + "\n" for item in sorted(set(object_dirs))), encoding="utf-8")
        object_checks = [head_a, head_b]
        if history_boundary_commit is not None:
            object_checks.append(history_boundary_commit)
        for commit in object_checks:
            check = _run_git(temp, ["cat-file", "-e", f"{commit}^{{commit}}"], timeout=timeout)
            if check["returncode"] != 0 or check["timed_out"]:
                return {"status": "GIT_ERROR", "stage": "object-check", "returncode": check["returncode"], "stdout": check["stdout"].decode("utf-8", "replace"), "stderr": check["stderr"].decode("utf-8", "replace")}
        boundary_evidence = None
        if history_boundary_commit is not None:
            parent_evidence = [
                _direct_parent_evidence(temp, head, history_boundary_commit, timeout)
                for head in (head_a, head_b)
            ]
            parents_verified = all(row["verified"] for row in parent_evidence)
            boundary_file_evidence = (
                _write_history_boundary(temp, history_boundary_commit)
                if parents_verified else {"installed": False, "shallow_commits": [], "shallow_file_sha256": None}
            )
            boundary_evidence = {
                "policy": PATCH_HISTORY_BOUNDARY_POLICY,
                "base_commit": history_boundary_commit,
                "shallow_commits": boundary_file_evidence["shallow_commits"],
                "shallow_file_sha256": boundary_file_evidence["shallow_file_sha256"],
                "head_parents": parent_evidence,
                "verified": parents_verified and boundary_file_evidence["installed"],
            }
            if not boundary_evidence["verified"]:
                return {
                    "status": "GIT_ERROR",
                    "stage": "history-boundary",
                    "returncode": next((row["returncode"] for row in parent_evidence if not row["verified"]), 1),
                    "stdout": "",
                    "stderr": "",
                    "conflict_paths": [],
                    "text_conflict_regions": {},
                    "merge_timed_out": any(row["timed_out"] for row in parent_evidence),
                    "merge_output_truncated": any(row["truncated"] for row in parent_evidence),
                    "history_boundary": boundary_evidence,
                }
        checkout = _run_git(temp, ["checkout", "--quiet", "--detach", head_a], timeout=timeout)
        if checkout["returncode"] != 0 or checkout["timed_out"]:
            return {"status": "GIT_ERROR", "stage": "checkout", "returncode": checkout["returncode"], "stdout": checkout["stdout"].decode("utf-8", "replace"), "stderr": checkout["stderr"].decode("utf-8", "replace"), "history_boundary": boundary_evidence} if boundary_evidence is not None else {"status": "GIT_ERROR", "stage": "checkout", "returncode": checkout["returncode"], "stdout": checkout["stdout"].decode("utf-8", "replace"), "stderr": checkout["stderr"].decode("utf-8", "replace")}
        merge = _run_git(
            temp,
            ["-c", "core.hooksPath=/dev/null", "-c", "merge.conflictstyle=merge", "merge", "--no-commit", "--no-ff", "--no-edit", "--no-stat", "--strategy=ort", head_b],
            timeout=timeout,
        )
        unmerged = _run_git(temp, ["ls-files", "-u", "-z"], timeout=timeout)
        if unmerged["returncode"] != 0 or unmerged["timed_out"]:
            return {"status": "GIT_ERROR", "stage": "inspect-index", "returncode": unmerged["returncode"], "stdout": unmerged["stdout"].decode("utf-8", "replace"), "stderr": unmerged["stderr"].decode("utf-8", "replace"), "history_boundary": boundary_evidence} if boundary_evidence is not None else {"status": "GIT_ERROR", "stage": "inspect-index", "returncode": unmerged["returncode"], "stdout": unmerged["stdout"].decode("utf-8", "replace"), "stderr": unmerged["stderr"].decode("utf-8", "replace")}
        paths = _conflict_paths(unmerged["stdout"])
        markers: dict[str, Any] = {}
        if paths:
            for rel in paths:
                candidate = temp / rel
                try:
                    if os.path.commonpath([os.path.realpath(candidate), os.path.realpath(temp)]) != os.path.realpath(temp):
                        markers[rel] = {"regions": 0, "truncated": False}
                        continue
                except ValueError:
                    markers[rel] = {"regions": 0, "truncated": False}
                    continue
                regions, truncated = _marker_regions(candidate)
                markers[rel] = {"regions": regions, "truncated": truncated}
        if merge["timed_out"] or merge["truncated"]:
            status = "GIT_ERROR"
        elif merge["returncode"] == 0 and not paths:
            status = "CLEAN"
        elif merge["returncode"] == 1 and paths:
            status = "TEXT_CONFLICT" if any(row["regions"] for row in markers.values()) else "NON_TEXT_CONFLICT"
            if any(row["regions"] is None for row in markers.values()):
                status = "UNQUALIFIED"
        else:
            status = "GIT_ERROR"
        replay = {
            "status": status,
            "returncode": merge["returncode"],
            "stdout": merge["stdout"].decode("utf-8", "replace"),
            "stderr": merge["stderr"].decode("utf-8", "replace"),
            "conflict_paths": paths,
            "text_conflict_regions": markers,
            "merge_timed_out": merge["timed_out"],
            "merge_output_truncated": merge["truncated"],
        }
        if boundary_evidence is not None:
            replay["history_boundary"] = boundary_evidence
        return replay
    finally:
        shutil.rmtree(temp, ignore_errors=True)


def _same_replay(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return _canonical(a) == _canonical(b)


def replay_pair(*, ledger: Path, pair_id: str, timeout_seconds: int = 60) -> dict[str, Any]:
    if timeout_seconds < 1 or timeout_seconds > MAX_TIMEOUT_SECONDS:
        raise HarvestError(f"timeout must be between 1 and {MAX_TIMEOUT_SECONDS} seconds")
    with _locked_ledger(ledger) as (fd, rows):
        freeze = _freeze_row(rows, pair_id)
        _require_ledger_outside_repo(ledger, Path(freeze["repository"]["path"]))
        start_rows = _events(rows, "start", pair_id)
        head_rows = _events(rows, "head", pair_id)
        task_order = [row["task_id"] for row in freeze["tasks"]]
        starts_by_task = {row["task_id"]: row for row in start_rows}
        by_task = {row["task_id"]: row for row in head_rows}
        if set(starts_by_task) != set(task_order) or len(start_rows) != 2:
            raise HarvestError("replay requires one clean pre-start capture for each frozen task")
        if set(by_task) != set(task_order) or len(head_rows) != 2:
            raise HarvestError("replay requires exactly one completed head for each frozen task")
        head_a, head_b = (by_task[task_order[0]], by_task[task_order[1]])
        start_a, start_b = (starts_by_task[task_order[0]], starts_by_task[task_order[1]])
        input_identity = _sha256(_canonical({
            "freeze_sha256": freeze["freeze_sha256"],
            "head_sha256": [head_a["head_sha256"], head_b["head_sha256"]],
            "protocol": PROTOCOL,
            "git_merge": ["merge", "--no-commit", "--no-ff", "--strategy=ort"],
        }))
        provenance_reasons = _validate_recorded_head(freeze, start_a, head_a) + _validate_recorded_head(freeze, start_b, head_b)
        reasons = list(provenance_reasons)
        git_errors: list[str] = []
        if start_a["worktree_path"] == start_b["worktree_path"]:
            reasons.append("the two tasks must use separate worktrees")
        try:
            replay_git_version = _git_text(Path(head_a["worktree_path"]), ["--version"])
        except HarvestError:
            replay_git_version = None
            git_errors.append("Git version could not be read at replay time")
        if replay_git_version is not None and replay_git_version != freeze["repository"]["git_version"]:
            reasons.append("Git version differs from the frozen version")
        base = freeze["repository"]["base_commit"]
        head_ids = [head_a["head_commit"], head_b["head_commit"]]
        if len(set(head_ids)) != 2:
            reasons.append("the two completed heads are identical")
        if any(row["head_tree"] == freeze["repository"]["base_tree"] for row in (head_a, head_b)):
            reasons.append("one or more outputs have no tree change from base")
        if head_a["head_tree"] == head_b["head_tree"]:
            reasons.append("the two output trees are identical")
        combined_path = Path(tempfile.mkdtemp(prefix="cg-prospective-replay-"))
        runs: list[dict[str, Any]] = []
        line_labels: dict[str, Any] = {"status": "unavailable", "reason": "pair provenance did not qualify", "overlaps": []}
        path_labels: dict[str, Any] = {"a_changed_paths": [], "b_changed_paths": [], "file_overlap_paths": [], "code_overlap_paths": []}
        try:
            scratch_init = ["init", "--quiet"]
            if freeze["repository"]["object_format"] == "sha256":
                scratch_init.append("--object-format=sha256")
            scratch_init.append(os.fspath(combined_path))
            init = _run_git(combined_path, scratch_init, timeout=timeout_seconds)
            if init["returncode"] != 0 or init["timed_out"]:
                git_errors.append("isolated replay repository could not initialize")
            else:
                alternate_file = combined_path / ".git" / "objects" / "info" / "alternates"
                alternate_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                object_dirs = [head_a["object_dir"], head_b["object_dir"]]
                alternate_file.write_text("".join(os.path.realpath(item) + "\n" for item in sorted(set(object_dirs))), encoding="utf-8")
                for commit in [base, *head_ids]:
                    checked = _run_git(combined_path, ["cat-file", "-e", f"{commit}^{{commit}}"], timeout=timeout_seconds)
                    if checked["returncode"] != 0 or checked["timed_out"]:
                        git_errors.append("one or more frozen Git objects are unavailable to isolated replay")
                        break
                if not reasons and not git_errors:
                    common = _run_git(combined_path, ["merge-base", "--all", *head_ids], timeout=timeout_seconds)
                    merge_bases = common["stdout"].decode("ascii", "replace").strip().splitlines()
                    if common["returncode"] != 0 or common["timed_out"]:
                        git_errors.append("Git could not verify the common merge base")
                    elif merge_bases != [base]:
                        reasons.append("the two outputs do not have the frozen base as their sole merge base")
                    else:
                        paths_a = _changed_paths(combined_path, base, head_ids[0], timeout_seconds)
                        paths_b = _changed_paths(combined_path, base, head_ids[1], timeout_seconds)
                        overlap = sorted(set(paths_a) & set(paths_b))
                        code_overlap = [path for path in overlap if Path(path).suffix.lower() in CODE_SUFFIXES]
                        path_labels = {
                            "a_changed_paths": paths_a,
                            "b_changed_paths": paths_b,
                            "file_overlap_paths": overlap,
                            "file_overlap": bool(overlap),
                            "code_overlap_paths": code_overlap,
                            "code_overlap": bool(code_overlap),
                        }
                        line_labels = _line_overlaps(
                            combined_path, base, head_ids[0], head_ids[1], overlap,
                            time.monotonic() + timeout_seconds,
                        )
                        line_labels["line_overlap"] = bool(line_labels["overlaps"]) if line_labels["status"] == "complete" else None
                        for _ in range(2):
                            runs.append(_replay_once(
                                combined_path,
                                object_dirs,
                                freeze["repository"]["object_format"],
                                head_ids[0],
                                head_ids[1],
                                timeout_seconds,
                            ))
        except (HarvestError, OSError) as exc:
            git_errors.append("isolated replay could not complete: " + type(exc).__name__)
        finally:
            shutil.rmtree(combined_path, ignore_errors=True)

        repeated = len(runs) == 2 and _same_replay(runs[0], runs[1])
        replay_status = "UNQUALIFIED"
        label: str | None = None
        if reasons:
            replay_status = "UNQUALIFIED"
        elif git_errors:
            replay_status = "GIT_ERROR"
            reasons.extend(git_errors)
        elif not repeated:
            replay_status = "UNQUALIFIED"
            reasons.append("two isolated Git replay runs did not produce identical records")
        elif runs and runs[0]["status"] in {"CLEAN", "TEXT_CONFLICT"}:
            replay_status = runs[0]["status"]
            label = runs[0]["status"]
        elif runs and runs[0]["status"] == "NON_TEXT_CONFLICT":
            replay_status = "NON_TEXT_CONFLICT"
            reasons.append("Git reported conflicts but no textual conflict markers were established")
        elif runs and runs[0]["status"] == "GIT_ERROR":
            replay_status = "GIT_ERROR"
            reasons.append("Git replay returned an error or exceeded a bound")
        else:
            replay_status = "UNQUALIFIED"
            reasons.append("textual conflict qualification was incomplete")

        result_core = {
            "event": "replay",
            "pair_id": pair_id,
            "recorded_at_utc": _now(),
            "input_sha256": input_identity,
            "status": replay_status,
            "observed_status": replay_status,
            "label": label,
            "observed_label": label,
            "qualifies": label in {"CLEAN", "TEXT_CONFLICT"},
            "provenance_ok": not provenance_reasons,
            "repeat_identical": repeated,
            "reasons": reasons,
            "git_version_at_freeze": freeze["repository"]["git_version"],
            "git_version_at_replay": replay_git_version,
            "merge_runs": runs,
            "path_labels": path_labels,
            "line_labels": line_labels,
        }
        result_core["outcome_sha256"] = _sha256(_canonical({key: value for key, value in result_core.items() if key != "recorded_at_utc"}))
        prior = [row for row in _events(rows, "replay", pair_id) if row.get("input_sha256") == input_identity]
        if any(row.get("outcome_sha256") == result_core["outcome_sha256"] for row in prior):
            history_differs = len({row.get("outcome_sha256") for row in prior}) > 1
            return {
                "reused": True,
                "pair_id": pair_id,
                "status": "UNQUALIFIED" if history_differs else replay_status,
                "label": None if history_differs else label,
                "qualifies": False if history_differs else result_core["qualifies"],
                "repeat_identical": repeated,
                "outcome_sha256": result_core["outcome_sha256"],
            }
        if prior:
            result_core["prior_outcomes_differ"] = True
            result_core["status"] = "UNQUALIFIED"
            result_core["label"] = None
            result_core["qualifies"] = False
            result_core["reasons"].append("a prior replay for the same frozen heads produced a different outcome")
            replay_status = "UNQUALIFIED"
            label = None
        _append_event(fd, result_core)
    return {
        "reused": False,
        "pair_id": pair_id,
        "status": replay_status,
        "label": label,
        "qualifies": result_core["qualifies"],
        "repeat_identical": repeated,
        "outcome_sha256": result_core["outcome_sha256"],
    }


def _git_evidence(result: dict[str, Any]) -> dict[str, Any]:
    return {
        "returncode": result["returncode"],
        "timed_out": result["timed_out"],
        "truncated": result["truncated"],
        "stdout_sha256": _sha256(result["stdout"]),
        "stderr_sha256": _sha256(result["stderr"]),
    }


def _patch_capture_identity(row: dict[str, Any]) -> str:
    keys = (
        "task_id", "brief_sha256", "slots_sha256", "patch_capture_status", "patch",
        "completed_at_utc", "completion_evidence", "first_output_attestation",
    )
    return _sha256(_canonical({key: row[key] for key in keys}))


def _verify_patch_captures(
    ledger: Path,
    freeze: dict[str, Any],
    slots: dict[str, Any],
    rows: list[dict[str, Any]],
) -> tuple[dict[str, bytes | None], list[str]]:
    tasks = [task["task_id"] for task in freeze["tasks"]]
    captures = {row.get("task_id"): row for row in rows}
    reasons: list[str] = []
    patch_bytes: dict[str, bytes | None] = {}
    if len(rows) != 2 or set(captures) != set(tasks):
        return {}, ["both frozen tasks must have exactly one patch capture"]
    slots_by_task = {slot["task_id"]: slot for slot in slots["slots"]}
    for task in freeze["tasks"]:
        task_id = task["task_id"]
        row = captures[task_id]
        slot = slots_by_task.get(task_id)
        try:
            if slot is None:
                raise KeyError("slot")
            if row.get("patch_capture_sha256") != _patch_capture_identity(row):
                raise HarvestError("capture identity mismatch")
            if row.get("brief_sha256") != task["brief_sha256"] or row.get("slots_sha256") != slots["slots_sha256"]:
                raise HarvestError("capture is not bound to the frozen task slots")
            patch = row["patch"]
            if patch.get("source_path") != slot["patch_path"]:
                raise HarvestError("capture source does not match its reserved patch slot")
            completed = _timestamp(row["completed_at_utc"], "completion time")
            if completed <= max(
                _timestamp(freeze["recorded_at_utc"], "freeze record time"),
                _timestamp(slots["recorded_at_utc"], "patch-slot capture time"),
            ) or completed > dt.datetime.now(dt.timezone.utc):
                raise HarvestError("completion time must be after freeze and patch-slot capture, and not in the future")
            evidence = row["completion_evidence"]
            evidence_raw = _private_capture_file(Path(evidence["path"]), MAX_EVIDENCE_BYTES)
            assert evidence_raw is not None
            if not evidence_raw:
                raise HarvestError("completion evidence is empty")
            if _sha256(evidence_raw) != evidence["sha256"] or len(evidence_raw) != evidence["bytes"]:
                raise HarvestError("completion evidence changed")
            _require_ledger_outside_repo(Path(evidence["path"]), Path(freeze["repository"]["path"]))
            capture_status = row["patch_capture_status"]
            if capture_status == "PATCH_UNAVAILABLE":
                if patch.get("sha256") is not None or patch.get("bytes") is not None or patch.get("artifact_path") is not None:
                    raise HarvestError("unavailable patch capture has unexpected bytes")
                patch_bytes[task_id] = None
            elif capture_status in {"CAPTURED", "PATCH_EMPTY"}:
                patch_path = Path(patch["artifact_path"])
                expected_path = Path(os.path.abspath(os.fspath(ledger) + ".patches")) / f"{patch['sha256']}.patch"
                if patch_path != expected_path:
                    raise HarvestError("patch artifact is not content addressed")
                _require_ledger_outside_repo(patch_path, Path(freeze["repository"]["path"]))
                raw = _private_capture_file(patch_path, MAX_PATCH_BYTES)
                assert raw is not None
                if len(raw) != patch["bytes"] or _sha256(raw) != patch["sha256"]:
                    raise HarvestError("captured patch bytes changed")
                if (capture_status == "PATCH_EMPTY") != (len(raw) == 0):
                    raise HarvestError("empty patch status does not match captured bytes")
                if capture_status == "CAPTURED" and not raw:
                    raise HarvestError("captured patch is empty")
                patch_bytes[task_id] = raw
            else:
                raise HarvestError("unknown patch capture status")
        except (HarvestError, OSError, KeyError, TypeError, ValueError):
            reasons.append(f"{task_id}: patch or completion evidence could not be verified")
            patch_bytes[task_id] = None
    return patch_bytes, reasons


def _apply_patches_independently(
    freeze: dict[str, Any],
    patch_rows: list[dict[str, Any]],
    patch_bytes: dict[str, bytes | None],
    timeout_seconds: int,
) -> tuple[Path | None, list[dict[str, Any]], list[str], list[str]]:
    repository = freeze["repository"]
    base = repository["base_commit"]
    base_tree = repository["base_tree"]
    tasks = [task["task_id"] for task in freeze["tasks"]]
    captures = {row["task_id"]: row for row in patch_rows}
    temp = Path(tempfile.mkdtemp(prefix="cg-prospective-patch-apply-"))
    applications: list[dict[str, Any]] = []
    heads: list[str] = []
    errors: list[str] = []

    init_args = ["init", "--quiet"]
    if repository["object_format"] == "sha256":
        init_args.append("--object-format=sha256")
    init_args.append(os.fspath(temp))
    init = _run_git(temp, init_args, timeout=timeout_seconds, output_limit=64 * 1024)
    if init["returncode"] != 0 or init["timed_out"] or init["truncated"]:
        shutil.rmtree(temp, ignore_errors=True)
        return None, [], [], ["temporary Git object store could not initialize"]

    object_dir = temp / ".git" / "objects"
    alternate_file = object_dir / "info" / "alternates"
    alternate_file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    alternate_file.write_text(os.path.realpath(repository["object_dir"]) + "\n", encoding="utf-8")
    base_check = _run_git(temp, ["cat-file", "-e", f"{base}^{{commit}}"], timeout=timeout_seconds, output_limit=64 * 1024)
    tree_check = _run_git(temp, ["rev-parse", "--verify", f"{base}^{{tree}}"], timeout=timeout_seconds, output_limit=64 * 1024)
    if (
        base_check["returncode"] != 0 or base_check["timed_out"] or base_check["truncated"]
        or tree_check["returncode"] != 0 or tree_check["timed_out"] or tree_check["truncated"]
    ):
        shutil.rmtree(temp, ignore_errors=True)
        return None, [], [], ["frozen base objects are unavailable in the temporary Git object store"]
    if tree_check["stdout"].decode("ascii", "replace").strip().lower() != base_tree:
        shutil.rmtree(temp, ignore_errors=True)
        return None, [], [], ["temporary Git object store resolved a different frozen base tree"]
    apply_boundary = _write_history_boundary(temp, base)
    if not apply_boundary["installed"]:
        shutil.rmtree(temp, ignore_errors=True)
        return None, [], [], ["temporary Git object store could not mark only the verified frozen base as its history boundary"]

    freeze_time = _timestamp(freeze["recorded_at_utc"], "freeze record time")
    git_date = freeze_time.strftime("%Y-%m-%dT%H:%M:%S+0000")
    for index, task_id in enumerate(tasks):
        capture = captures[task_id]
        raw = patch_bytes.get(task_id)
        if capture["patch_capture_status"] == "PATCH_UNAVAILABLE":
            applications.append({"task_id": task_id, "status": "PATCH_UNAVAILABLE", "patch_sha256": None})
            continue
        if capture["patch_capture_status"] == "PATCH_EMPTY":
            applications.append({"task_id": task_id, "status": "PATCH_EMPTY", "patch_sha256": capture["patch"]["sha256"]})
            continue
        if raw is None:
            applications.append({"task_id": task_id, "status": "UNVERIFIED", "patch_sha256": capture["patch"].get("sha256")})
            continue
        index_file = temp / f"index-{index}"
        env = {"GIT_INDEX_FILE": os.fspath(index_file)}
        read_tree = _run_git(temp, ["read-tree", base], timeout=timeout_seconds, env=env, output_limit=64 * 1024)
        if read_tree["returncode"] != 0 or read_tree["timed_out"] or read_tree["truncated"]:
            errors.append("temporary Git index could not load the frozen base")
            applications.append({"task_id": task_id, "status": "GIT_ERROR", "patch_sha256": capture["patch"]["sha256"], "read_tree": _git_evidence(read_tree)})
            continue
        patch_path = Path(capture["patch"]["artifact_path"])
        check = _run_git(
            temp, ["apply", "--cached", "--check", "--whitespace=nowarn", "--", os.fspath(patch_path)],
            timeout=timeout_seconds, env=env, output_limit=64 * 1024,
        )
        application = {
            "task_id": task_id,
            "patch_sha256": capture["patch"]["sha256"],
            "apply_check": _git_evidence(check),
        }
        if check["timed_out"] or check["truncated"]:
            errors.append("patch validation exceeded a subprocess bound")
            application["status"] = "GIT_ERROR"
            applications.append(application)
            continue
        if check["returncode"] != 0:
            application["status"] = "PATCH_INVALID"
            applications.append(application)
            continue
        apply_result = _run_git(
            temp, ["apply", "--cached", "--whitespace=nowarn", "--", os.fspath(patch_path)],
            timeout=timeout_seconds, env=env, output_limit=64 * 1024,
        )
        application["apply"] = _git_evidence(apply_result)
        if apply_result["timed_out"] or apply_result["truncated"]:
            errors.append("patch application exceeded a subprocess bound")
            application["status"] = "GIT_ERROR"
            applications.append(application)
            continue
        if apply_result["returncode"] != 0:
            application["status"] = "PATCH_INVALID"
            applications.append(application)
            continue
        write_tree = _run_git(temp, ["write-tree"], timeout=timeout_seconds, env=env, output_limit=64 * 1024)
        if write_tree["returncode"] != 0 or write_tree["timed_out"] or write_tree["truncated"]:
            errors.append("temporary Git index could not write a tree")
            application["status"] = "GIT_ERROR"
            application["write_tree"] = _git_evidence(write_tree)
            applications.append(application)
            continue
        tree = write_tree["stdout"].decode("ascii", "replace").strip().lower()
        application["tree"] = tree
        if tree == base_tree:
            application["status"] = "PATCH_INVALID"
            application["reason"] = "patch leaves the frozen base tree unchanged"
            applications.append(application)
            continue
        commit_result = _run_git(
            temp,
            ["commit-tree", tree, "-p", base, "-m", "Captured prospective patch"],
            timeout=timeout_seconds,
            env={**env, "GIT_AUTHOR_DATE": git_date, "GIT_COMMITTER_DATE": git_date},
            output_limit=64 * 1024,
        )
        if commit_result["returncode"] != 0 or commit_result["timed_out"] or commit_result["truncated"]:
            errors.append("temporary Git commit object could not be created")
            application["status"] = "GIT_ERROR"
            application["commit"] = _git_evidence(commit_result)
            applications.append(application)
            continue
        commit = commit_result["stdout"].decode("ascii", "replace").strip().lower()
        application["commit"] = commit
        parent_verification = _direct_parent_evidence(temp, commit, base, timeout_seconds)
        application["parent_verification"] = parent_verification
        if not parent_verification["verified"]:
            errors.append("temporary patch commit is not a verified direct child of the frozen base")
            application["status"] = "GIT_ERROR"
            applications.append(application)
            continue
        application["status"] = "APPLIED"
        applications.append(application)
        heads.append(commit)
    return temp, applications, heads, errors


def replay_patch_pair(*, ledger: Path, pair_id: str, timeout_seconds: int = 60) -> dict[str, Any]:
    if timeout_seconds < 1 or timeout_seconds > MAX_TIMEOUT_SECONDS:
        raise HarvestError(f"timeout must be between 1 and {MAX_TIMEOUT_SECONDS} seconds")
    with _locked_ledger(ledger) as (fd, rows):
        freeze = _freeze_row(rows, pair_id)
        repository = freeze["repository"]
        _require_ledger_outside_repo(ledger, Path(repository["path"]))
        if _events(rows, "start", pair_id) or _events(rows, "head", pair_id):
            raise HarvestError("patch replay cannot be mixed with worktree start or head records")
        slots = _patch_slots_row(rows, pair_id)
        patch_rows = _events(rows, "patch", pair_id)
        task_order = [task["task_id"] for task in freeze["tasks"]]
        if len(slots.get("slots", [])) != 2 or {slot.get("task_id") for slot in slots["slots"]} != set(task_order):
            raise HarvestError("patch replay requires two captured slots for the frozen tasks")
        if len(patch_rows) != 2 or {row.get("task_id") for row in patch_rows} != set(task_order):
            raise HarvestError("patch replay requires one immutable capture for each frozen task")
        slots_identity_valid = (
            slots.get("slots_sha256") == _patch_slots_identity(slots)
            and slots.get("freeze_sha256") == freeze.get("freeze_sha256")
            and slots.get("base_commit") == repository.get("base_commit")
            and slots.get("base_tree") == repository.get("base_tree")
        )
        captures_by_task = {row["task_id"]: row for row in patch_rows}
        patch_rows = [captures_by_task[task_id] for task_id in task_order]
        input_identity = _sha256(_canonical({
            "freeze_sha256": freeze["freeze_sha256"],
            "slots_sha256": slots["slots_sha256"],
            "patch_capture_sha256": [row["patch_capture_sha256"] for row in patch_rows],
            "protocol": PROTOCOL,
            "patch_replay": {
                "method_version": PATCH_REPLAY_METHOD_VERSION,
                "history_boundary_policy": PATCH_HISTORY_BOUNDARY_POLICY,
                "commands": ["git apply --cached", "merge --strategy=ort"],
            },
        }))

        reasons: list[str] = []
        if not slots_identity_valid:
            reasons.append("patch slots do not match the frozen plan")
        seed_evidence: dict[str, Any] | None = None
        try:
            seed_evidence = _verify_patch_seed(freeze, timeout=timeout_seconds)
        except HarvestError:
            reasons.append("the frozen source repository or base tree no longer verifies")
        patch_bytes, capture_reasons = _verify_patch_captures(ledger, freeze, slots, patch_rows)
        reasons.extend(capture_reasons)

        path_labels: dict[str, Any] = {
            "a_changed_paths": [], "b_changed_paths": [], "file_overlap_paths": [],
            "code_overlap_paths": [], "file_overlap": False, "code_overlap": False,
        }
        line_labels: dict[str, Any] = {"status": "unavailable", "reason": "patch pair did not qualify", "overlaps": [], "line_overlap": None}
        applications: list[dict[str, Any]] = []
        merge_runs: list[dict[str, Any]] = []
        merge_base_evidence: dict[str, Any] | None = None
        history_boundary: dict[str, Any] = {
            "policy": PATCH_HISTORY_BOUNDARY_POLICY,
            "base_commit": repository["base_commit"],
            "base_tree": repository["base_tree"],
            "application_repository": {"installed": False, "shallow_commits": [], "shallow_file_sha256": None},
            "synthetic_heads": [],
            "isolated_merge_repositories": [],
        }
        scratch: Path | None = None
        status = "UNQUALIFIED"
        label: str | None = None
        repeated = False
        try:
            if reasons:
                status = "UNQUALIFIED"
            else:
                scratch, applications, head_ids, git_errors = _apply_patches_independently(
                    freeze, patch_rows, patch_bytes, timeout_seconds,
                )
                reasons.extend(git_errors)
                history_boundary["application_repository"] = {
                    "installed": scratch is not None,
                    "shallow_commits": [repository["base_commit"]] if scratch is not None else [],
                    "shallow_file_sha256": _sha256((repository["base_commit"] + "\n").encode("ascii")) if scratch is not None else None,
                }
                history_boundary["synthetic_heads"] = [
                    {
                        "commit": application.get("commit"),
                        "parents": application.get("parent_verification", {}).get("parents", []),
                        "verified": application.get("parent_verification", {}).get("verified", False),
                    }
                    for application in applications if application.get("commit")
                ]
                if git_errors:
                    status = "GIT_ERROR"
                else:
                    application_statuses = [application["status"] for application in applications]
                    capture_statuses = [row["patch_capture_status"] for row in patch_rows]
                    if "PATCH_UNAVAILABLE" in capture_statuses:
                        status = "PATCH_UNAVAILABLE"
                        reasons.append("one or more captured patch slots were unavailable")
                    elif "PATCH_EMPTY" in capture_statuses:
                        status = "PATCH_EMPTY"
                        reasons.append("one or more captured patches were empty")
                    elif "PATCH_INVALID" in application_statuses:
                        status = "PATCH_INVALID"
                        reasons.append("one or more captured patches could not be applied to the frozen base")
                    elif application_statuses == ["APPLIED", "APPLIED"] and patch_bytes[task_order[0]] == patch_bytes[task_order[1]]:
                        status = "PATCH_DUPLICATE"
                        reasons.append("both tasks produced identical patch bytes")
                    elif application_statuses != ["APPLIED", "APPLIED"] or len(head_ids) != 2 or scratch is None:
                        status = "GIT_ERROR"
                        reasons.append("patch application did not produce two independent output trees")
                    elif head_ids[0] == head_ids[1] or applications[0].get("tree") == applications[1].get("tree"):
                        status = "UNQUALIFIED"
                        reasons.append("the two patches produce the same output tree")
                    else:
                        try:
                            seed_evidence = _verify_patch_seed(freeze, timeout=timeout_seconds)
                        except HarvestError:
                            seed_evidence = None
                            status = "UNQUALIFIED"
                            reasons.append("the frozen source changed during patch replay")
                        if not reasons:
                            object_dirs = [os.fspath(scratch / ".git" / "objects"), repository["object_dir"]]
                            common = _run_git(scratch, ["merge-base", "--all", *head_ids], timeout=timeout_seconds)
                            bases = common["stdout"].decode("ascii", "replace").strip().splitlines()
                            merge_base_evidence = {
                                "command": "git merge-base --all",
                                "base_commit": repository["base_commit"],
                                "head_commits": head_ids,
                                "bases": bases,
                                "returncode": common["returncode"],
                                "timed_out": common["timed_out"],
                                "truncated": common["truncated"],
                                "verified": (
                                    common["returncode"] == 0 and not common["timed_out"]
                                    and not common["truncated"] and bases == [repository["base_commit"]]
                                ),
                            }
                            if common["returncode"] != 0 or common["timed_out"] or common["truncated"]:
                                status = "GIT_ERROR"
                                reasons.append("Git could not verify the patch commits' common base")
                            elif bases != [repository["base_commit"]]:
                                status = "UNQUALIFIED"
                                reasons.append("independent patch commits do not have the frozen base as their sole merge base")
                            else:
                                try:
                                    paths_a = _changed_paths(scratch, repository["base_commit"], head_ids[0], timeout_seconds)
                                    paths_b = _changed_paths(scratch, repository["base_commit"], head_ids[1], timeout_seconds)
                                    overlap = sorted(set(paths_a) & set(paths_b))
                                    code_overlap = [path for path in overlap if Path(path).suffix.lower() in CODE_SUFFIXES]
                                    path_labels = {
                                        "a_changed_paths": paths_a,
                                        "b_changed_paths": paths_b,
                                        "file_overlap_paths": overlap,
                                        "file_overlap": bool(overlap),
                                        "code_overlap_paths": code_overlap,
                                        "code_overlap": bool(code_overlap),
                                    }
                                    line_labels = _line_overlaps(
                                        scratch, repository["base_commit"], head_ids[0], head_ids[1], overlap,
                                        time.monotonic() + timeout_seconds,
                                    )
                                    line_labels["line_overlap"] = bool(line_labels["overlaps"]) if line_labels["status"] == "complete" else None
                                except HarvestError:
                                    status = "GIT_ERROR"
                                    reasons.append("Git could not produce bounded patch path or line evidence")
                                if not reasons:
                                    for _ in range(2):
                                        raw_run = _replay_once(
                                            scratch, object_dirs, repository["object_format"],
                                            head_ids[0], head_ids[1], timeout_seconds,
                                            history_boundary_commit=repository["base_commit"],
                                        )
                                        run_boundary = raw_run.get("history_boundary")
                                        if run_boundary is not None:
                                            history_boundary["isolated_merge_repositories"].append(run_boundary)
                                        merge_runs.append({
                                            "status": raw_run["status"],
                                            "returncode": raw_run.get("returncode"),
                                            "stdout_sha256": _sha256(raw_run.get("stdout", "").encode("utf-8", "replace")),
                                            "stderr_sha256": _sha256(raw_run.get("stderr", "").encode("utf-8", "replace")),
                                            "conflict_paths": raw_run.get("conflict_paths", []),
                                            "text_conflict_regions": raw_run.get("text_conflict_regions", {}),
                                            "merge_timed_out": raw_run.get("merge_timed_out", False),
                                            "merge_output_truncated": raw_run.get("merge_output_truncated", False),
                                            "history_boundary": run_boundary,
                                        })
                                    repeated = len(merge_runs) == 2 and _same_replay(merge_runs[0], merge_runs[1])
                                    if not repeated:
                                        status = "UNQUALIFIED"
                                        reasons.append("two isolated Git merge runs did not produce identical records")
                                    elif merge_runs[0]["status"] in {"CLEAN", "TEXT_CONFLICT"}:
                                        status = merge_runs[0]["status"]
                                        label = status
                                    elif merge_runs[0]["status"] == "NON_TEXT_CONFLICT":
                                        status = "NON_TEXT_CONFLICT"
                                        reasons.append("Git reported conflicts without verified text conflict markers")
                                    elif merge_runs[0]["status"] == "GIT_ERROR":
                                        status = "GIT_ERROR"
                                        reasons.append("Git merge replay returned an error or exceeded a bound")
                                    else:
                                        status = "UNQUALIFIED"
                                        reasons.append("textual conflict qualification was incomplete")
        except (HarvestError, OSError) as exc:
            status = "GIT_ERROR"
            label = None
            reasons.append("isolated patch replay could not complete: " + type(exc).__name__)
        finally:
            if scratch is not None:
                shutil.rmtree(scratch, ignore_errors=True)

        result_core = {
            "event": "patch_replay",
            "pair_id": pair_id,
            "recorded_at_utc": _now(),
            "input_sha256": input_identity,
            "status": status,
            "observed_status": status,
            "label": label,
            "observed_label": label,
            "qualifies": label in {"CLEAN", "TEXT_CONFLICT"},
            "provenance_ok": seed_evidence is not None and not capture_reasons and slots_identity_valid,
            "repeat_identical": repeated,
            "reasons": reasons,
            "base_evidence": seed_evidence,
            "method_version": PATCH_REPLAY_METHOD_VERSION,
            "history_boundary": history_boundary,
            "merge_base_evidence": merge_base_evidence,
            "patch_capture_sha256": [row["patch_capture_sha256"] for row in patch_rows],
            "patch_applications": applications,
            "merge_runs": merge_runs,
            "path_labels": path_labels,
            "line_labels": line_labels,
        }
        result_core["outcome_sha256"] = _sha256(_canonical({key: value for key, value in result_core.items() if key != "recorded_at_utc"}))
        prior = [row for row in _events(rows, "patch_replay", pair_id) if row.get("input_sha256") == input_identity]
        if any(row.get("outcome_sha256") == result_core["outcome_sha256"] for row in prior):
            history_differs = len({row.get("outcome_sha256") for row in prior}) > 1
            return {
                "reused": True,
                "pair_id": pair_id,
                "status": "UNQUALIFIED" if history_differs else status,
                "label": None if history_differs else label,
                "qualifies": False if history_differs else result_core["qualifies"],
                "repeat_identical": repeated,
                "outcome_sha256": result_core["outcome_sha256"],
            }
        if prior:
            result_core["prior_outcomes_differ"] = True
            result_core["status"] = "UNQUALIFIED"
            result_core["label"] = None
            result_core["qualifies"] = False
            result_core["reasons"].append("a prior patch replay for the same frozen captures produced a different outcome")
            result_core["outcome_sha256"] = _sha256(_canonical({key: value for key, value in result_core.items() if key != "recorded_at_utc" and key != "outcome_sha256"}))
            status = "UNQUALIFIED"
            label = None
        _append_event(fd, result_core)
    return {
        "reused": False,
        "pair_id": pair_id,
        "status": status,
        "label": label,
        "qualifies": result_core["qualifies"],
        "repeat_identical": repeated,
        "outcome_sha256": result_core["outcome_sha256"],
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    freeze = sub.add_parser("freeze", help="freeze a private pre-start pair plan")
    freeze.add_argument("--ledger", type=Path, required=True)
    freeze.add_argument("--repo", type=Path, required=True)
    freeze.add_argument("--pair-id", required=True)
    freeze.add_argument("--base-commit", required=True)
    freeze.add_argument("--planning-cutoff", required=True)
    freeze.add_argument("--task-a-id", required=True)
    freeze.add_argument("--brief-a-file", type=Path, required=True)
    freeze.add_argument("--task-b-id", required=True)
    freeze.add_argument("--brief-b-file", type=Path, required=True)
    freeze.add_argument("--choices-file", type=Path, required=True)
    freeze.add_argument("--confirm-neither-started", action="store_true", required=True)
    start = sub.add_parser("record-start", help="capture a clean task worktree before launch")
    start.add_argument("--ledger", type=Path, required=True)
    start.add_argument("--pair-id", required=True)
    start.add_argument("--task-id", required=True)
    start.add_argument("--worktree", type=Path, required=True)
    start.add_argument("--confirm-agent-not-started", action="store_true", required=True)
    head = sub.add_parser("record-head", help="record one completed task head")
    head.add_argument("--ledger", type=Path, required=True)
    head.add_argument("--pair-id", required=True)
    head.add_argument("--task-id", required=True)
    head.add_argument("--worktree", type=Path, required=True)
    head.add_argument("--completed-at", required=True)
    head.add_argument("--completion-evidence", type=Path, required=True)
    replay = sub.add_parser("replay", help="replay after both task heads are recorded")
    replay.add_argument("--ledger", type=Path, required=True)
    replay.add_argument("--pair-id", required=True)
    replay.add_argument("--timeout-seconds", type=int, default=60)
    patch_slots = sub.add_parser("prepare-patch-slots", help="reserve both private patch outputs before dispatch")
    patch_slots.add_argument("--ledger", type=Path, required=True)
    patch_slots.add_argument("--pair-id", required=True)
    patch_slots.add_argument("--patch-a-file", type=Path, required=True)
    patch_slots.add_argument("--patch-b-file", type=Path, required=True)
    patch_slots.add_argument("--confirm-neither-started", action="store_true", required=True)
    patch_capture = sub.add_parser("capture-patch", help="bind one first completed patch and completion record")
    patch_capture.add_argument("--ledger", type=Path, required=True)
    patch_capture.add_argument("--pair-id", required=True)
    patch_capture.add_argument("--task-id", required=True)
    patch_capture.add_argument("--completed-at", required=True)
    patch_capture.add_argument("--completion-evidence", type=Path, required=True)
    patch_capture.add_argument("--confirm-first-output", action="store_true", required=True)
    patch_replay = sub.add_parser("replay-patches", help="apply captured patches independently and replay their merge")
    patch_replay.add_argument("--ledger", type=Path, required=True)
    patch_replay.add_argument("--pair-id", required=True)
    patch_replay.add_argument("--timeout-seconds", type=int, default=60)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "freeze":
            result = freeze_pair(
                ledger=args.ledger,
                repo=args.repo,
                pair_id=args.pair_id,
                base_commit=args.base_commit,
                planning_cutoff=args.planning_cutoff,
                task_a_id=args.task_a_id,
                brief_a_file=args.brief_a_file,
                task_b_id=args.task_b_id,
                brief_b_file=args.brief_b_file,
                choices_file=args.choices_file,
                confirm_neither_started=args.confirm_neither_started,
            )
        elif args.command == "record-start":
            result = record_start(
                ledger=args.ledger,
                pair_id=args.pair_id,
                task_id=args.task_id,
                worktree=args.worktree,
                confirm_agent_not_started=args.confirm_agent_not_started,
            )
        elif args.command == "record-head":
            result = record_head(
                ledger=args.ledger,
                pair_id=args.pair_id,
                task_id=args.task_id,
                worktree=args.worktree,
                completed_at=args.completed_at,
                completion_evidence=args.completion_evidence,
            )
        elif args.command == "replay":
            result = replay_pair(ledger=args.ledger, pair_id=args.pair_id, timeout_seconds=args.timeout_seconds)
        elif args.command == "prepare-patch-slots":
            result = prepare_patch_slots(
                ledger=args.ledger,
                pair_id=args.pair_id,
                patch_a_file=args.patch_a_file,
                patch_b_file=args.patch_b_file,
                confirm_neither_started=args.confirm_neither_started,
            )
        elif args.command == "capture-patch":
            result = capture_patch(
                ledger=args.ledger,
                pair_id=args.pair_id,
                task_id=args.task_id,
                completed_at=args.completed_at,
                completion_evidence=args.completion_evidence,
                confirm_first_output=args.confirm_first_output,
            )
        else:
            result = replay_patch_pair(ledger=args.ledger, pair_id=args.pair_id, timeout_seconds=args.timeout_seconds)
    except (HarvestError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0 if result.get("qualifies", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
