"""Development-only pre-start conflict model with base-snapshot localization.

Everything in this module is computed from the two task descriptions, a frozen
base-repository snapshot, and the repository tree. No changed files, diffs,
merge outcomes, PR titles or issue comments created after coding are inputs.
Labels are joined only after the canonical frozen development IDs have been
verified; the sealed test IDs are never materialized with labels here.

The trained artifact stores a hashing text representation (no vocabulary), a
numeric IDF vector, coefficients, a scaler and aggregate metrics. It contains
no task text, pair IDs, repository names or row-level scores.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import tarfile
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Iterable, Sequence

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack, vstack
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import (
    HashingVectorizer,
    TfidfTransformer,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from evaltools import splits
from evaltools.bootstrap import cluster_bootstrap, paired_difference
from evaltools.metrics import average_precision
from evaltools.sealed import verify_manifest

FORMAT = "collisionguard-prestart-learned-2"
LEGACY_FORMAT = "collisionguard-prestart-learned-1"
QUANTILE_LEVELS = (0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70,
                   0.80, 0.90, 0.95, 0.99)
TRUSTED_JOBLIB_CAVEAT = (
    "This joblib/pickle artifact can execute code during load. Load only "
    "artifacts from a source you trust and verify the SHA-256 before use.")
PROTOCOL_VERSION = "prestart-learned-dev-1"
DEFAULT_PROTOCOL = Path("data/natural-cohort-2026-11/prestart-learned-protocol.json")
DEFAULT_MODEL = Path("models/collisionguard-prestart-dev-v1.joblib")

TEXT_N_FEATURES = 262144
TOP_K = 5
CANDIDATE_CAP = 20
LOCALIZER_WEIGHTS = (0.60, 0.25, 0.15)
MAX_ARCHIVE_BYTES = 2 * 1024**3
MAX_FILES = 50000
MAX_TOTAL_BYTES = 128 * 1024**2
MAX_FILE_BYTES = 256 * 1024
MAX_TASK_CHARS = 20000
MAX_TASK_TOKENS = 300
MAX_FILE_TOKENS = 800
MAX_SYMBOLS = 200
MAX_CONTENT_TOKENS_TOTAL = 4_000_000
DENSE_NAMES = (
    "shared_top1",
    "shared_top3_share",
    "shared_top5_share",
    "topk_weighted_overlap",
    "top5_jaccard",
    "candidate_jaccard",
    "best_shared_rank_inverse",
    "shared_dir_share",
    "deepest_shared_dir_depth",
    "log_explicit_a",
    "log_explicit_b",
    "explicit_shared",
    "explicit_cross_hit",
    "localization_confidence",
    "localization_margin",
    "text_word_cosine",
    "text_jaccard",
    "text_containment",
    "length_ratio",
    "log_length",
    "text_x_overlap",
    "explicit_shared_x_text",
)
CANDIDATES = (
    "constant",
    "text_tfidf_cosine",
    "path_overlap",
    "fixed_blend",
    "pair_text_logistic",
    "path_logistic",
    "primary_text_path_logistic",
    "bounded_boosting",
    "v02_dev_refit",
    "primary_plus_agent",
    "primary_plus_repo_metadata",
)
STRONG_COMPARATORS = (
    "text_tfidf_cosine",
    "path_overlap",
    "fixed_blend",
    "pair_text_logistic",
    "path_logistic",
    "bounded_boosting",
    "v02_dev_refit",
)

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
EXPLICIT_PATH_RE = re.compile(
    r"(?<![\w/.-])(?:[\w.-]+/)+[\w.-]+\.[A-Za-z0-9]{1,8}(?![\w/.-])"
)
MODULE_PATH_RE = re.compile(
    r"\b[\w.-]+\.(?:py|pyi|js|jsx|ts|tsx|go|rs|java|cs|rb|php|c|h|cc|"
    r"cpp|hpp|swift|kt|scala|sh|sql|vue|svelte|html|css|scss|lua)\b",
    re.IGNORECASE,
)
BACKTICK_RE = re.compile(r"`([^`\n]{1,160})`")
OBJECT_ID = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})")
SHA256 = re.compile(r"[0-9a-f]{64}")


class GuardError(ValueError):
    """A sealed or non-development identity reached the working set."""


class SnapshotError(ValueError):
    """A base snapshot does not meet the bounded reader contract."""


class ProtocolError(ValueError):
    """The frozen protocol or one of its pinned inputs changed."""


def canonical_json(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    size = 0
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > MAX_ARCHIVE_BYTES:
                raise SnapshotError("archive exceeds the 2 GiB cap")
            digest.update(chunk)
    return digest.hexdigest()


def verify_table_digest(table) -> None:
    expected = table.get("table_sha256")
    body = {key: value for key, value in table.items()
            if key not in ("table_sha256", "built_at")}
    actual = hashlib.sha256(canonical_json(body)).hexdigest()
    if expected != actual:
        raise ProtocolError(
            f"private table digest mismatch: saved {expected}, computed {actual}")


def load_protocol(path=DEFAULT_PROTOCOL) -> dict:
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = document.get("protocol_sha256")
    body = {key: value for key, value in document.items()
            if key != "protocol_sha256"}
    actual = hashlib.sha256(
        canonical_json(body)).hexdigest()
    if expected != actual:
        raise ProtocolError("prestart protocol digest does not match its body")
    if document.get("protocol_version") != PROTOCOL_VERSION:
        raise ProtocolError("unexpected prestart protocol version")
    return document


def normalize_text(value: str) -> str:
    return " ".join((value or "").lower().split())


def _task_tokens(text: str) -> set[str]:
    result = set()
    for raw in TOKEN_RE.findall((text or "")[:MAX_TASK_CHARS]):
        pieces = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", raw).lower()
        for piece in pieces.replace("_", " ").split():
            if len(piece) > 2 and piece not in STOP_WORDS:
                result.add(piece)
                if len(result) >= MAX_TASK_TOKENS:
                    return result
    return result


def _path_tokens(path: str) -> set[str]:
    return {piece for piece in re.findall(r"[a-z0-9]+", path.lower())
            if len(piece) > 1 and piece not in STOP_WORDS}


def _file_tokens(text: str) -> set[str]:
    result = set()
    for raw in TOKEN_RE.findall(text[:MAX_FILE_BYTES]):
        pieces = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", raw).lower()
        for piece in pieces.replace("_", " ").split():
            if len(piece) > 2 and piece not in STOP_WORDS:
                result.add(piece)
                if len(result) >= MAX_FILE_TOKENS:
                    return result
    return result


def _symbols(path: str, text: str) -> set[str]:
    import warnings
    result = set()
    if path.lower().endswith((".py", ".pyi")):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                tree = ast.parse(text)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                      ast.ClassDef)):
                    result.add(node.name.lower())
                    result.update(_task_tokens(node.name))
        except (SyntaxError, ValueError, RecursionError):
            pass
    if not result:
        for name in DECL_RE.findall(text):
            result.add(name.lower())
            result.update(_task_tokens(name))
    return set(sorted(result)[:MAX_SYMBOLS])


def _safe_member(name: str) -> PurePosixPath:
    if not isinstance(name, str) or not name or "\\" in name:
        raise SnapshotError("snapshot contains an invalid member path")
    path = PurePosixPath(name)
    if path.is_absolute() or any(part in ("", ".", "..") for part in path.parts):
        raise SnapshotError("snapshot contains an unsafe member path")
    return path


def _ignored(path: PurePosixPath) -> bool:
    return any(part.lower() in SKIP_DIRS for part in path.parts)


def _is_source(path: PurePosixPath) -> bool:
    return (path.suffix.lower() in SOURCE_SUFFIXES
            or path.name.lower() in SOURCE_NAMES)


def _decode(data: bytes) -> str | None:
    if b"\x00" in data:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


@dataclass(frozen=True)
class FileEntry:
    path: str
    path_tokens: frozenset[str]
    content_tokens: frozenset[str]
    symbols: frozenset[str]


@dataclass
class SnapshotIndex:
    """Bounded, token-only index of one base snapshot."""

    files: list[FileEntry]
    file_count: int
    source_count: int
    index_seconds: float
    content_truncated: bool = False
    archive_sha256: str | None = None

    @classmethod
    def from_directory(cls, root) -> "SnapshotIndex":
        started = time.perf_counter()
        root = Path(root)
        if root.is_symlink() or not root.is_dir():
            raise SnapshotError(f"snapshot directory does not exist: {root}")
        files: list[FileEntry] = []
        total_bytes = 0
        content_tokens_total = 0
        truncated = False
        for current, dirs, names in os.walk(root, topdown=True, followlinks=False):
            current_path = Path(current)
            dirs[:] = sorted(name for name in dirs
                            if name.lower() not in SKIP_DIRS)
            for name in dirs:
                if (current_path / name).is_symlink():
                    raise SnapshotError("snapshot contains a symlink directory")
            for name in sorted(names):
                path = current_path / name
                relative = PurePosixPath(path.relative_to(root).as_posix())
                if _ignored(relative):
                    continue
                if path.is_symlink():
                    raise SnapshotError("snapshot contains a symlink file")
                if not path.is_file():
                    raise SnapshotError("snapshot contains a non-regular file")
                size = path.stat().st_size
                total_bytes += size
                if total_bytes > MAX_TOTAL_BYTES:
                    raise SnapshotError("snapshot exceeds the 128 MiB cap")
                if len(files) >= MAX_FILES:
                    raise SnapshotError("snapshot exceeds the 50,000-file cap")
                content = frozenset()
                symbols = frozenset()
                if _is_source(relative) and size <= MAX_FILE_BYTES:
                    text = _decode(path.read_bytes())
                    if text is not None:
                        if content_tokens_total < MAX_CONTENT_TOKENS_TOTAL:
                            content = frozenset(_file_tokens(text))
                            content_tokens_total += len(content)
                        else:
                            truncated = True
                        symbols = frozenset(_symbols(relative.as_posix(), text))
                files.append(FileEntry(
                    path=relative.as_posix(),
                    path_tokens=frozenset(_path_tokens(relative.as_posix())),
                    content_tokens=content,
                    symbols=symbols,
                ))
        if not files:
            raise SnapshotError("snapshot has no files")
        return cls(files=files, file_count=len(files),
                   source_count=sum(1 for item in files if item.content_tokens),
                   index_seconds=time.perf_counter() - started,
                   content_truncated=truncated)

    @classmethod
    def from_archive(cls, path, expected_sha256: str) -> "SnapshotIndex":
        started = time.perf_counter()
        path = Path(path)
        actual = sha256_file(path)
        if actual != expected_sha256:
            raise SnapshotError("snapshot archive digest mismatch")
        files: list[FileEntry] = []
        total_bytes = 0
        content_tokens_total = 0
        truncated = False
        seen = set()
        try:
            with tarfile.open(path, mode="r|*") as archive:
                for member in archive:
                    if member.isdir():
                        _safe_member(member.name.rstrip("/"))
                        continue
                    member_path = _safe_member(member.name)
                    if not member.isfile():
                        raise SnapshotError(
                            "snapshot has a link or special file")
                    if member_path.as_posix() in seen:
                        raise SnapshotError("snapshot has a duplicate member")
                    seen.add(member_path.as_posix())
                    if len(files) >= MAX_FILES:
                        raise SnapshotError("snapshot exceeds the 50,000-file cap")
                    if member.size < 0 or member.size > MAX_FILE_BYTES:
                        if member.size > MAX_FILE_BYTES:
                            continue
                        raise SnapshotError("snapshot member has a bad size")
                    total_bytes += member.size
                    if total_bytes > MAX_TOTAL_BYTES:
                        raise SnapshotError("snapshot exceeds the 128 MiB cap")
                    if _ignored(member_path):
                        continue
                    content = frozenset()
                    symbols = frozenset()
                    if _is_source(member_path):
                        handle = archive.extractfile(member)
                        if handle is None:
                            raise SnapshotError(
                                "snapshot member cannot be read")
                        text = _decode(handle.read(MAX_FILE_BYTES))
                        if text is not None:
                            if content_tokens_total < MAX_CONTENT_TOKENS_TOTAL:
                                content = frozenset(_file_tokens(text))
                                content_tokens_total += len(content)
                            else:
                                truncated = True
                            symbols = frozenset(
                                _symbols(member_path.as_posix(), text))
                    files.append(FileEntry(
                        path=member_path.as_posix(),
                        path_tokens=frozenset(
                            _path_tokens(member_path.as_posix())),
                        content_tokens=content,
                        symbols=symbols,
                    ))
        except (tarfile.TarError, OSError) as exc:
            if isinstance(exc, SnapshotError):
                raise
            raise SnapshotError(f"cannot read snapshot: {exc}") from exc
        if not files:
            raise SnapshotError("snapshot has no usable files")
        return cls(files=files, file_count=len(files),
                   source_count=sum(1 for item in files if item.content_tokens),
                   index_seconds=time.perf_counter() - started,
                   content_truncated=truncated,
                   archive_sha256=actual)

    def path_map(self) -> dict[str, str]:
        return {item.path.casefold(): item.path for item in self.files}


def explicit_mentions(text: str, index: SnapshotIndex) -> tuple[set[str], int]:
    """Return resolved snapshot paths and the count of path-like mentions."""
    raw: list[str] = []
    raw.extend(EXPLICIT_PATH_RE.findall(text or ""))
    raw.extend(MODULE_PATH_RE.findall(text or ""))
    for token in BACKTICK_RE.findall(text or ""):
        token = token.strip()
        if "/" in token or "." in token:
            raw.append(token)
    path_map = index.path_map()
    resolved: set[str] = set()
    for token in raw:
        value = token.strip().strip("()[]{}<>,;:'\"").replace("\\", "/")
        value = re.sub(r"^\./+", "", value).casefold()
        if not value or len(value) > 240:
            continue
        if value in path_map:
            resolved.add(path_map[value])
            continue
        suffix = "/" + value
        matches = sorted(path for key, path in path_map.items()
                         if key.endswith(suffix))
        if matches:
            resolved.add(matches[0])
    return resolved, len(raw)


def rank_candidates(text: str, index: SnapshotIndex,
                    top_k: int = TOP_K) -> list[dict]:
    query = _task_tokens(text)
    if not query:
        return []
    scored = []
    for item in index.files:
        content_hits = len(query & item.content_tokens)
        path_hits = len(query & item.path_tokens)
        symbol_hits = len(query & item.symbols)
        weight_content, weight_path, weight_symbol = LOCALIZER_WEIGHTS
        score = (weight_content * content_hits / len(query)
                 + weight_path * path_hits / max(1, len(item.path_tokens))
                 + weight_symbol * symbol_hits / len(query))
        if score > 0:
            scored.append((score, item.path))
    scored.sort(key=lambda value: (-value[0], value[1]))
    return [{"path": path, "score": float(score)}
            for score, path in scored[:max(CANDIDATE_CAP, top_k)]]


def _directory(path: str) -> str:
    parent = str(PurePosixPath(path).parent)
    return "" if parent == "." else parent


def localize_pair(task_a: str, task_b: str,
                  index: SnapshotIndex) -> dict:
    """Compute the fixed localization block for one pair."""
    candidates_a = rank_candidates(task_a, index)
    candidates_b = rank_candidates(task_b, index)
    ranked_a = [(item["path"], item["score"]) for item in candidates_a[:TOP_K]]
    ranked_b = [(item["path"], item["score"]) for item in candidates_b[:TOP_K]]
    ranks_a = {path: rank + 1 for rank, (path, _score) in enumerate(ranked_a)}
    ranks_b = {path: rank + 1 for rank, (path, _score) in enumerate(ranked_b)}
    shared = set(ranks_a) & set(ranks_b)
    harmonic = sum(1.0 / value for value in range(1, TOP_K + 1))
    weighted = sum((1.0 / ranks_a[path] + 1.0 / ranks_b[path]) / 2.0
                   for path in shared) / (2.0 * harmonic)
    union = set(ranks_a) | set(ranks_b)
    top5_jaccard = len(shared) / len(union) if union else 0.0
    candidates_union = {item["path"] for item in candidates_a} | {
        item["path"] for item in candidates_b}
    candidate_jaccard = (
        len({item["path"] for item in candidates_a}
            & {item["path"] for item in candidates_b})
        / len(candidates_union) if candidates_union else 0.0)
    best_rank = min((ranks_a[path] + ranks_b[path] for path in shared),
                    default=None)
    dirs_a = {_directory(path) for path, _score in ranked_a}
    dirs_b = {_directory(path) for path, _score in ranked_b}
    shared_dirs = dirs_a & dirs_b
    dir_share = (len(shared_dirs) / max(1, min(len(dirs_a), len(dirs_b)))
                 if shared_dirs else 0.0)
    depth = max((directory.count("/") for directory in shared_dirs),
                default=-1) + 1
    explicit_a, count_a = explicit_mentions(task_a, index)
    explicit_b, count_b = explicit_mentions(task_b, index)
    top5_a = set(ranks_a)
    top5_b = set(ranks_b)
    cross = (len(explicit_a & top5_b) + len(explicit_b & top5_a))
    cross_denominator = len(explicit_a) + len(explicit_b)
    confidence = min(ranked_a[0][1] if ranked_a else 0.0,
                     ranked_b[0][1] if ranked_b else 0.0)
    margin_a = (ranked_a[0][1] - ranked_a[1][1]
                if len(ranked_a) > 1 else ranked_a[0][1] if ranked_a else 0.0)
    margin_b = (ranked_b[0][1] - ranked_b[1][1]
                if len(ranked_b) > 1 else ranked_b[0][1] if ranked_b else 0.0)
    return {
        "shared_top1": 1.0 if ranks_a and ranks_b
        and min(ranks_a, key=ranks_a.get) == min(ranks_b, key=ranks_b.get)
        else 0.0,
        "shared_top3_share": len(shared & {
            path for path, rank in ranks_a.items() if rank <= 3
        } & {path for path, rank in ranks_b.items() if rank <= 3}) / 3.0,
        "shared_top5_share": len(shared) / TOP_K,
        "topk_weighted_overlap": float(weighted),
        "top5_jaccard": float(top5_jaccard),
        "candidate_jaccard": float(candidate_jaccard),
        "best_shared_rank_inverse": (
            1.0 / (1.0 + best_rank) if best_rank is not None else 0.0),
        "shared_dir_share": float(dir_share),
        "deepest_shared_dir_depth": min(depth, 5) / 5.0 if depth > 0 else 0.0,
        "log_explicit_a": math.log1p(count_a),
        "log_explicit_b": math.log1p(count_b),
        "explicit_shared": 1.0 if explicit_a & explicit_b else 0.0,
        "explicit_cross_hit": (
            cross / cross_denominator if cross_denominator else 0.0),
        "localization_confidence": float(confidence),
        "localization_margin": float(min(margin_a, margin_b)),
        "top5_a": top5_a,
        "top5_b": top5_b,
        "shared_top5": sorted(shared),
        "explicit_a": explicit_a,
        "explicit_b": explicit_b,
    }


def text_scalars(task_a: str, task_b: str) -> dict:
    first, second = _task_tokens(task_a), _task_tokens(task_b)
    union = first | second
    intersection = first & second
    return {
        "text_jaccard": len(intersection) / len(union) if union else 0.0,
        "text_containment": (
            len(intersection) / min(len(first), len(second))
            if first and second else 0.0),
        "length_ratio": (
            min(len(task_a), len(task_b)) / max(1, max(len(task_a), len(task_b)))),
        "log_length": math.log1p(len(task_a) + len(task_b)),
    }


@dataclass
class TextEncoder:
    hasher: HashingVectorizer
    tfidf: TfidfTransformer

    def counts(self, documents: Sequence[str]) -> csr_matrix:
        return self.hasher.transform(list(documents))

    def transform(self, documents: Sequence[str]) -> csr_matrix:
        return self.tfidf.transform(self.counts(documents))


def fit_text_encoder(rows: Sequence[dict]) -> TextEncoder:
    documents = [text for row in rows for text in (row["task_a"], row["task_b"])]
    hasher = HashingVectorizer(
        analyzer="word",
        token_pattern=r"(?u)\b\w\w+\b",
        ngram_range=(1, 2),
        n_features=TEXT_N_FEATURES,
        alternate_sign=False,
        norm=None,
        lowercase=True,
        dtype=np.float64,
    )
    tfidf = TfidfTransformer(sublinear_tf=True, use_idf=True, norm="l2")
    tfidf.fit(hasher.transform(documents))
    return TextEncoder(hasher=hasher, tfidf=tfidf)


def pair_text_matrix(encoder: TextEncoder, rows: Sequence[dict]) -> csr_matrix:
    left = encoder.transform([row["task_a"] for row in rows])
    right = encoder.transform([row["task_b"] for row in rows])
    return hstack((left + right, left.multiply(right), abs(left - right)),
                  format="csr")


def text_cosine(encoder: TextEncoder, rows: Sequence[dict]) -> np.ndarray:
    left = encoder.transform([row["task_a"] for row in rows])
    right = encoder.transform([row["task_b"] for row in rows])
    return np.asarray(left.multiply(right).sum(axis=1)).ravel()


def raw_dense(path_rows: Sequence[dict], scalars: Sequence[dict],
              cosines: Sequence[float]) -> np.ndarray:
    values = []
    for path_row, scalar, cosine in zip(path_rows, scalars, cosines):
        overlap = path_row["topk_weighted_overlap"]
        values.append([
            path_row["shared_top1"],
            path_row["shared_top3_share"],
            path_row["shared_top5_share"],
            overlap,
            path_row["top5_jaccard"],
            path_row["candidate_jaccard"],
            path_row["best_shared_rank_inverse"],
            path_row["shared_dir_share"],
            path_row["deepest_shared_dir_depth"],
            path_row["log_explicit_a"],
            path_row["log_explicit_b"],
            path_row["explicit_shared"],
            path_row["explicit_cross_hit"],
            path_row["localization_confidence"],
            path_row["localization_margin"],
            cosine,
            scalar["text_jaccard"],
            scalar["text_containment"],
            scalar["length_ratio"],
            scalar["log_length"],
            cosine * overlap,
            path_row["explicit_shared"] * cosine,
        ])
    return np.asarray(values, dtype=np.float64)


def dense_matrix(path_rows: Sequence[dict], scalars: Sequence[dict],
                 cosines: Sequence[float], scaler: StandardScaler | None = None,
                 fit: bool = False) -> tuple[np.ndarray, StandardScaler]:
    matrix = raw_dense(path_rows, scalars, cosines)
    if scaler is None:
        scaler = StandardScaler()
    if fit:
        matrix = scaler.fit_transform(matrix)
    else:
        matrix = scaler.transform(matrix)
    return matrix, scaler


def fit_logistic(matrix, labels) -> LogisticRegression:
    model = LogisticRegression(
        C=0.1, class_weight="balanced", max_iter=2000, solver="liblinear",
        random_state=0)
    model.fit(matrix, labels)
    return model


def _onehot_fit(rows: Sequence[dict], key) -> DictVectorizer:
    vectorizer = DictVectorizer(sparse=True)
    vectorizer.fit([key(row) for row in rows])
    return vectorizer


def _agent_key(row: dict) -> dict:
    from .features import normalize_agent
    first = normalize_agent(row.get("agent_a"))
    second = normalize_agent(row.get("agent_b"))
    return {"same_agent": str(first == second),
            "agent_pair": "|".join(sorted((first, second)))}


def _repo_key(row: dict) -> dict:
    return {"language": row.get("language") or "unknown",
            "log_files": math.log1p(row.get("file_count") or 0)}


def _v02_scores(train_rows: Sequence[dict], test_rows: Sequence[dict],
                labels: Sequence[int]) -> list[float]:
    from .features import normalize_agent, pair_features
    from .model import fit, raw_scores

    def rows(records):
        result = []
        for row in records:
            result.append(pair_features(
                row["task_a"], row["task_b"],
                language=row.get("language"),
                tree_files=row.get("file_count") or 0,
                same_agent=(normalize_agent(row.get("agent_a"))
                            == normalize_agent(row.get("agent_b"))),
                agent_a=row.get("agent_a"),
                agent_b=row.get("agent_b"),
            ))
        return result

    model, vectorizer = fit(rows(train_rows), labels)
    return raw_scores(model, vectorizer, rows(test_rows))


def quantiles_from_scores(scores: Sequence[float],
                          levels: Sequence[float] = QUANTILE_LEVELS
                          ) -> list[dict]:
    """Coarse score quantiles; individual out-of-fold scores are discarded."""
    values = np.asarray([float(value) for value in scores], dtype=np.float64)
    if values.size == 0:
        return []
    return [{"q": float(level),
             "score": float(np.quantile(values, level))}
            for level in levels]


def percentile_from_quantiles(score: float,
                              quantiles: Sequence[dict]) -> float:
    """Interpolate a percentile from coarse quantile thresholds."""
    points = sorted((float(item["score"]), float(item["q"]))
                    for item in quantiles)
    if not points:
        return 0.5
    xs, ys = [], []
    for value, level in points:
        if xs and value == xs[-1]:
            ys[-1] = max(ys[-1], level)
        else:
            xs.append(value)
            ys.append(level)
    if len(xs) < 2 or xs[0] == xs[-1]:
        return 0.5
    return float(np.interp(float(score), xs, ys, left=0.0, right=1.0))


@dataclass
class PrestartModel:
    """Serializable primary model plus aggregate provenance."""

    text_encoder: TextEncoder
    scaler: StandardScaler
    logistic: LogisticRegression
    score_quantiles: list[dict]
    metadata: dict = field(default_factory=dict)

    def _dense(self, path_row: dict, scalar: dict, cosine: float) -> np.ndarray:
        matrix, _ = dense_matrix([path_row], [scalar], [cosine],
                                 scaler=self.scaler, fit=False)
        return matrix

    def score_features(self, task_a: str, task_b: str, path_row: dict,
                       scalar: dict, cosine: float) -> dict:
        text = pair_text_matrix(self.text_encoder, [{
            "task_a": task_a, "task_b": task_b}])
        dense = self._dense(path_row, scalar, cosine)
        matrix = hstack((text, csr_matrix(dense)), format="csr")
        probability = float(self.logistic.predict_proba(matrix)[0, 1])
        percentile = percentile_from_quantiles(
            probability, self.score_quantiles)
        if percentile >= 0.90:
            band = "high"
        elif percentile >= 0.70:
            band = "elevated"
        else:
            band = "low"
        coefficients = self.logistic.coef_[0]
        dense_values = dense[0]
        offset = TEXT_N_FEATURES * 3
        contributions = []
        for index, name in enumerate(DENSE_NAMES):
            value = coefficients[offset + index] * dense_values[index]
            if value:
                contributions.append({
                    "feature": name,
                    "direction": "raises" if value > 0 else "lowers",
                    "weight": float(value),
                })
        contributions.sort(key=lambda item: -abs(item["weight"]))
        return {
            "risk_probability": probability,
            "percentile": float(percentile),
            "band": band,
            "shared_top5": list(path_row["shared_top5"]),
            "top5_a": sorted(path_row["top5_a"]),
            "top5_b": sorted(path_row["top5_b"]),
            "contributions": contributions[:5],
        }

    def score(self, task_a: str, task_b: str, snapshot) -> dict:
        """Score one pair against a base directory or verified tar archive."""
        if isinstance(snapshot, SnapshotIndex):
            index = snapshot
        elif isinstance(snapshot, dict):
            index = SnapshotIndex.from_archive(
                snapshot["path"], snapshot["sha256"])
        elif Path(snapshot).is_dir():
            index = SnapshotIndex.from_directory(snapshot)
        else:
            raise SnapshotError(
                "pass a snapshot directory, SnapshotIndex, or "
                "{path, sha256} archive mapping")
        path_row = localize_pair(task_a, task_b, index)
        scalar = text_scalars(task_a, task_b)
        encoder = self.text_encoder
        cosine = float(text_cosine(encoder, [{
            "task_a": task_a, "task_b": task_b}])[0])
        result = self.score_features(task_a, task_b, path_row, scalar, cosine)
        result["file_count"] = index.file_count
        return result

    def save(self, path=DEFAULT_MODEL) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "format": FORMAT,
            "text_encoder": self.text_encoder,
            "scaler": self.scaler,
            "logistic": self.logistic,
            "score_quantiles": self.score_quantiles,
            "quantile_levels": list(QUANTILE_LEVELS),
            "row_scores_stored": False,
            "trusted_joblib_caveat": TRUSTED_JOBLIB_CAVEAT,
            "metadata": self.metadata,
        }, path, compress=3)
        return path

    @classmethod
    def load(cls, path=DEFAULT_MODEL) -> "PrestartModel":
        document = joblib.load(path)
        version = document.get("format")
        if version == FORMAT:
            quantiles = document["score_quantiles"]
            metadata = dict(document.get("metadata", {}))
        elif version == LEGACY_FORMAT:
            quantiles = quantiles_from_scores(document["oof_scores"])
            metadata = dict(document.get("metadata", {}))
            metadata["migrated_from_legacy"] = True
            metadata["legacy_row_scores_discarded"] = True
        else:
            raise ValueError("unrecognized prestart model format")
        return cls(text_encoder=document["text_encoder"],
                   scaler=document["scaler"],
                   logistic=document["logistic"],
                   score_quantiles=quantiles,
                   metadata=metadata)


# ---------------------------------------------------------------------------
# Cohort loading and guards


def load_stage_manifest(path) -> dict:
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if document.get("schema") != "source-snapshot-stage-v1":
        raise ProtocolError("unexpected stage manifest schema")
    if not isinstance(document.get("pairs"), list):
        raise ProtocolError("stage manifest has no pairs list")
    seen = set()
    for row in document["pairs"]:
        instance_id = row.get("instance_id")
        if not isinstance(instance_id, str) or not instance_id:
            raise ProtocolError("stage row has no instance ID")
        if instance_id in seen:
            raise ProtocolError("stage manifest has duplicate IDs")
        seen.add(instance_id)
        status = row.get("stage_status")
        if status not in {"ready", "no_anchor", "snapshot_missing",
                          "staging_error", "archive_validation_failed",
                          "history_no_anchor"}:
            raise ProtocolError("stage row has an unknown status")
        if status == "ready":
            if not row.get("anchor_commit") or not OBJECT_ID.fullmatch(
                    row["anchor_commit"]):
                raise ProtocolError("ready row has no valid anchor")
            if not row.get("tree_oid") or not OBJECT_ID.fullmatch(
                    row["tree_oid"]):
                raise ProtocolError("ready row has no valid tree")
            if not row.get("snapshot_sha256") or not SHA256.fullmatch(
                    row["snapshot_sha256"]):
                raise ProtocolError("ready row has no valid snapshot digest")
            if row.get("snapshot_kind") not in {"tar", "directory"}:
                raise ProtocolError("ready row has an unknown snapshot kind")
            if not isinstance(row.get("snapshot_path"), str) or not row[
                    "snapshot_path"]:
                raise ProtocolError("ready row has no snapshot path")
    return document


def snapshot_path(stage_path, row) -> Path:
    value = Path(row["snapshot_path"])
    return value if value.is_absolute() else Path(stage_path).parent / value


def _issue_text(pair: dict, side: str) -> str:
    title = (pair.get(f"issue_title_{side}") or "").strip()
    body = (pair.get(f"issue_body_{side}") or "").strip()
    if not title:
        return ""
    return (title + "\n" + body).strip()[:MAX_TASK_CHARS]


def _both_before_first_pr(pair: dict) -> bool:
    values = [pair.get(key) for key in
              ("issue_created_a", "issue_created_b", "created_a", "created_b")]
    if any(not value for value in values):
        return False
    return (values[0] < min(values[2], values[3])
            and values[1] < min(values[2], values[3]))


def load_dev_cohort(table_path, sealed_path, stage_path,
                    require_snapshot: bool = True) -> tuple[list[dict], dict]:
    """Load candidate rows without labels, after the dev-ID gate.

    Rows on the sealed test side are skipped before any label is read. The
    returned records deliberately carry ``label=None``; call
    :func:`attach_dev_labels` only after the ID set has been re-checked.
    """
    sealed = json.loads(Path(sealed_path).read_text(encoding="utf-8"))
    verify_manifest(sealed)
    dev_ids = set(sealed["dev_ids"])
    test_ids = set(sealed["test_ids"])
    if dev_ids & test_ids:
        raise GuardError("a pair ID is on both sides of the sealed split")
    if {str(v).strip().casefold() for v in sealed["dev_repositories"]} & {
            str(v).strip().casefold() for v in sealed["test_repositories"]}:
        raise GuardError("a repository is on both sides of the sealed split")

    table = json.loads(Path(table_path).read_text(encoding="utf-8"))
    verify_table_digest(table)
    stage = load_stage_manifest(stage_path)
    if stage.get("table_sha256") != table.get("table_sha256"):
        raise ProtocolError("stage manifest and table digests disagree")
    ready = {row["instance_id"]: row for row in stage["pairs"]
             if row.get("stage_status") == "ready"}

    records = []
    dropped = Counter()
    seen_titles = Counter()
    for pair in table["pairs"]:
        instance_id = pair.get("instance_id")
        if instance_id in test_ids:
            continue
        if instance_id not in dev_ids:
            dropped["not_dev"] += 1
            continue
        if require_snapshot and instance_id not in ready:
            dropped["no_ready_snapshot"] += 1
            continue
        task_a, task_b = _issue_text(pair, "a"), _issue_text(pair, "b")
        if not task_a or not task_b:
            dropped["missing_issue_text"] += 1
            continue
        if normalize_text(task_a) == normalize_text(task_b):
            dropped["identical_task_text"] += 1
            continue
        title = normalize_text((pair.get("issue_title_a") or "")) + "|" + \
            normalize_text((pair.get("issue_title_b") or ""))
        seen_titles[title] += 1
        stage_row = ready.get(instance_id, {})
        records.append({
            "instance_id": instance_id,
            "repo": pair["repo"],
            "label": None,
            "task_a": task_a,
            "task_b": task_b,
            "title_key": title,
            "language": pair.get("language"),
            "agent_a": pair.get("agent_a"),
            "agent_b": pair.get("agent_b"),
            "stratum": pair.get("stratum") or "unknown",
            "strict": _both_before_first_pr(pair),
            "snapshot_path": (str(snapshot_path(stage_path, stage_row))
                              if stage_row else None),
            "snapshot_sha256": stage_row.get("snapshot_sha256"),
            "snapshot_kind": stage_row.get("snapshot_kind"),
            "anchor_commit": stage_row.get("anchor_commit"),
            "tree_oid": stage_row.get("tree_oid"),
        })
    if not records:
        raise GuardError("no eligible development pairs")
    if any(row["instance_id"] in test_ids for row in records):
        raise GuardError("a sealed ID reached the working set")
    audit = {
        "sealed_manifest_sha256": sealed["manifest_sha256"],
        "table_sha256": table["table_sha256"],
        "dev_ids": len(dev_ids),
        "test_ids": len(test_ids),
        "eligible_pairs": len(records),
        "eligible_repositories": len({row["repo"] for row in records}),
        "dropped": dict(dropped),
        "repeated_title_keys": sum(1 for value in seen_titles.values()
                                   if value > 1),
        "require_snapshot": require_snapshot,
    }
    return records, audit


def attach_dev_labels(records: Sequence[dict], table_path,
                      sealed_path) -> dict[int, int]:
    """Attach labels only after re-checking every ID is on the dev side."""
    sealed = json.loads(Path(sealed_path).read_text(encoding="utf-8"))
    verify_manifest(sealed)
    dev_ids = set(sealed["dev_ids"])
    test_ids = set(sealed["test_ids"])
    for row in records:
        if row["instance_id"] not in dev_ids or row["instance_id"] in test_ids:
            raise GuardError("label join received a non-development ID")
    table = json.loads(Path(table_path).read_text(encoding="utf-8"))
    verify_table_digest(table)
    by_id = {pair["instance_id"]: pair for pair in table["pairs"]}
    labels = {}
    for row in records:
        pair = by_id[row["instance_id"]]
        if pair.get("repo") != row["repo"]:
            raise GuardError("label row repository mismatch")
        labels[row["instance_id"]] = int(pair["label"] == "conflict")
    return labels


# ---------------------------------------------------------------------------
# Folds, metrics and evaluation


def _fold_records(records: Sequence[dict], labels: dict[int, int]) -> list[dict]:
    return [{
        "instance_id": row["instance_id"],
        "repo": row["repo"],
        "label": labels[row["instance_id"]],
        "task_a": row["task_a"],
        "task_b": row["task_b"],
        "family": row["title_key"],
    } for row in records]


def make_folds(records: Sequence[dict], labels: dict[int, int],
               n_splits: int = 5, seed: int = 0) -> tuple[list, dict]:
    """Repository-grouped folds that also purge repeated task titles."""
    folded = _fold_records(records, labels)
    folds = []
    for train, test in splits.group_kfold(folded, n_splits, seed):
        train_rows = splits.take(folded, train)
        test_rows = splits.take(folded, test)
        splits.assert_no_leakage(train_rows, test_rows)
        if len({row["label"] for row in train_rows}) < 2:
            return make_stratified_folds(records, labels, n_splits, seed)
        folds.append((train, test))
    return folds, {i: fold for fold, (_, test) in enumerate(folds)
                   for i in test}


def make_stratified_folds(records: Sequence[dict], labels: dict[int, int],
                          n_splits: int = 5, seed: int = 0) -> tuple[list, dict]:
    from sklearn.model_selection import StratifiedGroupKFold

    folded = _fold_records(records, labels)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                                    random_state=seed)
    dummy = np.zeros((len(folded), 1))
    groups = splits.assign_groups(folded)
    folds = []
    for train, test in splitter.split(
            dummy, [row["label"] for row in folded], groups=groups):
        train_rows = splits.take(folded, train.tolist())
        test_rows = splits.take(folded, test.tolist())
        splits.assert_no_leakage(train_rows, test_rows)
        folds.append((train.tolist(), test.tolist()))
    return folds, {i: fold for fold, (_, test) in enumerate(folds)
                   for i in test}


def expected_top_capture(labels: Sequence[int], scores: Sequence[float],
                         fraction: float) -> dict:
    count = max(1, math.ceil(len(labels) * fraction))
    order = sorted(range(len(labels)), key=lambda i: -scores[i])
    positives = sum(labels)
    expected = 0.0
    remaining = count
    position = 0
    while remaining > 0 and position < len(order):
        boundary = scores[order[position]]
        end = position + 1
        while end < len(order) and scores[order[end]] == boundary:
            end += 1
        group = order[position:end]
        take = min(remaining, len(group))
        expected += take * sum(labels[i] for i in group) / len(group)
        remaining -= take
        position = end
    return {
        "pairs": count,
        "expected_conflicts": expected,
        "precision": expected / count,
        "recall": expected / positives if positives else None,
    }


def _metric(labels: Sequence[int], scores: Sequence[float]) -> dict:
    return {
        "average_precision": float(average_precision(labels, scores)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "top_10_percent": expected_top_capture(labels, scores, 0.10),
        "top_20_percent": expected_top_capture(labels, scores, 0.20),
    }


def _ap_minus_prevalence(labels, scores, clusters, n_boot, seed) -> dict:
    import random

    groups = {}
    for index, cluster in enumerate(clusters):
        groups.setdefault(cluster, []).append(index)
    keys = sorted(groups, key=str)
    rng = random.Random(seed)
    values = []
    for _ in range(n_boot):
        picks = [rng.randrange(len(keys)) for _ in keys]
        indices = [index for pick in picks for index in groups[keys[pick]]]
        sampled = [labels[index] for index in indices]
        if not sampled or len(set(sampled)) < 2:
            continue
        prevalence = sum(sampled) / len(sampled)
        values.append(float(average_precision(
            sampled, [scores[index] for index in indices])) - prevalence)
    values.sort()

    def interval(tail):
        if not values:
            return None
        position = tail * (len(values) - 1)
        low, high = math.floor(position), math.ceil(position)
        return values[low] + (values[high] - values[low]) * (position - low)

    point = float(average_precision(labels, scores)) - (
        sum(labels) / len(labels))
    return {
        "point": point,
        "low": interval(0.025),
        "high": interval(0.975),
        "n_valid": len(values),
    }


def evaluate_scores(records: Sequence[dict], labels: dict[int, int],
                    scores: dict[str, list[float]], n_boot: int = 2000,
                    seed: int = 20261201) -> dict:
    y = [labels[row["instance_id"]] for row in records]
    clusters = [row["repo"] for row in records]
    models = {}
    for name in CANDIDATES:
        if name not in scores:
            continue
        metric = _metric(y, scores[name])
        metric["average_precision_interval"] = cluster_bootstrap(
            y, scores[name], clusters, average_precision, n_boot, seed)
        metric["ap_minus_prevalence"] = _ap_minus_prevalence(
            y, scores[name], clusters, n_boot, seed)
        metric["budget_20"] = expected_top_capture(y, scores[name], 0.20)
        models[name] = metric
    primary = "primary_text_path_logistic"
    paired = {}
    if primary in models:
        for name in CANDIDATES:
            if name == primary or name not in models:
                continue
            change = paired_difference(
                y, scores[primary], scores[name], clusters,
                average_precision, n_boot, seed)
            change["direction"] = f"{primary} minus {name}"
            change["share_primary_better"] = change.pop("share_a_better")
            paired[name] = change
    strongest = None
    selection = None
    paired_strongest = {}
    available = [name for name in STRONG_COMPARATORS if name in models]
    if available:
        strongest = max(
            available, key=lambda name: models[name]["average_precision"])
        for name in models:
            if name == strongest:
                continue
            change = paired_difference(
                y, scores[name], scores[strongest], clusters,
                average_precision, n_boot, seed)
            change["direction"] = f"{name} minus {strongest}"
            change["share_candidate_better"] = change.pop("share_a_better")
            paired_strongest[name] = change
        selection = {
            "primary": primary,
            "strongest_valid_comparator_by_dev_ap": strongest,
            "strongest_average_precision": models[strongest][
                "average_precision"],
            "primary_average_precision": models.get(primary, {}).get(
                "average_precision"),
            "dev_selection_only": True,
        }
        if primary in models:
            selection["primary_minus_strongest"] = paired[strongest]
    return {
        "cohort": {
            "pairs": len(records),
            "conflicts": sum(y),
            "repositories": len(set(clusters)),
            "prevalence": sum(y) / len(y),
        },
        "models": models,
        "paired_ap_vs_primary": paired,
        "paired_ap_vs_strongest": paired_strongest,
        "selection": selection,
    }


def budget_pair(records, labels, scores, candidate, comparator,
                n_boot=2000, seed=20261201) -> dict:
    y = [labels[row["instance_id"]] for row in records]
    clusters = [row["repo"] for row in records]

    def capture_metric(y_values, values):
        return expected_top_capture(y_values, values, 0.20)[
            "expected_conflicts"]

    def recall_metric(y_values, values):
        positives = sum(y_values)
        return (expected_top_capture(y_values, values, 0.20)[
            "expected_conflicts"] / positives if positives else float("nan"))

    capture_change = paired_difference(
        y, scores[candidate], scores[comparator], clusters, capture_metric,
        n_boot, seed)
    recall_change = paired_difference(
        y, scores[candidate], scores[comparator], clusters, recall_metric,
        n_boot, seed)
    return {
        "candidate": candidate,
        "comparator": comparator,
        "candidate_counts": expected_top_capture(
            y, scores[candidate], 0.20),
        "comparator_counts": expected_top_capture(
            y, scores[comparator], 0.20),
        "paired_capture": capture_change,
        "paired_recall": recall_change,
    }


# ---------------------------------------------------------------------------
# Pipeline


def build_localization(records: Sequence[dict]) -> tuple[list[dict], list[dict],
                                                          dict]:
    """Build the label-free snapshot localization block for every row."""
    path_rows, scalars, index_seconds, feature_seconds = [], [], [], []
    for row in records:
        started = time.perf_counter()
        if row.get("snapshot_kind") == "directory":
            index = SnapshotIndex.from_directory(row["snapshot_path"])
        else:
            index = SnapshotIndex.from_archive(
                row["snapshot_path"], row["snapshot_sha256"])
        indexed = time.perf_counter()
        path_row = localize_pair(row["task_a"], row["task_b"], index)
        path_row["file_count"] = index.file_count
        path_rows.append(path_row)
        scalars.append(text_scalars(row["task_a"], row["task_b"]))
        index_seconds.append(indexed - started)
        feature_seconds.append(time.perf_counter() - indexed)
    return path_rows, scalars, {
        "rows": len(records),
        "snapshot_seconds_total": sum(index_seconds),
        "localize_seconds_total": sum(feature_seconds),
        "snapshot_seconds": index_seconds,
        "localize_seconds": feature_seconds,
        "source_files_total": sum(row["file_count"] for row in path_rows),
    }


def _timed(store: Counter, name: str, function):
    started = time.perf_counter()
    value = function()
    store[name] += time.perf_counter() - started
    return value


def _pair_scores(model, matrix) -> list[float]:
    return [float(value) for value in model.predict_proba(matrix)[:, 1]]


def run_cross_validation(records: Sequence[dict], labels: dict[int, int],
                         path_rows: Sequence[dict], scalars: Sequence[dict],
                         n_splits: int = 5, seed: int = 0) -> tuple[dict, list, Counter, list]:
    folds, _fold_map = make_folds(records, labels, n_splits, seed)
    scores = {name: [None] * len(records) for name in CANDIDATES}
    fit_seconds = Counter()
    fold_details = []
    for fold, (train_index, test_index) in enumerate(folds):
        train_rows = [records[i] for i in train_index]
        test_rows = [records[i] for i in test_index]
        train_paths = [path_rows[i] for i in train_index]
        test_paths = [path_rows[i] for i in test_index]
        train_scalars = [scalars[i] for i in train_index]
        test_scalars = [scalars[i] for i in test_index]
        y_train = [labels[row["instance_id"]] for row in train_rows]
        if len(set(y_train)) < 2:
            raise ValueError("training fold lacks both outcome classes")
        prior = sum(y_train) / len(y_train)
        for index in test_index:
            scores["constant"][index] = prior

        encoder = _timed(fit_seconds, "text_encoder", lambda: fit_text_encoder(train_rows))
        cosine_train = text_cosine(encoder, train_rows)
        cosine_test = text_cosine(encoder, test_rows)
        for index, value in zip(test_index, cosine_test):
            scores["text_tfidf_cosine"][index] = float(value)
            scores["path_overlap"][index] = float(
                path_rows[index]["topk_weighted_overlap"])
            scores["fixed_blend"][index] = float(
                0.5 * value + 0.5 * path_rows[index]["topk_weighted_overlap"])

        scaled_train, scaler = dense_matrix(
            train_paths, train_scalars, cosine_train, fit=True)
        scaled_test, _ = dense_matrix(
            test_paths, test_scalars, cosine_test, scaler=scaler)
        raw_train = raw_dense(train_paths, train_scalars, cosine_train)
        raw_test = raw_dense(test_paths, test_scalars, cosine_test)

        text_train = pair_text_matrix(encoder, train_rows)
        text_test = pair_text_matrix(encoder, test_rows)

        text_model = _timed(
            fit_seconds, "pair_text_logistic",
            lambda: fit_logistic(text_train, y_train))
        for index, value in zip(test_index, _pair_scores(text_model, text_test)):
            scores["pair_text_logistic"][index] = value

        path_model = _timed(
            fit_seconds, "path_logistic",
            lambda: fit_logistic(scaled_train, y_train))
        for index, value in zip(test_index, _pair_scores(path_model, scaled_test)):
            scores["path_logistic"][index] = value

        primary_train = hstack((text_train, csr_matrix(scaled_train)),
                               format="csr")
        primary_test = hstack((text_test, csr_matrix(scaled_test)),
                              format="csr")
        primary_model = _timed(
            fit_seconds, "primary_text_path_logistic",
            lambda: fit_logistic(primary_train, y_train))
        for index, value in zip(
                test_index, _pair_scores(primary_model, primary_test)):
            scores["primary_text_path_logistic"][index] = value

        from sklearn.ensemble import HistGradientBoostingClassifier
        boosting = _timed(
            fit_seconds, "bounded_boosting",
            lambda: HistGradientBoostingClassifier(
                max_depth=2, max_iter=100, learning_rate=0.05,
                min_samples_leaf=8, l2_regularization=1.0, max_bins=32,
                random_state=0).fit(raw_train, y_train))
        for index, value in zip(
                test_index, _pair_scores(boosting, raw_test)):
            scores["bounded_boosting"][index] = value

        v02 = _timed(
            fit_seconds, "v02_dev_refit",
            lambda: _v02_scores(train_rows, test_rows, y_train))
        for index, value in zip(test_index, v02):
            scores["v02_dev_refit"][index] = value

        agent_vectorizer = _onehot_fit(train_rows, _agent_key)
        agent_train = agent_vectorizer.transform(
            [_agent_key(row) for row in train_rows])
        agent_test = agent_vectorizer.transform(
            [_agent_key(row) for row in test_rows])
        agent_model = _timed(
            fit_seconds, "primary_plus_agent",
            lambda: fit_logistic(hstack((primary_train, agent_train),
                                        format="csr"), y_train))
        for index, value in zip(
                test_index,
                _pair_scores(agent_model,
                             hstack((primary_test, agent_test), format="csr"))):
            scores["primary_plus_agent"][index] = value

        repo_vectorizer = _onehot_fit(train_rows, _repo_key)
        repo_train = repo_vectorizer.transform(
            [_repo_key(row) for row in train_rows])
        repo_test = repo_vectorizer.transform(
            [_repo_key(row) for row in test_rows])
        repo_model = _timed(
            fit_seconds, "primary_plus_repo_metadata",
            lambda: fit_logistic(hstack((primary_train, repo_train),
                                        format="csr"), y_train))
        for index, value in zip(
                test_index,
                _pair_scores(repo_model,
                             hstack((primary_test, repo_test), format="csr"))):
            scores["primary_plus_repo_metadata"][index] = value

        fold_details.append({
            "fold": fold,
            "train_pairs": len(train_index),
            "test_pairs": len(test_index),
            "train_repositories": len({records[i]["repo"] for i in train_index}),
            "test_repositories": len({records[i]["repo"] for i in test_index}),
            "training_conflicts": sum(y_train),
            "test_conflicts": sum(labels[records[i]["instance_id"]]
                                  for i in test_index),
            "repository_disjoint": not (
                {records[i]["repo"] for i in train_index}
                & {records[i]["repo"] for i in test_index}),
            "task_titles_disjoint": not (
                {records[i]["title_key"] for i in train_index}
                & {records[i]["title_key"] for i in test_index}),
        })
    for name, values in scores.items():
        if any(value is None for value in values):
            raise ValueError(f"candidate {name} did not score every row")
    return scores, fold_details, fit_seconds


def _subset_metrics(records, labels, scores, name, predicate, scope) -> dict:
    indices = [i for i, row in enumerate(records) if predicate(row)]
    y = [labels[records[i]["instance_id"]] for i in indices]
    if len(set(y)) < 2 or len(indices) < 20 or sum(y) < 5:
        return {"scope": scope, "pairs": len(indices),
                "conflicts": sum(y), "viable": False,
                "reason": "fewer than 20 pairs or fewer than 5 conflicts"}
    values = [scores[name][i] for i in indices]
    result = _metric(y, values)
    result.update({"scope": scope, "pairs": len(indices),
                   "conflicts": sum(y), "viable": True,
                   "repositories": len({records[i]["repo"] for i in indices})})
    return result


def fit_final_model(records: Sequence[dict], labels: dict[int, int],
                    path_rows: Sequence[dict], scalars: Sequence[dict],
                    score_quantiles: Sequence[dict], protocol: dict,
                    audit: dict) -> PrestartModel:
    encoder = fit_text_encoder(records)
    cosine = text_cosine(encoder, records)
    scaled, scaler = dense_matrix(path_rows, scalars, cosine, fit=True)
    text = pair_text_matrix(encoder, records)
    matrix = hstack((text, csr_matrix(scaled)), format="csr")
    y = [labels[row["instance_id"]] for row in records]
    logistic = fit_logistic(matrix, y)
    metadata = {
        "model": "prestart_text_path_logistic",
        "protocol_version": PROTOCOL_VERSION,
        "protocol_sha256": protocol.get("protocol_sha256"),
        "base_commit": protocol.get("base_commit"),
        "trained_at": _utc_now(),
        "cohort": {
            "pairs": len(records),
            "repositories": len({row["repo"] for row in records}),
            "conflicts": sum(y),
            "prevalence": sum(y) / len(y),
        },
        "inputs": {
            "table_sha256": audit.get("table_sha256"),
            "sealed_manifest_sha256": audit.get("sealed_manifest_sha256"),
            "stage_manifest_sha256": audit.get("stage_manifest_sha256"),
        },
        "features": list(DENSE_NAMES),
        "text": {
            "representation": "hashing word 1-2 grams, sublinear TF-IDF",
            "n_features": TEXT_N_FEATURES,
            "stores_vocabulary": False,
        },
        "localizer": {
            "weights": list(LOCALIZER_WEIGHTS),
            "top_k": TOP_K,
            "candidate_cap": CANDIDATE_CAP,
        },
        "privacy": ("no task text, pair IDs, repository names, row-level "
                    "OOF scores or labels stored"),
        "trusted_joblib_caveat": TRUSTED_JOBLIB_CAVEAT,
    }
    return PrestartModel(text_encoder=encoder, scaler=scaler,
                         logistic=logistic,
                         score_quantiles=list(score_quantiles),
                         metadata=metadata)


def score_timing(records: Sequence[dict], model: PrestartModel,
                 sample_indices: Sequence[int]) -> dict:
    cold, warm_end_to_end, warm_precomputed = [], [], []
    for index in sample_indices:
        row = records[index]
        started = time.perf_counter()
        if row.get("snapshot_kind") == "directory":
            snapshot = SnapshotIndex.from_directory(row["snapshot_path"])
        else:
            snapshot = SnapshotIndex.from_archive(
                row["snapshot_path"], row["snapshot_sha256"])
        path_row = localize_pair(row["task_a"], row["task_b"], snapshot)
        scalar = text_scalars(row["task_a"], row["task_b"])
        cosine = float(text_cosine(model.text_encoder, [{
            "task_a": row["task_a"], "task_b": row["task_b"]}])[0])
        model.score_features(row["task_a"], row["task_b"], path_row, scalar,
                             cosine)
        cold.append(time.perf_counter() - started)

        started = time.perf_counter()
        path_row = localize_pair(row["task_a"], row["task_b"], snapshot)
        scalar = text_scalars(row["task_a"], row["task_b"])
        cosine = float(text_cosine(model.text_encoder, [{
            "task_a": row["task_a"], "task_b": row["task_b"]}])[0])
        model.score_features(row["task_a"], row["task_b"], path_row, scalar,
                             cosine)
        warm_end_to_end.append(time.perf_counter() - started)

        started = time.perf_counter()
        model.score_features(row["task_a"], row["task_b"], path_row, scalar,
                             cosine)
        warm_precomputed.append(time.perf_counter() - started)
    return {
        "rows": len(sample_indices),
        "cold_includes_index": _timing_summary(cold),
        "warm_end_to_end_on_indexed_base": _timing_summary(warm_end_to_end),
        "warm_precomputed_features_only": _timing_summary(
            warm_precomputed),
        "warm_end_to_end_bound_seconds": 0.5,
        "measurement_note": (
            "Precomputed-feature scoring excludes localization and text "
            "similarity. Warm end-to-end starts from an already indexed base "
            "and recomputes both. Cold includes archive hash, extraction and "
            "indexing."),
    }


def _timing_summary(values: Sequence[float]) -> dict:
    ordered = sorted(values)
    def pick(fraction):
        if not ordered:
            return None
        position = fraction * (len(ordered) - 1)
        low, high = math.floor(position), math.ceil(position)
        return ordered[low] + (ordered[high] - ordered[low]) * (position - low)
    return {
        "n": len(ordered),
        "p50_seconds": pick(0.50),
        "p95_seconds": pick(0.95),
        "max_seconds": ordered[-1] if ordered else None,
    }


def _utc_now() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def run_pipeline(records: Sequence[dict], labels: dict[int, int],
                 protocol: dict, audit: dict, n_boot: int | None = None,
                 timing_sample: int = 20, seed: int = 0) -> dict:
    """Evaluate all fixed candidates and fit the deployable primary model."""
    boot = n_boot if n_boot is not None else 2000
    path_rows, scalars, localization = build_localization(records)
    scores, folds, fit_seconds = run_cross_validation(
        records, labels, path_rows, scalars, 5, seed)
    metrics = evaluate_scores(records, labels, scores, boot)
    primary = "primary_text_path_logistic"
    strongest = metrics["selection"]["strongest_valid_comparator_by_dev_ap"]
    budget = {
        "candidate_vs_strongest": budget_pair(
            records, labels, scores, primary, strongest, boot),
        "candidate_vs_pair_text_logistic": budget_pair(
            records, labels, scores, primary, "pair_text_logistic", boot),
        "candidate_vs_constant": budget_pair(
            records, labels, scores, primary, "constant", boot),
    }
    same_stratum = _subset_metrics(
        records, labels, scores, primary,
        lambda row: row["stratum"] == "same", "same-agent")
    cross_stratum = _subset_metrics(
        records, labels, scores, primary,
        lambda row: row["stratum"] == "cross", "cross-agent")
    strict_rows = [i for i, row in enumerate(records) if row["strict"]]
    strict = _subset_metrics(
        records, labels, scores, primary, lambda row: row["strict"],
        "strict-both-issues-before-earlier-pr")
    compared = {}
    for name in ("pair_text_logistic", "text_tfidf_cosine", "fixed_blend",
                 "v02_dev_refit", strongest):
        compared[name] = _subset_metrics(
            records, labels, scores, name, lambda row: True, "all")

    model = fit_final_model(records, labels, path_rows, scalars,
                            quantiles_from_scores(scores[primary]),
                            protocol, audit)
    ordered = sorted(range(len(records)),
                     key=lambda i: hashlib.sha256(
                         records[i]["instance_id"].encode()).hexdigest())
    sample = ordered[:min(timing_sample, len(ordered))]
    timing = score_timing(records, model, sample)
    y = [labels[row["instance_id"]] for row in records]
    prevalence = sum(y) / len(y)
    return {
        "protocol_version": PROTOCOL_VERSION,
        "protocol_sha256": protocol.get("protocol_sha256"),
        "generated_at": _utc_now(),
        "cohort": metrics["cohort"],
        "fold_scheme": "repository-grouped 5-fold, seed 0",
        "folds": folds,
        "models": metrics["models"],
        "paired_ap_vs_primary": metrics["paired_ap_vs_primary"],
        "paired_ap_vs_strongest": metrics["paired_ap_vs_strongest"],
        "selection": metrics["selection"],
        "budget_20": budget,
        "subgroups": {
            "same_agent": same_stratum,
            "cross_agent": cross_stratum,
            "strict_timing": strict,
            "strict_rows": len(strict_rows),
        },
        "reference_rows": {"all": compared},
        "efficiency": {
            "localization": {
                "rows": localization["rows"],
                "snapshot_seconds_total": localization["snapshot_seconds_total"],
                "localize_seconds_total": localization["localize_seconds_total"],
                "snapshot_seconds": _timing_summary(
                    localization["snapshot_seconds"]),
                "localize_seconds": _timing_summary(
                    localization["localize_seconds"]),
                "source_files_total": localization["source_files_total"],
            },
            "fit_seconds_by_candidate": dict(fit_seconds),
            "inference": timing,
            "processes": 1,
            "blas_threads": 1,
            "peak_rss_kb": _peak_rss_kb(),
            "api_spend_usd": 0.0,
        },
        "baseline_prevalence": prevalence,
        "gate_reporting": {
            "predeclared_gates": protocol.get("gates"),
            "superseded_note": (
                "The fixed +0.03 held-out AP gain and the 25-conflict / "
                "20-positive-repository confidence thresholds were fixed "
                "before outcomes and were superseded by the user during the "
                "run. The negative reading rests on the matched estimates "
                "and paired uncertainty below, not on those thresholds."),
            "dev_selection_only": True,
        },
        "limits": [
            "Retrospective development evidence only; sealed test was not read or scored.",
            "Issue text is created before coding but may have changed; snapshots are normalized base archives.",
            "Sixteen conflicts in 94 repositories is below a confident-claim threshold.",
            "Snapshots omit oversized files, gitlinks and ignored directories; recall and localization are lower bounds.",
            "The v0.2 comparator is a dev refit of the v0.2 architecture on issue text because native v0.2 PR-title inputs are post-start.",
            "Bootstrap intervals cover repository sampling only, not model-selection uncertainty.",
        ],
    }


def _peak_rss_kb() -> int:
    import resource
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


# ---------------------------------------------------------------------------
# Text-only auxiliary cohort


def run_text_only(records: Sequence[dict], labels: dict[int, int],
                  n_boot: int = 1000, seed: int = 0) -> dict:
    folds, _ = make_folds(records, labels, 5, seed)
    names = ("constant", "text_tfidf_cosine", "pair_text_logistic")
    scores = {name: [None] * len(records) for name in names}
    for train_index, test_index in folds:
        train_rows = [records[i] for i in train_index]
        test_rows = [records[i] for i in test_index]
        y_train = [labels[row["instance_id"]] for row in train_rows]
        prior = sum(y_train) / len(y_train)
        encoder = fit_text_encoder(train_rows)
        cosine = text_cosine(encoder, test_rows)
        text_train = pair_text_matrix(encoder, train_rows)
        text_test = pair_text_matrix(encoder, test_rows)
        model = fit_logistic(text_train, y_train)
        for index, value in zip(test_index, cosine):
            scores["constant"][index] = prior
            scores["text_tfidf_cosine"][index] = float(value)
        for index, value in zip(test_index, _pair_scores(model, text_test)):
            scores["pair_text_logistic"][index] = value
    y = [labels[row["instance_id"]] for row in records]
    clusters = [row["repo"] for row in records]
    result = {}
    for name in names:
        metric = _metric(y, scores[name])
        metric["average_precision_interval"] = cluster_bootstrap(
            y, scores[name], clusters, average_precision, n_boot, seed)
        metric["ap_minus_prevalence"] = _ap_minus_prevalence(
            y, scores[name], clusters, n_boot, seed)
        result[name] = metric
    return {
        "cohort": {"pairs": len(records), "conflicts": sum(y),
                   "repositories": len(set(clusters)),
                   "prevalence": sum(y) / len(y)},
        "models": result,
    }


# ---------------------------------------------------------------------------
# Smoke fixture


def smoke(workdir=None) -> dict:
    """Run the full pipeline on tiny synthetic repositories."""
    import tempfile
    root = Path(workdir or tempfile.mkdtemp(prefix="prestart-smoke-"))
    root.mkdir(parents=True, exist_ok=True)
    records, labels = [], {}
    for repo_index in range(10):
        repo = root / f"repo-{repo_index}"
        (repo / "src").mkdir(parents=True, exist_ok=True)
        (repo / "tests").mkdir(parents=True, exist_ok=True)
        (repo / "src" / "auth.py").write_text(
            "def login(user, token):\n    return user\n", encoding="utf-8")
        (repo / "src" / "billing.py").write_text(
            "def charge(amount):\n    return amount\n", encoding="utf-8")
        (repo / "tests" / "test_auth.py").write_text(
            "def test_login():\n    assert True\n", encoding="utf-8")
        (repo / "docs.md").write_text("# docs\n", encoding="utf-8")
        conflict = repo_index % 2 == 0
        if conflict:
            task_a = ("Fix login token in src/auth.py and tests/test_auth.py "
                      f"for repo {repo_index}")
            task_b = f"Update auth login tests in src/auth.py for repo {repo_index}"
        else:
            task_a = f"Fix login token in src/auth.py for repo {repo_index}"
            task_b = f"Change billing amount in src/billing.py for repo {repo_index}"
        instance = f"smoke-{repo_index:02d}"
        records.append({
            "instance_id": instance,
            "repo": f"smoke/repo-{repo_index}",
            "label": None,
            "task_a": task_a,
            "task_b": task_b,
            "title_key": f"title-{repo_index}",
            "language": "Python",
            "agent_a": "Codex",
            "agent_b": "Codex" if repo_index % 3 else "Claude",
            "stratum": "same" if repo_index % 3 else "cross",
            "strict": True,
            "snapshot_path": str(repo),
            "snapshot_sha256": None,
            "snapshot_kind": "directory",
            "anchor_commit": None,
            "tree_oid": None,
        })
        labels[instance] = 1 if conflict else 0
    protocol = {"protocol_sha256": "smoke", "protocol_version": PROTOCOL_VERSION,
                "base_commit": "smoke"}
    result = run_pipeline(records, labels, protocol,
                          {"table_sha256": "smoke",
                           "sealed_manifest_sha256": "smoke",
                           "stage_manifest_sha256": "smoke"},
                          n_boot=200, timing_sample=3)
    model_path = root / "smoke.joblib"
    path_rows, scalars, _ = build_localization(records)
    model = fit_final_model(records, labels, path_rows, scalars,
                            quantiles_from_scores([0.5] * len(records)),
                            protocol,
                            {"table_sha256": "smoke",
                             "sealed_manifest_sha256": "smoke",
                             "stage_manifest_sha256": "smoke"})
    model.save(model_path)
    loaded = PrestartModel.load(model_path)
    scored = loaded.score(records[0]["task_a"], records[0]["task_b"],
                          records[0]["snapshot_path"])
    assert 0.0 <= scored["risk_probability"] <= 1.0
    assert scored["band"] in {"low", "elevated", "high"}
    if scored["risk_probability"] == 0.0:
        raise AssertionError("smoke score collapsed to zero")
    return {
        "pairs": len(records),
        "conflicts": sum(labels.values()),
        "primary_ap": result["models"]["primary_text_path_logistic"][
            "average_precision"],
        "artifact_bytes": model_path.stat().st_size,
        "smoke_score": scored["risk_probability"],
        "model_path": str(model_path),
    }
