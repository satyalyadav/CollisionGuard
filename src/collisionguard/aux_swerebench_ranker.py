"""Fixed full-tree pairwise ranker for external SWE-rebench dev rows.

The real stage is not read by this file until the runner is called with an
authorized manifest hash. Synthetic fixtures exercise the same code path.
The fitted object is a dense coefficient vector; no binary model is written.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path, PurePosixPath

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
for _path in (ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from file_predictor import predict_files, predict_files_tfidf

from .prestart_learned import (
    BACKTICK_RE,
    EXPLICIT_PATH_RE,
    MODULE_PATH_RE,
    ProtocolError,
    _path_tokens,
    _task_tokens,
    _timing_summary,
    canonical_json,
    sha256_file,
)

PROTOCOL_VERSION = "aux-swerebench-ranker-dev-1"
FEATURES = (
    "char_score",
    "char_rank_inverse",
    "name_score",
    "name_rank_inverse",
    "path_token_overlap",
    "basename_token_overlap",
    "directory_token_overlap",
    "identifier_match",
    "explicit_path_match",
    "kind_source",
    "kind_test",
    "kind_docs",
    "kind_config",
    "kind_other",
    "depth_norm",
    "basename_length_norm",
    "idf_token_overlap",
    "path_token_count_norm",
)
TOP_K = 5
MAX_POSITIVES = 8
MAX_HARD = 5
MAX_HASH = 5
MAX_PAIRS_PER_TASK = 40
BOOTSTRAP = 2000
BOOTSTRAP_SEED = 20261204
SOURCE_SUFFIXES = {
    ".py", ".pyi", ".js", ".jsx", ".ts", ".tsx", ".go", ".rs", ".java",
    ".cs", ".rb", ".php", ".c", ".h", ".cc", ".cpp", ".hpp", ".swift",
    ".kt", ".scala", ".sh", ".sql", ".vue", ".svelte", ".html", ".css",
    ".scss", ".lua", ".ex", ".exs", ".erl", ".pl", ".r", ".m", ".mm",
    ".dart", ".groovy", ".tf", ".proto",
}
CONFIG_SUFFIXES = {".json", ".yaml", ".yml", ".toml", ".ini", ".cfg",
                   ".conf", ".lock", ".env"}
DOC_SUFFIXES = {".md", ".rst", ".txt", ".adoc"}


class StageError(ValueError):
    """An external stage or its manifest failed validation."""


def load_protocol(path) -> dict:
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    expected = document.get("protocol_sha256")
    body = {key: value for key, value in document.items()
            if key != "protocol_sha256"}
    actual = hashlib.sha256(canonical_json(body)).hexdigest()
    if expected != actual:
        raise ProtocolError("SWE-rebench ranker protocol digest does not match")
    if document.get("protocol_version") != PROTOCOL_VERSION:
        raise ProtocolError("unexpected SWE-rebench ranker protocol version")
    return document


def _valid_path(value) -> bool:
    if not isinstance(value, str) or not value:
        return False
    path = PurePosixPath(value)
    return not path.is_absolute() and "\\" not in value and all(
        part not in ("", ".", "..") for part in path.parts)


def tree_digest(paths: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(paths)).encode("utf-8")).hexdigest()


def read_manifest(stage, manifest_path, manifest_sha256) -> tuple[dict, dict]:
    if not manifest_sha256:
        raise StageError("--manifest-sha256 is required")
    if not Path(stage).is_dir():
        raise StageError("stage directory is missing")
    manifest_path = Path(manifest_path)
    raw = manifest_path.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual != manifest_sha256:
        raise StageError("manifest SHA-256 does not match the supplied pin")
    manifest = json.loads(raw.decode("utf-8"))
    if manifest.get("schema") != "aux-swerebench-dev-manifest-v1":
        raise StageError("unexpected manifest schema")
    required = ("rows_path", "rows_sha256", "fit_count", "check_count",
                "repositories_disjoint", "excluded_repositories",
                "frozen_before_labels", "sealed_included")
    for key in required:
        if key not in manifest:
            raise StageError(f"manifest missing {key}")
    if manifest["fit_count"] != 64 or manifest["check_count"] != 32:
        raise StageError("manifest split counts are not 64 fit and 32 check")
    if manifest["repositories_disjoint"] is not True:
        raise StageError("manifest does not assert repository disjointness")
    if manifest["frozen_before_labels"] is not True:
        raise StageError("manifest is not frozen before labels")
    if manifest["sealed_included"] is not False:
        raise StageError("manifest includes sealed inputs")
    rows_path = Path(manifest["rows_path"])
    if rows_path.is_absolute() or ".." in rows_path.parts:
        raise StageError("rows_path must be relative and safe")
    rows_file = Path(stage) / rows_path
    if not rows_file.is_file():
        raise StageError("rows file is missing")
    if sha256_file(rows_file) != manifest["rows_sha256"]:
        raise StageError("rows SHA-256 does not match the manifest")
    rows = []
    with rows_file.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise StageError(f"invalid row JSON at line {number}") from exc
            rows.append(row)
    return manifest, {"rows": rows, "rows_file": rows_file}


def validate_stage(stage, manifest_path, manifest_sha256, authorized: bool) -> dict:
    if not authorized:
        raise StageError("--authorize-run is required before reading the stage")
    manifest, payload = read_manifest(stage, manifest_path, manifest_sha256)
    rows = payload["rows"]
    fit = [row for row in rows if row.get("split") == "fit"]
    check = [row for row in rows if row.get("split") == "check"]
    if len(fit) != 64 or len(check) != 32:
        raise StageError("row splits do not match the manifest counts")
    ids = [row.get("task_id") for row in rows]
    if any(not isinstance(value, str) or not value for value in ids):
        raise StageError("row has no task_id")
    if len(ids) != len(set(ids)):
        raise StageError("duplicate task_id")
    seen_repositories = set()
    for row in rows:
        for key in ("repo", "base_commit", "tree_sha256", "task_text",
                    "language"):
            if not isinstance(row.get(key), str) or not row[key]:
                raise StageError(f"row is missing {key}")
        if not isinstance(row.get("tree_paths"), list) or not row["tree_paths"]:
            raise StageError("row has no tree inventory")
        if any(not _valid_path(path) for path in row["tree_paths"]):
            raise StageError("row has an invalid tree path")
        if len(set(row["tree_paths"])) != len(row["tree_paths"]):
            raise StageError("row tree has duplicate paths")
        if tree_digest(row["tree_paths"]) != row["tree_sha256"]:
            raise StageError("row tree digest does not match its path inventory")
        if not isinstance(row.get("changed_paths"), list) or any(
                not isinstance(path, str) or not path
                for path in row["changed_paths"]):
            raise StageError("row has an invalid changed-path list")
        seen_repositories.add(row["repo"])
    fit_repos = {row["repo"] for row in fit}
    check_repos = {row["repo"] for row in check}
    if fit_repos & check_repos:
        raise StageError("fit and check repositories overlap")
    excluded = manifest.get("excluded_repositories") or {}
    if not isinstance(excluded, dict):
        raise StageError("excluded_repositories must be an object")
    excluded_values = set()
    for name, values in excluded.items():
        if not isinstance(values, list):
            raise StageError(f"excluded set {name} is not a list")
        excluded_values.update(value for value in values
                               if isinstance(value, str))
    if (fit_repos | check_repos) & excluded_values:
        raise StageError("a fit or check repository is in an excluded set")
    return {
        "manifest": manifest,
        "fit": fit,
        "check": check,
        "fit_repositories": len(fit_repos),
        "check_repositories": len(check_repos),
        "rows_sha256": manifest["rows_sha256"],
    }


def _kind(path: str) -> str:
    lower = path.lower()
    if {"test", "tests", "spec", "specs"} & set(_path_tokens(path)):
        return "test"
    suffix = PurePosixPath(path).suffix.lower()
    if suffix in DOC_SUFFIXES or "docs" in PurePosixPath(path).parts:
        return "docs"
    if suffix in CONFIG_SUFFIXES or PurePosixPath(path).name.lower().startswith(
            ("requirements", "package", "tsconfig", "makefile")):
        return "config"
    if suffix in SOURCE_SUFFIXES:
        return "source"
    return "other"


def _explicit_paths(task: str, tree: set[str]) -> set[str]:
    raw = list(EXPLICIT_PATH_RE.findall(task or ""))
    raw.extend(MODULE_PATH_RE.findall(task or ""))
    for token in BACKTICK_RE.findall(task or ""):
        token = token.strip()
        if "/" in token or "." in token:
            raw.append(token)
    mapping = {path.casefold(): path for path in tree}
    resolved = set()
    for token in raw:
        value = token.strip().strip("()[]{}<>,;:'\"").replace("\\", "/")
        value = value.strip("./").casefold()
        if not value:
            continue
        if value in mapping:
            resolved.add(mapping[value])
            continue
        matches = sorted(path for key, path in mapping.items()
                         if key.endswith("/" + value))
        if matches:
            resolved.add(matches[0])
    return resolved


def _idf(paths: list[str], task_tokens: set[str]) -> dict[str, float]:
    total = len(paths)
    counts = Counter()
    for path in paths:
        counts.update(task_tokens & _path_tokens(path))
    return {token: math.log((1 + total) / (1 + counts[token]))
            for token in task_tokens}


def path_vector(task: str, path: str, char_score: float, char_rank: int,
                name_score: float, name_rank: int, explicit: set[str],
                idf: dict[str, float]) -> list[float]:
    task_tokens = _task_tokens(task)
    path_tokens = _path_tokens(path)
    basename = PurePosixPath(path).name
    stem = PurePosixPath(path).stem
    base_tokens = _path_tokens(stem)
    dir_tokens = _path_tokens(str(PurePosixPath(path).parent))
    task_idf = sum(idf.values()) or 1.0
    shared_idf = sum(idf.get(token, 0.0)
                     for token in task_tokens & path_tokens)
    kind = _kind(path)
    return [
        float(char_score),
        1.0 / (1.0 + char_rank) if char_rank else 0.0,
        float(name_score),
        1.0 / (1.0 + name_rank) if name_rank else 0.0,
        len(task_tokens & path_tokens) / len(task_tokens)
        if task_tokens else 0.0,
        len(task_tokens & base_tokens) / len(task_tokens)
        if task_tokens else 0.0,
        len(task_tokens & dir_tokens) / len(task_tokens)
        if task_tokens else 0.0,
        1.0 if stem.casefold() in task_tokens else 0.0,
        1.0 if path in explicit else 0.0,
        1.0 if kind == "source" else 0.0,
        1.0 if kind == "test" else 0.0,
        1.0 if kind == "docs" else 0.0,
        1.0 if kind == "config" else 0.0,
        1.0 if kind == "other" else 0.0,
        min(len(PurePosixPath(path).parts) / 10.0, 1.0),
        min(len(basename) / 60.0, 1.0),
        shared_idf / task_idf,
        min(len(path_tokens) / 10.0, 1.0),
    ]


def task_candidates(row: dict) -> dict:
    """Build the full-tree path vectors for one task."""
    started = time.perf_counter()
    paths = row["tree_paths"]
    tree = set(paths)
    task = row["task_text"]
    task_tokens = _task_tokens(task)
    char_started = time.perf_counter()
    char = [(path, float(score)) for path, score in predict_files_tfidf(
        task, paths, top_k=len(paths))]
    char_seconds = time.perf_counter() - char_started
    name_started = time.perf_counter()
    name = [(path, float(score)) for path, score in predict_files(
        task, paths, top_k=len(paths))]
    name_seconds = time.perf_counter() - name_started
    char_rank = {path: index + 1 for index, (path, _score) in enumerate(char)}
    name_rank = {path: index + 1 for index, (path, _score) in enumerate(name)}
    char_score = dict(char)
    name_score = dict(name)
    explicit = _explicit_paths(task, tree)
    idf = _idf(paths, task_tokens)
    rows = []
    for path in paths:
        rows.append({
            "path": path,
            "vector": path_vector(
                task, path, char_score.get(path, 0.0),
                char_rank.get(path, 0), name_score.get(path, 0.0),
                name_rank.get(path, 0), explicit, idf),
        })
    return {
        "char_top5": [path for path, _score in char[:TOP_K]],
        "name_top5": [path for path, _score in name[:TOP_K]],
        "char_order": [path for path, _score in char],
        "rows": rows,
        "char_seconds": char_seconds,
        "name_seconds": name_seconds,
        "seconds": time.perf_counter() - started,
    }


def _pair_examples(row: dict, candidates: dict) -> tuple[list, list]:
    positives = sorted(set(row["changed_paths"]) & {
        item["path"] for item in candidates["rows"]})
    positives = positives[:MAX_POSITIVES]
    if not positives:
        return [], []
    positive_set = set(positives)
    char_order = candidates["char_order"]
    lexical_rank = {path: index for index, path in enumerate(char_order)}
    hard = sorted((path for path in char_order if path not in positive_set),
                  key=lambda path: (lexical_rank[path], path))[:MAX_HARD]
    hard_set = set(hard)
    hash_order = sorted(
        (path for path in char_order
         if path not in positive_set and path not in hard_set),
        key=lambda path: hashlib.sha256(
            (row["task_id"] + "|" + path).encode()).hexdigest())
    uniform = hash_order[:MAX_HASH]
    vectors = {item["path"]: item["vector"] for item in candidates["rows"]}
    return positives, hard + uniform, vectors


def fit_pairwise(fit: list[dict], candidates: dict) -> dict:
    differences = []
    labels = []
    tasks = 0
    skipped = 0
    for row in fit:
        candidates_row = candidates[row["task_id"]]
        positives, negatives, vectors = _pair_examples(row, candidates_row)
        if not positives or not negatives:
            skipped += 1
            continue
        tasks += 1
        count = 0
        for positive in positives:
            for negative in negatives:
                if count >= MAX_PAIRS_PER_TASK:
                    break
                difference = np.asarray(vectors[positive], dtype=np.float64) - np.asarray(
                    vectors[negative], dtype=np.float64)
                differences.append(difference)
                labels.append(1)
                differences.append(-difference)
                labels.append(0)
                count += 1
            if count >= MAX_PAIRS_PER_TASK:
                break
    if not differences:
        raise StageError("no pairwise training examples")
    matrix = np.asarray(differences, dtype=np.float64)
    scaler = StandardScaler()
    matrix = scaler.fit_transform(matrix)
    model = LogisticRegression(
        fit_intercept=False, C=0.1, solver="liblinear", max_iter=1000,
        random_state=0)
    model.fit(matrix, labels)
    return {
        "features": list(FEATURES),
        "coefficients": [float(value) for value in model.coef_[0]],
        "scaler_mean": [float(value) for value in scaler.mean_],
        "scaler_scale": [float(value) for value in scaler.scale_],
        "training_tasks": tasks,
        "skipped_tasks": skipped,
        "differences": len(differences),
    }


def score_paths(candidates: dict, model: dict) -> list[str]:
    scaler_mean = np.asarray(model["scaler_mean"])
    scaler_scale = np.asarray(model["scaler_scale"])
    coefficients = np.asarray(model["coefficients"])
    scored = []
    for item in candidates["rows"]:
        value = ((np.asarray(item["vector"]) - scaler_mean) / scaler_scale)
        scored.append((float(value @ coefficients), item["path"]))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [path for _score, path in scored[:TOP_K]]


def _task_metrics(reference: set[str], tree: set[str],
                  predicted: list[str]) -> dict | None:
    if not reference:
        return None
    in_tree = reference & tree
    hits = len(set(predicted) & reference)
    return {
        "all_reference": len(reference),
        "in_tree": len(in_tree),
        "hits": hits,
        "all_recall": hits / len(reference),
        "conditional_recall": hits / len(in_tree) if in_tree else None,
        "precision": hits / min(TOP_K, len(tree)) if tree else 0.0,
        "coverage": len(in_tree) / len(reference),
    }


def _mean(values):
    return float(sum(values) / len(values)) if values else None


def _paired(differences, repositories, n_boot=BOOTSTRAP,
            seed=BOOTSTRAP_SEED) -> dict:
    import random
    groups = {}
    for index, repo in enumerate(repositories):
        groups.setdefault(repo, []).append(index)
    keys = sorted(groups)
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        picks = [rng.randrange(len(keys)) for _ in keys]
        values = [differences[index] for pick in picks
                  for index in groups[keys[pick]]]
        means.append(sum(values) / len(values))
    means.sort()
    low = means[math.floor(0.025 * (len(means) - 1))]
    high = means[math.ceil(0.975 * (len(means) - 1))]
    return {
        "point": sum(differences) / len(differences),
        "low": low,
        "high": high,
        "n_clusters": len(keys),
        "task_wins": sum(1 for value in differences if value > 0),
        "tasks": len(differences),
    }


def evaluate_check(check: list[dict], candidates: dict,
                   model: dict) -> dict:
    learned_tasks = []
    fixed_tasks = []
    repositories = []
    runtimes = {"learned": [], "fixed": []}
    for row in check:
        candidates_row = candidates[row["task_id"]]
        started = time.perf_counter()
        learned_top5 = score_paths(candidates_row, model)
        learned_seconds = candidates_row["seconds"] + (
            time.perf_counter() - started)
        runtimes["learned"].append(learned_seconds)
        fixed_top5 = candidates_row["char_top5"]
        runtimes["fixed"].append(candidates_row["char_seconds"])
        tree = set(row["tree_paths"])
        reference = set(row["changed_paths"])
        learned = _task_metrics(reference, tree, learned_top5)
        fixed = _task_metrics(reference, tree, fixed_top5)
        if learned is None or fixed is None:
            continue
        learned_tasks.append(learned)
        fixed_tasks.append(fixed)
        repositories.append(row["repo"])
    if not learned_tasks:
        raise StageError("no check task has reference paths")
    all_delta = [l["all_recall"] - f["all_recall"]
                 for l, f in zip(learned_tasks, fixed_tasks)]
    conditional_pairs = [(l["conditional_recall"], f["conditional_recall"])
                         for l, f in zip(learned_tasks, fixed_tasks)
                         if l["conditional_recall"] is not None
                         and f["conditional_recall"] is not None]
    conditional_delta = [l - f for l, f in conditional_pairs]
    conditional_repos = [repo for repo, pair in zip(repositories,
                                                     zip(learned_tasks,
                                                         fixed_tasks))
                         if pair[0]["conditional_recall"] is not None
                         and pair[1]["conditional_recall"] is not None]
    if not conditional_delta:
        raise StageError("no check task has an in-tree reference for the gate")
    return {
        "tasks": len(learned_tasks),
        "tasks_with_in_tree_reference": len(conditional_delta),
        "coverage": _mean([item["coverage"] for item in learned_tasks]),
        "learned": {
            "all_reference_recall_at_5": _mean(
                [item["all_recall"] for item in learned_tasks]),
            "conditional_in_tree_recall_at_5": _mean(
                [item["conditional_recall"] for item in learned_tasks
                 if item["conditional_recall"] is not None]),
            "precision_at_5": _mean(
                [item["precision"] for item in learned_tasks]),
        },
        "fixed": {
            "all_reference_recall_at_5": _mean(
                [item["all_recall"] for item in fixed_tasks]),
            "conditional_in_tree_recall_at_5": _mean(
                [item["conditional_recall"] for item in fixed_tasks
                 if item["conditional_recall"] is not None]),
            "precision_at_5": _mean(
                [item["precision"] for item in fixed_tasks]),
        },
        "paired": {
            "all_reference_recall_delta": _paired(
                all_delta, repositories),
            "conditional_in_tree_recall_delta": _paired(
                conditional_delta, conditional_repos),
        },
        "runtime": {
            "learned": _timing_summary(runtimes["learned"]),
            "fixed": _timing_summary(runtimes["fixed"]),
        },
    }


def run_stage(stage, manifest_path, manifest_sha256, authorized: bool) -> dict:
    if not authorized:
        raise StageError("--authorize-run is required before reading the stage")
    validated = validate_stage(stage, manifest_path, manifest_sha256,
                               authorized=True)
    fit = validated["fit"]
    check = validated["check"]
    started = time.perf_counter()
    fit_candidates = {}
    check_candidates = {}
    for row in fit:
        fit_candidates[row["task_id"]] = task_candidates(row)
    for row in check:
        check_candidates[row["task_id"]] = task_candidates(row)
    features_started = time.perf_counter()
    model = fit_pairwise(fit, fit_candidates)
    fit_seconds = time.perf_counter() - features_started
    check_result = evaluate_check(check, check_candidates, model)
    check_candidate_seconds = sum(
        check_candidates[row["task_id"]]["seconds"] for row in check)
    gate = (
        check_result["paired"]["conditional_in_tree_recall_delta"]["point"] > 0
        and check_result["paired"]["conditional_in_tree_recall_delta"]["low"] > 0
        and check_result["tasks_with_in_tree_reference"] >= 16
        and check_result["paired"]["all_reference_recall_delta"]["point"] >= 0)
    return {
        "protocol_version": PROTOCOL_VERSION,
        "stage": {
            "fit_tasks": len(fit),
            "check_tasks": len(check),
            "fit_repositories": validated["fit_repositories"],
            "check_repositories": validated["check_repositories"],
            "rows_sha256": validated["rows_sha256"],
        },
        "model": model,
        "check": check_result,
        "stage2_gate": {
            "passed": gate,
            "rule": "conditional recall delta interval above zero on at least 16 tasks and nonnegative all-reference point estimate",
            "checked_from_external_check_only": True,
        },
        "stage2_status": "not_run_until_gate_and_separate_authorization",
        "efficiency": {
            "elapsed_seconds": time.perf_counter() - started,
            "fit_seconds": fit_seconds,
            "check_candidate_seconds_total": check_candidate_seconds,
            "processes": 1,
            "blas_threads": 1,
            "peak_rss_kb": _peak_rss(),
            "api_spend_usd": 0.0,
        },
        "privacy": {
            "aggregate_only": True,
            "row_level_outputs": False,
            "binary_model": False,
        },
        "limits": [
            "External development fit/check only; no sealed inputs.",
            "Full tree path inventory is used; no file content or changed path is a feature.",
            "Check labels are used only for evaluation, not for fitting or threshold selection.",
            "Stage 2 is not run and is allowed only if the frozen external gate passes.",
        ],
    }


def _peak_rss():
    import resource
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def make_fixture(root) -> tuple[Path, Path, str]:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    paths = ["src/auth.py", "src/billing.py", "tests/test_auth.py",
             "docs/readme.md", "config/settings.json", "scripts/run.sh"]
    rows = []
    for index in range(96):
        split = "fit" if index < 64 else "check"
        repo = f"fixture/repo-{index:03d}"
        task = f"Fix auth login variant {index} in src/auth.py"
        changed = ["src/auth.py"] if index % 2 == 0 else ["src/billing.py"]
        if index % 7 == 0:
            changed.append("src/missing.py")
        rows.append({
            "task_id": f"fixture-task-{index:03d}",
            "split": split,
            "repo": repo,
            "base_commit": hashlib.sha1(
                f"base-{index}".encode()).hexdigest(),
            "tree_sha256": tree_digest(paths),
            "tree_paths": paths,
            "task_text": task,
            "changed_paths": changed,
            "language": "Python",
        })
    rows_path = root / "rows.jsonl"
    rows_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n",
                         encoding="utf-8")
    manifest = {
        "schema": "aux-swerebench-dev-manifest-v1",
        "rows_path": "rows.jsonl",
        "rows_sha256": sha256_file(rows_path),
        "fit_count": 64,
        "check_count": 32,
        "repositories_disjoint": True,
        "excluded_repositories": {
            "locked": ["fixture/locked"],
            "natural": ["fixture/natural"],
            "previous": ["fixture/previous"],
        },
        "frozen_before_labels": True,
        "sealed_included": False,
        "created_at": "2026-12-02T02:20:00Z",
    }
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                             encoding="utf-8")
    return root, manifest_path, sha256_file(manifest_path)


def self_check() -> dict:
    import tempfile
    with tempfile.TemporaryDirectory(prefix="aux-swerebench-fixture-") as temp:
        stage, manifest, digest = make_fixture(temp)
        result = run_stage(stage, manifest, digest, authorized=True)
        result["fixture"] = {"fit": 64, "check": 32, "synthetic": True}
        return result
