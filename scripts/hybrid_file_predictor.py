"""Development-only pinned-tree path and multi-language declaration predictor.

Scores are fixed ranking heuristics, not calibrated probabilities. Index once per
commit (caching both the path TF-IDF matrix and an inverted symbol index) and
reuse the object for multiple pairs. No checkout files are read.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

from sklearn.feature_extraction.text import TfidfVectorizer

try:
    from .forecast_prospective_plan_overlap import _resolve_pin
except ImportError:
    from forecast_prospective_plan_overlap import _resolve_pin

MAX_BLOB = 2 * 1024 * 1024
MAX_GIT_OUTPUT_BYTES = 64 * 1024 * 1024
GIT_TIMEOUT_SECONDS = 20

PYTHON_EXTENSIONS = ('.py', '.pyi')
GO_EXTENSIONS = ('.go',)
JS_TS_EXTENSIONS = ('.js', '.jsx', '.ts', '.tsx', '.mjs', '.cjs')
SYMBOL_EXTENSIONS = PYTHON_EXTENSIONS + GO_EXTENSIONS + JS_TS_EXTENSIONS

_IDENT_RE = re.compile(r'[A-Za-z_][A-Za-z_0-9]*(?:\.[A-Za-z_][A-Za-z_0-9]*)*')
_WORD_RE = re.compile(r'[a-z0-9]+')
_CAMEL_SPLIT_RE = re.compile(r'[A-Z]+(?=[A-Z][a-z]|[0-9]|$)|[A-Z]?[a-z]+|[0-9]+')

_GO_FUNC_RE = re.compile(
    r'^\s*func\s+(?:\(\s*(?:[A-Za-z_][A-Za-z0-9_]*\s+)?\*?([A-Za-z_][A-Za-z0-9_]*)(?:\[[^\]]*\])?\s*\)\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[[^\]]*\]\s*)?\(',
    re.MULTILINE,
)
_GO_TYPE_RE = re.compile(
    r'^\s*type\s+([A-Za-z_][A-Za-z0-9_]*)\s+(?:struct|interface)\b',
    re.MULTILINE,
)
_JS_CLASS_RE = re.compile(
    r'^\s*(?:export\s+(?:default\s+)?)?(?:abstract\s+)?class\s+([A-Za-z_$][A-Za-z0-9_$]*)',
    re.MULTILINE,
)
_JS_FUNC_RE = re.compile(
    r'^\s*(?:export\s+(?:default\s+)?)?(?:async\s+)?function\s*\*?\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*\(',
    re.MULTILINE,
)
_JS_TYPE_RE = re.compile(
    r'^\s*(?:export\s+)?(?:interface|type|enum)\s+([A-Za-z_$][A-Za-z0-9_$]*)',
    re.MULTILINE,
)
_JS_CONST_FN_RE = re.compile(
    r'^\s*(?:export\s+)?(?:const|let)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*(?:async\s*)?(?:\([^)]*\)|[A-Za-z_$][A-Za-z0-9_$]*)\s*=>',
    re.MULTILINE,
)


def extract_symbols(source: bytes) -> tuple[str, ...]:
    """Return dotted Python declaration names, including nested declarations."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, UnicodeDecodeError, RecursionError):
        return ()
    names = set()

    class Visitor(ast.NodeVisitor):
        def __init__(self):
            self.scope = []

        def declaration(self, node):
            self.scope.append(node.name)
            names.add('.'.join(self.scope))
            self.generic_visit(node)
            self.scope.pop()

        visit_ClassDef = declaration
        visit_FunctionDef = declaration
        visit_AsyncFunctionDef = declaration

    try:
        Visitor().visit(tree)
    except RecursionError:
        return ()
    return tuple(sorted(names))


def extract_go_symbols(source: bytes) -> tuple[str, ...]:
    """Extract Go type, function, and receiver method declarations."""
    try:
        text = source.decode('utf-8')
    except UnicodeDecodeError:
        return ()
    names = set()
    for match in _GO_TYPE_RE.finditer(text):
        names.add(match.group(1))
    for match in _GO_FUNC_RE.finditer(text):
        recv, func_name = match.group(1), match.group(2)
        if recv:
            names.add(f'{recv}.{func_name}')
        else:
            names.add(func_name)
    return tuple(sorted(names))


def extract_js_ts_symbols(source: bytes) -> tuple[str, ...]:
    """Extract top-level JS/TS class, function, arrow, and type declarations."""
    try:
        text = source.decode('utf-8')
    except UnicodeDecodeError:
        return ()
    names = set()
    for pattern in (_JS_CLASS_RE, _JS_FUNC_RE, _JS_TYPE_RE, _JS_CONST_FN_RE):
        for match in pattern.finditer(text):
            names.add(match.group(1))
    return tuple(sorted(names))


def extract_symbols_for_path(path: str, source: bytes, *, multi_lang: bool = True) -> tuple[str, ...]:
    """Dispatch declaration extraction by file extension."""
    if path.endswith(PYTHON_EXTENSIONS):
        return extract_symbols(source)
    if not multi_lang:
        return ()
    if path.endswith(GO_EXTENSIONS):
        return extract_go_symbols(source)
    if path.endswith(JS_TS_EXTENSIONS):
        return extract_js_ts_symbols(source)
    return ()


def _split_identifier_tokens(symbol: str) -> tuple[str, ...]:
    """Split a leaf snake_case/camelCase identifier into normalized lowercase parts."""
    leaf = symbol.rsplit('.', 1)[-1]
    parts: list[str] = []
    for chunk in leaf.split('_'):
        if not chunk:
            continue
        subparts = _CAMEL_SPLIT_RE.findall(chunk)
        parts.extend(sub.lower() for sub in subparts if sub)
    return tuple(parts)


def _git(repo, args, data=None):
    # Use the same isolated Git environment as the pinned-tree resolver. In
    # particular, caller GIT_DIR/GIT_WORK_TREE values must not redirect later
    # batch queries away from the repository that supplied the pinned tree.
    env = {
        'PATH': os.environ.get('PATH', '/usr/bin:/bin'),
        'HOME': tempfile.gettempdir(),
        'LC_ALL': 'C',
        'GIT_CONFIG_NOSYSTEM': '1',
        'GIT_CONFIG_GLOBAL': os.devnull,
        'GIT_OPTIONAL_LOCKS': '0',
        'GIT_TERMINAL_PROMPT': '0',
        'GIT_NO_REPLACE_OBJECTS': '1',
        'GIT_NO_LAZY_FETCH': '1',
    }
    kwargs = {
        'stdout': subprocess.PIPE,
        'stderr': subprocess.DEVNULL,
        'env': env,
        'timeout': GIT_TIMEOUT_SECONDS,
        'check': True,
    }
    if data is None:
        kwargs['stdin'] = subprocess.DEVNULL
    else:
        # subprocess.run uses a pipe for input, keeping cat-file batch requests
        # intact while the rest of the Git environment remains isolated.
        kwargs['input'] = data
    output = subprocess.run(['git', '-C', str(repo), *args], **kwargs).stdout
    if len(output) > MAX_GIT_OUTPUT_BYTES:
        raise ValueError('pinned Git query exceeded the output limit')
    return output


class PinnedIndex:
    def __init__(
        self,
        repo: Path,
        commit: str,
        *,
        multi_lang: bool = True,
        enable_token_symbols: bool = True,
    ):
        start = time.perf_counter()
        root, tree, _, entries = _resolve_pin(Path(repo), commit)
        self.commit, self.tree = commit, tree
        self.multi_lang = bool(multi_lang)
        self.enable_token_symbols = bool(enable_token_symbols)
        self.paths = sorted(
            path for path, e in entries.items()
            if e['type'] == 'blob' and e['mode'] in ('100644', '100755')
        )

        extensions = SYMBOL_EXTENSIONS if self.multi_lang else PYTHON_EXTENSIONS
        source_oids = {path: entries[path]['oid'] for path in self.paths if path.endswith(extensions)}
        ids = sorted(set(source_oids.values()))
        request = ''.join(oid + '\n' for oid in ids).encode('ascii')
        sizes = _git(root, ['cat-file', '--batch-check=%(objectname) %(objectsize)'], request).splitlines() if ids else []
        size_by_oid = {}
        for line in sizes:
            fields = line.decode('ascii').split()
            if len(fields) != 2:
                raise ValueError('unexpected Git batch size response')
            oid, size_text = fields
            size = int(size_text)
            if size <= MAX_BLOB:
                size_by_oid[oid] = size
        selected = sorted(size_by_oid)
        batch_output_bytes = sum(
            len(f'{oid} blob {size}\n'.encode('ascii')) + size + 1
            for oid, size in size_by_oid.items()
        )
        if batch_output_bytes > MAX_GIT_OUTPUT_BYTES:
            raise ValueError(
                f'pinned Git batch output estimate {batch_output_bytes} bytes '
                f'exceeds the {MAX_GIT_OUTPUT_BYTES}-byte limit'
            )
        raw = _git(root, ['cat-file', '--batch'], ''.join(x + '\n' for x in selected).encode('ascii')) if selected else b''

        oid_to_paths: dict[str, list[str]] = defaultdict(list)
        for path, oid in source_oids.items():
            oid_to_paths[oid].append(path)

        # Extract declarations per (oid, language-group) using the first matching extension
        raw_blobs: dict[str, bytes] = {}
        pos = 0
        for oid in selected:
            end = raw.index(b'\n', pos)
            obj, kind, size_str = raw[pos:end].decode('ascii').split()
            if obj != oid or kind != 'blob':
                raise ValueError('unexpected Git object')
            size = int(size_str)
            raw_blobs[oid] = raw[end + 1:end + 1 + size]
            pos = end + 1 + size + 1

        self.symbols: dict[str, tuple[str, ...]] = {}
        parsed_cache: dict[tuple[str, str], tuple[str, ...]] = {}
        for path, oid in source_oids.items():
            blob = raw_blobs.get(oid)
            if blob is None:
                self.symbols[path] = ()
                continue
            ext_key = (
                'py' if path.endswith(PYTHON_EXTENSIONS)
                else 'go' if path.endswith(GO_EXTENSIONS)
                else 'js'
            )
            cache_key = (oid, ext_key)
            if cache_key not in parsed_cache:
                parsed_cache[cache_key] = extract_symbols_for_path(
                    path, blob, multi_lang=self.multi_lang
                )
            self.symbols[path] = parsed_cache[cache_key]

        self._build_path_vectorizer()
        self._build_symbol_indexes()
        self.index_seconds = time.perf_counter() - start

    def _build_path_vectorizer(self) -> None:
        self._indexed_path_count = len(self.paths)
        self._path_vectorizer: TfidfVectorizer | None = None
        self._path_matrix = None
        if not self.paths:
            return
        file_documents = [' '.join(_WORD_RE.findall(path.lower())) for path in self.paths]
        vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), lowercase=True)
        try:
            self._path_matrix = vectorizer.fit_transform(file_documents)
            self._path_vectorizer = vectorizer
        except ValueError as exc:
            if 'empty vocabulary' not in str(exc):
                raise

    def _build_symbol_indexes(self) -> None:
        self._exact_index: dict[str, list[tuple[str, str]]] = defaultdict(list)
        multi_entries: list[tuple[tuple[str, ...], str, str]] = []
        token_freq: Counter[str] = Counter()

        for path, syms in self.symbols.items():
            for name in syms:
                leaf = name.rsplit('.', 1)[-1]
                if len(leaf) >= 3:
                    self._exact_index[name].append((path, name))
                    if leaf != name:
                        self._exact_index[leaf].append((path, name))
                if self.enable_token_symbols:
                    parts = _split_identifier_tokens(name)
                    if len(parts) >= 2 and all(len(p) >= 2 for p in parts) and sum(len(p) for p in parts) >= 6:
                        multi_entries.append((parts, path, name))
                        token_freq.update(set(parts))

        self._token_anchor_index: dict[str, list[tuple[frozenset[str], str, str]]] = defaultdict(list)
        for parts, path, name in multi_entries:
            anchor = min(parts, key=lambda p: (token_freq[p], -len(p), p))
            self._token_anchor_index[anchor].append((frozenset(parts), path, name))

    def _path_similarities(self, task: str) -> list[float]:
        n = len(self.paths)
        if not task.strip() or self._path_matrix is None or self._path_vectorizer is None:
            return [0.0] * n
        if n != self._indexed_path_count:
            # Fallback if a caller mutated self.paths after construction
            self._build_path_vectorizer()
            if self._path_matrix is None or self._path_vectorizer is None:
                return [0.0] * n
        q_vec = self._path_vectorizer.transform([task])
        sims = (self._path_matrix @ q_vec.T).toarray().ravel()
        return [float(x) for x in sims]

    def rank(self, task: str, top_k: int = 5):
        if top_k <= 0 or not self.paths:
            return []
        if not task.strip():
            return [{'path': p, 'score': 0.0, 'symbols': []} for p in sorted(self.paths)[:top_k]]

        path_sims = self._path_similarities(task)

        # 1. Exact identifier matching via inverted index
        words = set(_IDENT_RE.findall(task))
        words |= {part for word in tuple(words) for part in word.split('.')}

        exact_hits: dict[str, set[str]] = defaultdict(set)
        for word in words:
            for path, full_name in self._exact_index.get(word, ()):
                exact_hits[path].add(full_name)

        # 2. Tokenized snake_case/camelCase matching for multi-part declarations
        token_hits: dict[str, set[str]] = defaultdict(set)
        if self.enable_token_symbols and self._token_anchor_index:
            task_words = set(_WORD_RE.findall(task.lower()))
            for word in task_words:
                for required_parts, path, full_name in self._token_anchor_index.get(word, ()):
                    if required_parts.issubset(task_words):
                        token_hits[path].add(full_name)

        ranked = []
        for path, sim in zip(self.paths, path_sims):
            exact_syms = exact_hits.get(path)
            if exact_syms:
                bonus = 1.0
                matched = sorted(exact_syms | token_hits.get(path, set()))
            elif path in token_hits:
                bonus = 0.5
                matched = sorted(token_hits[path])
            else:
                bonus = 0.0
                matched = []
            ranked.append({'path': path, 'score': sim + bonus, 'symbols': matched})

        ranked.sort(key=lambda row: (-row['score'], row['path']))
        return ranked[:top_k]

    def predict_pair(self, task_a: str, task_b: str, top_k: int = 5):
        start = time.perf_counter()
        a, b = self.rank(task_a, top_k), self.rank(task_b, top_k)
        # Zero-evidence tie fillers must not contribute to predicted overlap.
        left = {row['path'] for row in a if row['score'] > 0}
        right = {row['path'] for row in b if row['score'] > 0}
        union = left | right
        risk = len(left & right) / len(union) if union else 0.0
        return {
            'base_commit': self.commit,
            'base_tree': self.tree,
            'task_a_files': a,
            'task_b_files': b,
            'risk_score': risk,
            'score_kind': 'uncalibrated_jaccard_ranking_score',
            'prediction_seconds': time.perf_counter() - start,
            'index_seconds': self.index_seconds,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--commit', required=True, help='full pinned commit ID')
    parser.add_argument('--task-a', required=True)
    parser.add_argument('--task-b', required=True)
    parser.add_argument('--top-k', type=int, default=5)
    parser.add_argument('--python-only', action='store_true', help='index Python files only')
    parser.add_argument('--exact-only', action='store_true', help='require exact case-sensitive symbol matches')
    args = parser.parse_args()
    if args.top_k <= 0:
        parser.error('--top-k must be positive')
    index = PinnedIndex(
        args.repo,
        args.commit,
        multi_lang=not args.python_only,
        enable_token_symbols=not args.exact_only,
    )
    print(json.dumps(index.predict_pair(args.task_a, args.task_b, args.top_k), sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
