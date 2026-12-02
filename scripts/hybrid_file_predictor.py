"""Development-only pinned-tree path and declaration predictor.

Scores are fixed ranking heuristics, not calibrated probabilities. Index once per
commit and reuse the object for multiple pairs. No checkout files are read.

The default ``legacy`` scorer reproduces the original per-query path TF-IDF
exactly (the task is part of the fitted corpus). ``scorer='cached'`` is an
opt-in, versioned fast mode that fits TF-IDF on file paths only; it is faster
for repeated queries but can change scores and rankings. Multi-language
extraction and tokenized symbol matching are also opt-in experimental modes.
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
    from .file_predictor import predict_files_tfidf
    from .forecast_prospective_plan_overlap import _resolve_pin
except ImportError:
    from file_predictor import predict_files_tfidf
    from forecast_prospective_plan_overlap import _resolve_pin

MAX_BLOB = 2 * 1024 * 1024
MAX_GIT_OUTPUT_BYTES = 64 * 1024 * 1024
GIT_TIMEOUT_SECONDS = 20
SCORERS = ('legacy', 'cached')
DEFAULT_SCORER = 'legacy'

PYTHON_EXTENSIONS = ('.py', '.pyi')
GO_EXTENSIONS = ('.go',)
JS_TS_EXTENSIONS = ('.js', '.jsx', '.ts', '.tsx', '.mjs', '.cjs')
SYMBOL_EXTENSIONS = PYTHON_EXTENSIONS + GO_EXTENSIONS + JS_TS_EXTENSIONS

_IDENT_RE = re.compile(r'[A-Za-z_][A-Za-z_0-9]*(?:\.[A-Za-z_][A-Za-z_0-9]*)*')
_WORD_RE = re.compile(r'[a-z0-9]+')
_CAMEL_SPLIT_RE = re.compile(r'[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+')

_GO_FUNC_RE = re.compile(
    r'^\s*func\s+(?:\(\s*(?:[A-Za-z_][A-Za-z0-9_]*\s+)?\*?([A-Za-z_][A-Za-z0-9_]*)(?:\[[^\]]*\])?\s*\)\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[[^\]]*\]\s*)?\(',
    re.MULTILINE,
)
_GO_TYPE_RE = re.compile(
    r'^\s*type\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[[^\]]*\]\s*)?(?:struct|interface)\b',
    re.MULTILINE,
)
_GO_ALIAS_RE = re.compile(
    r'^\s*type\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[[^\]]*\]\s*)?=',
    re.MULTILINE,
)
_JS_CLASS_RE = re.compile(
    r'^\s*(?:export\s+(?:default\s+)?)?(?:abstract\s+)?class\s+([A-Za-z_$][A-Za-z0-9_$]*)',
    re.MULTILINE,
)
_JS_FUNC_RE = re.compile(
    r'^\s*(?:export\s+(?:default\s+)?)?(?:async\s+)?function\s*\*?\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*(?:<[^>\n]*>\s*)?\(',
    re.MULTILINE,
)
_JS_TYPE_RE = re.compile(
    r'^\s*(?:export\s+)?(?:interface|type|enum)\s+([A-Za-z_$][A-Za-z0-9_$]*)',
    re.MULTILINE,
)
_JS_CONST_FN_RE = re.compile(
    r'^\s*(?:export\s+(?:default\s+)?)?(?:const|let)\s+([A-Za-z_$][A-Za-z0-9_$]*)'
    r'\s*(?::[^=\n]+)?=\s*(?:async\s*)?(?:<[^>\n]*>\s*)?'
    r'(?:\([^)\n]*\)|[A-Za-z_$][A-Za-z0-9_$]*)\s*(?::[^=\n]+)?=>',
    re.MULTILINE,
)


def _blank_noncode(text: str) -> str:
    """Replace comments and string/template literals with spaces, keeping newlines.

    This is deliberately a small lexical filter, not a parser. It prevents
    commented-out or quoted declarations from producing false symbols while
    preserving line structure for the anchored declaration regexes.
    """
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        if ch == '/' and i + 1 < n and text[i + 1] == '/':
            end = text.find('\n', i)
            end = n if end == -1 else end
        elif ch == '/' and i + 1 < n and text[i + 1] == '*':
            close = text.find('*/', i + 2)
            end = n if close == -1 else close + 2
        elif ch in ('"', "'", '`'):
            quote = ch
            end = i + 1
            while end < n:
                if text[end] == '\\' and quote != '`':
                    end += 2
                    continue
                if text[end] == quote:
                    end += 1
                    break
                if text[end] == '\n' and quote != '`':
                    break
                end += 1
        else:
            out.append(ch)
            i += 1
            continue
        out.append(''.join(c if c == '\n' else ' ' for c in text[i:end]))
        i = end
    return ''.join(out)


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
    """Extract Go type, function, and receiver method declarations.

    Best-effort regex extraction over comment- and literal-free source. It does
    not resolve build tags, generated code, or declarations created by macros.
    """
    try:
        text = _blank_noncode(source.decode('utf-8'))
    except UnicodeDecodeError:
        return ()
    names = set()
    for pattern in (_GO_TYPE_RE, _GO_ALIAS_RE):
        for match in pattern.finditer(text):
            names.add(match.group(1))
    for match in _GO_FUNC_RE.finditer(text):
        recv, func_name = match.group(1), match.group(2)
        if recv:
            names.add(f'{recv}.{func_name}')
        else:
            names.add(func_name)
    return tuple(sorted(names))


def extract_js_ts_symbols(source: bytes) -> tuple[str, ...]:
    """Extract top-level JS/TS class, function, arrow, and type declarations.

    Best-effort regex extraction over comment- and literal-free source. It does
    not follow re-exports, decorators, or declarations inside expressions.
    """
    try:
        text = _blank_noncode(source.decode('utf-8'))
    except UnicodeDecodeError:
        return ()
    names = set()
    for pattern in (_JS_CLASS_RE, _JS_FUNC_RE, _JS_TYPE_RE, _JS_CONST_FN_RE):
        for match in pattern.finditer(text):
            names.add(match.group(1))
    return tuple(sorted(names))


def extract_symbols_for_path(path: str, source: bytes, *, multi_lang: bool = False) -> tuple[str, ...]:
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


def _task_tokens(task: str) -> set[str]:
    """Return lowercase word and camelCase/snake_case token parts from a task."""
    tokens = set(_WORD_RE.findall(task.lower()))
    for identifier in _IDENT_RE.findall(task):
        for part in identifier.split('.'):
            tokens.update(_split_identifier_tokens(part))
    return tokens


def _batch_chunks(selected: list[str], size_by_oid: dict[str, int]):
    """Yield Git cat-file batches whose estimated output stays under the cap."""
    chunk: list[str] = []
    total = 0
    for oid in selected:
        size = size_by_oid[oid]
        cost = len(f'{oid} blob {size}\n'.encode('ascii')) + size + 1
        if cost > MAX_GIT_OUTPUT_BYTES:
            raise ValueError('a pinned blob exceeds the Git output limit')
        if chunk and total + cost > MAX_GIT_OUTPUT_BYTES:
            yield chunk
            chunk, total = [], 0
        chunk.append(oid)
        total += cost
    if chunk:
        yield chunk


def _parse_batch(raw: bytes, selected: list[str]) -> dict[str, bytes]:
    """Parse ``git cat-file --batch`` output for the requested object IDs."""
    blobs: dict[str, bytes] = {}
    pos = 0
    for oid in selected:
        end = raw.index(b'\n', pos)
        obj, kind, size_str = raw[pos:end].decode('ascii').split()
        if obj != oid or kind != 'blob':
            raise ValueError('unexpected Git object')
        size = int(size_str)
        blobs[oid] = raw[end + 1:end + 1 + size]
        pos = end + 1 + size + 1
    return blobs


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
        multi_lang: bool = False,
        enable_token_symbols: bool = False,
        scorer: str = DEFAULT_SCORER,
    ):
        if scorer not in SCORERS:
            raise ValueError(f'scorer must be one of {SCORERS}')
        start = time.perf_counter()
        root, tree, _, entries = _resolve_pin(Path(repo), commit)
        self.commit, self.tree = commit, tree
        self.multi_lang = bool(multi_lang)
        self.enable_token_symbols = bool(enable_token_symbols)
        self.scorer = scorer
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
        if batch_output_bytes > MAX_GIT_OUTPUT_BYTES and not self.multi_lang:
            # Preserve the original Python-only fail-fast contract. The optional
            # multi-language mode splits the same work into bounded batches.
            raise ValueError(
                f'pinned Git batch output estimate {batch_output_bytes} bytes '
                f'exceeds the {MAX_GIT_OUTPUT_BYTES}-byte limit'
            )
        raw_blobs: dict[str, bytes] = {}
        chunks = _batch_chunks(selected, size_by_oid) if self.multi_lang else ([selected] if selected else [])
        for chunk in chunks:
            raw = _git(root, ['cat-file', '--batch'], ''.join(x + '\n' for x in chunk).encode('ascii'))
            raw_blobs.update(_parse_batch(raw, chunk))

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

        if self.scorer == 'cached':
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
                    if len(parts) >= 2 and all(len(p) >= 3 for p in parts) and sum(len(p) for p in parts) >= 8:
                        multi_entries.append((parts, path, name))
                        token_freq.update(set(parts))

        self._token_anchor_index: dict[str, list[tuple[frozenset[str], str, str]]] = defaultdict(list)
        for parts, path, name in multi_entries:
            anchor = min(parts, key=lambda p: (token_freq[p], -len(p), p))
            self._token_anchor_index[anchor].append((frozenset(parts), path, name))

    def _legacy_path_scores(self, task: str) -> list[float]:
        """Reproduce the original per-query TF-IDF exactly (task in corpus)."""
        try:
            scores = dict(predict_files_tfidf(task, self.paths, top_k=len(self.paths)))
        except ValueError as exc:
            if 'empty vocabulary' not in str(exc):
                raise
            scores = dict.fromkeys(self.paths, 0.0)
        return [scores[path] for path in self.paths]

    def _cached_path_scores(self, task: str) -> list[float]:
        """Versioned fast mode: TF-IDF fitted on file paths only."""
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

    def _path_scores(self, task: str) -> list[float]:
        if self.scorer == 'legacy':
            return self._legacy_path_scores(task)
        return self._cached_path_scores(task)

    def rank(self, task: str, top_k: int = 5):
        if top_k <= 0 or not self.paths:
            return []
        if not task.strip():
            return [{'path': p, 'score': 0.0, 'symbols': []} for p in sorted(self.paths)[:top_k]]

        path_sims = self._path_scores(task)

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
            task_words = _task_tokens(task)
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
    parser.add_argument('--cached-scorer', action='store_true',
                        help='use the faster file-only TF-IDF index (scores may differ)')
    parser.add_argument('--multi-lang', action='store_true',
                        help='experimental: also extract Go and JS/TS declarations')
    parser.add_argument('--token-symbols', action='store_true',
                        help='experimental: also match multi-part snake_case/camelCase names')
    args = parser.parse_args()
    if args.top_k <= 0:
        parser.error('--top-k must be positive')
    index = PinnedIndex(
        args.repo,
        args.commit,
        multi_lang=args.multi_lang,
        enable_token_symbols=args.token_symbols,
        scorer='cached' if args.cached_scorer else DEFAULT_SCORER,
    )
    print(json.dumps(index.predict_pair(args.task_a, args.task_b, args.top_k), sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
