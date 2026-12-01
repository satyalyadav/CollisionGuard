"""Development-only pinned-tree path and Python declaration predictor.

Scores are fixed ranking heuristics, not calibrated probabilities. Index once per
commit and reuse the object for multiple pairs. No checkout files are read.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

try:
    from .file_predictor import predict_files_tfidf
    from .forecast_prospective_plan_overlap import _resolve_pin
except ImportError:
    from file_predictor import predict_files_tfidf
    from forecast_prospective_plan_overlap import _resolve_pin

MAX_BLOB = 2 * 1024 * 1024
MAX_GIT_OUTPUT_BYTES = 64 * 1024 * 1024
GIT_TIMEOUT_SECONDS = 20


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
    def __init__(self, repo: Path, commit: str):
        start = time.perf_counter()
        root, tree, _, entries = _resolve_pin(Path(repo), commit)
        self.commit, self.tree = commit, tree
        self.paths = sorted(path for path, e in entries.items()
                            if e['type'] == 'blob' and e['mode'] in ('100644', '100755'))
        python = {path: entries[path]['oid'] for path in self.paths if path.endswith(('.py', '.pyi'))}
        ids = sorted(set(python.values()))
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
        blobs = {}
        pos = 0
        for oid in selected:
            end = raw.index(b'\n', pos)
            obj, kind, size = raw[pos:end].decode('ascii').split()
            if obj != oid or kind != 'blob':
                raise ValueError('unexpected Git object')
            size = int(size)
            blobs[oid] = extract_symbols(raw[end + 1:end + 1 + size])
            pos = end + 1 + size + 1
        self.symbols = {path: blobs.get(oid, ()) for path, oid in python.items()}
        self.index_seconds = time.perf_counter() - start

    def rank(self, task: str, top_k: int = 5):
        if top_k <= 0 or not self.paths:
            return []
        try:
            path_scores = dict(predict_files_tfidf(task, self.paths, top_k=len(self.paths)))
        except ValueError as exc:
            if 'empty vocabulary' not in str(exc):
                raise
            path_scores = dict.fromkeys(self.paths, 0.0)
        # Exact identifier matching avoids generic subword matches; qualified and
        # leaf names are both accepted. Ambiguous names intentionally map to all files.
        import re
        words = set(re.findall(r'[A-Za-z_][A-Za-z_0-9]*(?:\.[A-Za-z_][A-Za-z_0-9]*)*', task))
        words |= {part for word in tuple(words) for part in word.split('.')}
        ranked = []
        for path in self.paths:
            matched = sorted(name for name in self.symbols.get(path, ())
                             if len(name.rsplit('.', 1)[-1]) >= 3
                             and (name in words or name.rsplit('.', 1)[-1] in words))
            score = path_scores[path] + (1.0 if matched else 0.0)
            ranked.append({'path': path, 'score': score, 'symbols': matched})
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
        return {'base_commit': self.commit, 'base_tree': self.tree,
                'task_a_files': a, 'task_b_files': b, 'risk_score': risk,
                'score_kind': 'uncalibrated_jaccard_ranking_score',
                'prediction_seconds': time.perf_counter() - start,
                'index_seconds': self.index_seconds}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--commit', required=True, help='full pinned commit ID')
    parser.add_argument('--task-a', required=True)
    parser.add_argument('--task-b', required=True)
    parser.add_argument('--top-k', type=int, default=5)
    args = parser.parse_args()
    if args.top_k <= 0:
        parser.error('--top-k must be positive')
    index = PinnedIndex(args.repo, args.commit)
    print(json.dumps(index.predict_pair(args.task_a, args.task_b, args.top_k), sort_keys=True, indent=2))


if __name__ == '__main__':
    main()
