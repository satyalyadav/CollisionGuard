"""Reproducible synthetic smoke comparison; these fixtures are not accuracy data."""
import json
import subprocess
import tempfile
import time
from pathlib import Path

from sklearn.metrics import average_precision_score, roc_auc_score

from file_predictor import predict_files_tfidf
from hybrid_file_predictor import PinnedIndex
from run_controlled_predictions import _strip_paths


def main():
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp)
        def git(*args):
            return subprocess.run(['git', '-C', tmp, *args], check=True,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE).stdout.decode().strip()
        git('init', '-q')
        (repo / 'engine.py').write_text('def accelerate(): pass\n')
        (repo / 'network.py').write_text('def reconnect(): pass\n')
        (repo / 'storage.py').write_text('def compact(): pass\n')
        for n in range(12):
            (repo / f'other{n:02}.py').write_text(f'def other{n:02}(): pass\n')
        git('add', '.')
        git('-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid', 'commit', '-qm', 'fixture')
        index = PinnedIndex(repo, git('rev-parse', 'HEAD'))
        # Paths and outcomes below are invented fixture annotations, never features.
        pairs = [
            ('Fix accelerate in engine.py', 'Improve accelerate in engine.py', 'engine.py', 'engine.py', 1),
            ('Fix reconnect in network.py', 'Improve reconnect in network.py', 'network.py', 'network.py', 1),
            ('Fix accelerate in engine.py', 'Improve compact in storage.py', 'engine.py', 'storage.py', 0),
            ('Fix reconnect in network.py', 'Improve compact in storage.py', 'network.py', 'storage.py', 0),
        ]
        output = {'fixture_pairs': len(pairs), 'index_seconds': index.index_seconds, 'results': {}}
        for stripped in (False, True):
            for method in ('path', 'hybrid'):
                labels, scores, times = [], [], []
                recalls = {5: [], 10: []}
                function_hits = []
                for a, b, target_a, target_b, label in pairs:
                    if stripped:
                        a, b = _strip_paths(a), _strip_paths(b)
                    start = time.perf_counter()
                    if method == 'path':
                        ra = [{'path': p, 'score': s} for p, s in predict_files_tfidf(a, index.paths, 10)]
                        rb = [{'path': p, 'score': s} for p, s in predict_files_tfidf(b, index.paths, 10)]
                    else:
                        ra, rb = index.rank(a, 10), index.rank(b, 10)
                    elapsed = time.perf_counter() - start
                    # Match the historical evaluator's unfiltered top-five Jaccard for path;
                    # hybrid excludes zero-evidence entries, as in predict_pair.
                    left = {r['path'] for r in ra[:5] if method == 'path' or r['score'] > 0}
                    right = {r['path'] for r in rb[:5] if method == 'path' or r['score'] > 0}
                    scores.append(len(left & right) / len(left | right) if left | right else 0)
                    labels.append(label)
                    times.append(elapsed)
                    for k in recalls:
                        recalls[k].extend([target_a in [r['path'] for r in ra[:k]], target_b in [r['path'] for r in rb[:k]]])
                    if method == 'hybrid':
                        for text, rows in ((a, ra), (b, rb)):
                            expected = next(name for name in ('accelerate', 'reconnect', 'compact') if name in text)
                            function_hits.append(any(expected in r['symbols'] for r in rows[:5]))
                result = {'recall_at_5': sum(recalls[5])/len(recalls[5]),
                          'recall_at_10': sum(recalls[10])/len(recalls[10]),
                          'average_precision': average_precision_score(labels, scores),
                          'roc_auc': roc_auc_score(labels, scores),
                          'mean_prediction_seconds': sum(times)/len(times)}
                if function_hits:
                    result['function_recall_at_5'] = sum(function_hits)/len(function_hits)
                output['results'][f'{method}_'+('stripped' if stripped else 'raw')] = result
        print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
