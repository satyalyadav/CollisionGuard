"""Pair-level adapter for the development-only pinned hybrid predictor.

Create one adapter per repository commit and reuse it for all its task pairs.
Outcome records are intentionally not accepted as prediction inputs. Defaults
preserve the original scores (per-query TF-IDF, Python exact symbols only); the
cached scorer and multi-language/token matching are explicit opt-ins.
"""
from pathlib import Path

try:
    from .hybrid_file_predictor import PinnedIndex
except ImportError:
    from hybrid_file_predictor import PinnedIndex


class HybridPairAdapter:
    """Expose one uncalibrated risk score and separate timings per pair."""

    def __init__(
        self,
        repo: Path,
        commit: str,
        *,
        top_k: int = 5,
        multi_lang: bool = False,
        enable_token_symbols: bool = False,
        scorer: str = 'legacy',
    ):
        if type(top_k) is not int or top_k <= 0:
            raise ValueError('top_k must be a positive integer')
        self._index = PinnedIndex(
            repo,
            commit,
            multi_lang=multi_lang,
            enable_token_symbols=enable_token_symbols,
            scorer=scorer,
        )
        self.top_k = top_k

    @property
    def index_seconds(self) -> float:
        """One-time index construction time, shared across calls."""
        return self._index.index_seconds

    def predict(self, *, task_a: str, task_b: str) -> dict:
        """Predict using only two pre-execution task descriptions.

        The caller must verify both the descriptions and pinned commit were
        available before execution. Timings vary; scores and rankings do not.
        """
        if not isinstance(task_a, str) or not isinstance(task_b, str):
            raise TypeError('task descriptions must be strings')
        result = self._index.predict_pair(task_a, task_b, top_k=self.top_k)
        return {
            'risk_score': result['risk_score'],
            'score_kind': result['score_kind'],
            'prediction_seconds': result['prediction_seconds'],
            'index_seconds': result['index_seconds'],
            'base_commit': result['base_commit'],
            'base_tree': result['base_tree'],
            'top_k': self.top_k,
            'task_a_files': result['task_a_files'],
            'task_b_files': result['task_b_files'],
        }
