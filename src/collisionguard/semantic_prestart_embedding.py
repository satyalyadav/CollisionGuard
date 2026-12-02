"""Offline semantic cosine features for the pre-start experiment.

The model, tokenizer and CPU runtime are loaded from local files only. The
cohort-facing feature is one symmetric cosine value; archive localization
features remain owned by the existing experiment pipeline.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Callable, Iterable, Sequence


MODEL_REPO = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
ONNX_RELATIVE_PATH = "onnx/model_quint8_avx2.onnx"
TOKENIZER_RELATIVE_PATH = "tokenizer.json"
ONNX_SHA256 = "b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21"
TOKENIZER_SHA256 = "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037"
MAX_TEXT_CHARS = 20_000
MAX_TOKENS = 256
EMBEDDING_DIMENSION = 384


class SemanticEmbeddingError(ValueError):
    """Raised when text, model inputs, or model outputs violate the protocol."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _numpy_array(values, dtype):
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - depends on local runtime
        raise RuntimeError("NumPy is required by the local ONNX runtime") from exc
    return np.asarray(values, dtype=dtype)


def _as_list(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def attention_mean_pool(
    token_embeddings: Sequence[Sequence[float]],
    attention_mask: Sequence[int],
) -> tuple[float, ...]:
    """Mean-pool token vectors where the tokenizer attention mask is nonzero."""
    if len(token_embeddings) != len(attention_mask) or not attention_mask:
        raise SemanticEmbeddingError("token embeddings and attention mask do not align")
    dimension = len(token_embeddings[0])
    if dimension == 0 or any(len(vector) != dimension for vector in token_embeddings):
        raise SemanticEmbeddingError("token embeddings have an invalid shape")
    selected = [
        vector for vector, keep in zip(token_embeddings, attention_mask)
        if keep
    ]
    if not selected:
        raise SemanticEmbeddingError("attention mask contains no active tokens")
    count = len(selected)
    return tuple(
        sum(float(vector[index]) for vector in selected) / count
        for index in range(dimension)
    )


def unit_normalize(vector: Iterable[float]) -> tuple[float, ...]:
    """Return a finite unit-length tuple, rejecting a zero vector."""
    values = tuple(float(value) for value in vector)
    if not values or any(not math.isfinite(value) for value in values):
        raise SemanticEmbeddingError("embedding must contain finite values")
    norm = math.sqrt(sum(value * value for value in values))
    if norm == 0.0:
        raise SemanticEmbeddingError("embedding has zero length")
    return tuple(value / norm for value in values)


class OfflineSemanticEncoder:
    """Encode text with fixed truncation, masked mean pooling and L2 norm."""

    def __init__(
        self,
        tokenizer,
        session,
        *,
        array_factory: Callable = _numpy_array,
    ):
        self.tokenizer = tokenizer
        self.session = session
        self.array_factory = array_factory
        self.tokenizer.enable_truncation(max_length=MAX_TOKENS)
        self.input_names = {item.name for item in self.session.get_inputs()}
        required = {"input_ids", "attention_mask"}
        if not required.issubset(self.input_names):
            raise SemanticEmbeddingError(
                "ONNX model must accept input_ids and attention_mask"
            )
        unsupported = self.input_names - {
            "input_ids", "attention_mask", "token_type_ids"
        }
        if unsupported:
            raise SemanticEmbeddingError(
                "ONNX model has unsupported inputs: " + ", ".join(sorted(unsupported))
            )

    def encode(self, text: str) -> tuple[float, ...]:
        if not isinstance(text, str):
            raise SemanticEmbeddingError("task text must be a string")
        if len(text) > MAX_TEXT_CHARS:
            raise SemanticEmbeddingError(
                f"task text exceeds the {MAX_TEXT_CHARS}-character limit"
            )

        encoded = self.tokenizer.encode(text, add_special_tokens=True)
        input_ids = [int(value) for value in encoded.ids]
        attention_mask = [int(value) for value in encoded.attention_mask]
        token_type_ids = [int(value) for value in getattr(
            encoded, "type_ids", [0] * len(input_ids)
        )]
        if not input_ids or len(input_ids) > MAX_TOKENS:
            raise SemanticEmbeddingError("tokenizer did not apply fixed truncation")
        if not (len(input_ids) == len(attention_mask) == len(token_type_ids)):
            raise SemanticEmbeddingError("tokenizer outputs do not align")

        feed = {
            "input_ids": self.array_factory([input_ids], "int64"),
            "attention_mask": self.array_factory([attention_mask], "int64"),
        }
        if "token_type_ids" in self.input_names:
            feed["token_type_ids"] = self.array_factory(
                [token_type_ids], "int64"
            )

        outputs = self.session.run(None, feed)
        hidden_states = self._select_hidden_states(outputs)
        pooled = attention_mean_pool(hidden_states, attention_mask)
        embedding = unit_normalize(pooled)
        if len(embedding) != EMBEDDING_DIMENSION:
            raise SemanticEmbeddingError(
                f"model returned {len(embedding)} dimensions, expected "
                f"{EMBEDDING_DIMENSION}"
            )
        return embedding

    @staticmethod
    def _select_hidden_states(outputs):
        """Find the [batch, sequence, hidden] output without naming assumptions."""
        for output in outputs:
            values = _as_list(output)
            if not isinstance(values, (list, tuple)) or len(values) != 1:
                continue
            sequence = values[0]
            if not isinstance(sequence, (list, tuple)) or not sequence:
                continue
            if not isinstance(sequence[0], (list, tuple)):
                continue
            if len(sequence[0]) != EMBEDDING_DIMENSION:
                continue
            return sequence
        raise SemanticEmbeddingError(
            "ONNX model returned no [1, sequence, 384] token embeddings"
        )

    def pair_features(self, task_a: str, task_b: str) -> dict[str, float]:
        """Return the fixed symmetric semantic cosine feature for a pair."""
        first = self.encode(task_a)
        second = self.encode(task_b)
        cosine = sum(a * b for a, b in zip(first, second))
        return {"semantic_cosine": max(-1.0, min(1.0, float(cosine)))}


def load_offline_encoder(model_directory: str | Path) -> OfflineSemanticEncoder:
    """Load only the pinned files from disk; never contact the model hub."""
    directory = Path(model_directory)
    model_path = directory / ONNX_RELATIVE_PATH
    tokenizer_path = directory / TOKENIZER_RELATIVE_PATH
    for path, expected in (
        (model_path, ONNX_SHA256),
        (tokenizer_path, TOKENIZER_SHA256),
    ):
        if path.is_symlink() or not path.is_file():
            raise FileNotFoundError(f"required local model file is missing: {path}")
        actual = _sha256(path)
        if actual != expected:
            raise SemanticEmbeddingError(
                f"SHA-256 mismatch for {path.name}: expected {expected}, got {actual}"
            )

    try:
        import onnxruntime as ort
        import numpy as np
        from tokenizers import Tokenizer
    except ImportError as exc:  # pragma: no cover - depends on local runtime
        raise RuntimeError(
            "offline embedding requires local onnxruntime, tokenizers, and NumPy; "
            "this loader does not install packages or download files"
        ) from exc

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session = ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    if "CPUExecutionProvider" not in session.get_providers():
        raise RuntimeError("local ONNX runtime did not enable CPUExecutionProvider")
    return OfflineSemanticEncoder(
        tokenizer,
        session,
        array_factory=lambda values, dtype: np.asarray(values, dtype=dtype),
    )
