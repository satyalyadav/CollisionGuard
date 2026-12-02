import math
import unittest

from src.collisionguard.semantic_prestart_embedding import (
    MAX_TOKENS,
    OfflineSemanticEncoder,
    SemanticEmbeddingError,
    attention_mean_pool,
)


class FixtureEncoding:
    def __init__(self, ids):
        self.ids = ids
        self.attention_mask = [1] * len(ids)
        self.type_ids = [0] * len(ids)


class FixtureTokenizer:
    WORD_IDS = {"alpha": 11, "beta": 12, "gamma": 13}

    def enable_truncation(self, max_length):
        self.max_length = max_length

    def encode(self, text, add_special_tokens=True):
        ids = [self.WORD_IDS.get(word.casefold(), 20) for word in text.split()]
        if add_special_tokens:
            ids = [101, *ids, 102]
        if len(ids) > self.max_length:
            ids = ids[:self.max_length - 1] + [102]
        return FixtureEncoding(ids)


class FixtureInput:
    def __init__(self, name):
        self.name = name


class FixtureSession:
    def __init__(self):
        self.inputs_seen = []

    def get_inputs(self):
        return [FixtureInput(name) for name in (
            "input_ids", "attention_mask", "token_type_ids"
        )]

    def run(self, output_names, inputs):
        self.inputs_seen.append(inputs)
        vectors = []
        for token_id in inputs["input_ids"][0]:
            vector = [0.0] * 384
            vector[token_id] = 1.0
            vectors.append(vector)
        return [[vectors]]


def fixture_encoder():
    return OfflineSemanticEncoder(
        FixtureTokenizer(),
        FixtureSession(),
        array_factory=lambda values, _dtype: values,
    )


class SemanticPrestartEmbeddingTests(unittest.TestCase):
    def test_mean_pool_uses_only_active_attention_tokens(self):
        pooled = attention_mean_pool(
            ((1.0, 0.0), (99.0, 99.0), (0.0, 1.0)),
            (1, 0, 1),
        )
        self.assertEqual(pooled, (0.5, 0.5))

    def test_output_is_unit_normalized_and_pair_cosine_is_symmetric(self):
        encoder = fixture_encoder()
        alpha = encoder.encode("alpha")
        self.assertEqual(len(alpha), 384)
        self.assertAlmostEqual(math.sqrt(sum(value * value for value in alpha)), 1.0)

        forward = encoder.pair_features("alpha", "beta")["semantic_cosine"]
        reverse = encoder.pair_features("beta", "alpha")["semantic_cosine"]
        same = encoder.pair_features("alpha", "alpha")["semantic_cosine"]
        self.assertAlmostEqual(forward, reverse)
        self.assertGreaterEqual(forward, -1.0)
        self.assertLessEqual(forward, 1.0)
        self.assertAlmostEqual(same, 1.0)
        self.assertLess(forward, same)

    def test_fixed_token_limit_is_passed_to_tokenizer(self):
        encoder = fixture_encoder()
        self.assertEqual(encoder.tokenizer.max_length, MAX_TOKENS)
        embedding = encoder.encode(" ".join(["alpha"] * (MAX_TOKENS + 20)))
        self.assertEqual(len(embedding), 384)
        captured = encoder.session.inputs_seen[-1]["input_ids"][0]
        self.assertEqual(len(captured), MAX_TOKENS)

    def test_rejects_oversized_text_and_malformed_model_outputs(self):
        encoder = fixture_encoder()
        with self.assertRaises(SemanticEmbeddingError):
            encoder.encode("x" * 20_001)

        class BadSession(FixtureSession):
            def run(self, _output_names, _inputs):
                return [[[1.0, 2.0]]]

        with self.assertRaises(SemanticEmbeddingError):
            OfflineSemanticEncoder(
                FixtureTokenizer(),
                BadSession(),
                array_factory=lambda values, _dtype: values,
            ).encode("alpha")

    def test_rejects_missing_attention_mask(self):
        class IncompleteSession(FixtureSession):
            def get_inputs(self):
                return [FixtureInput("input_ids")]

        with self.assertRaises(SemanticEmbeddingError):
            OfflineSemanticEncoder(
                FixtureTokenizer(),
                IncompleteSession(),
                array_factory=lambda values, _dtype: values,
            )


if __name__ == "__main__":
    unittest.main()
