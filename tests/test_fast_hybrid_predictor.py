"""Tests for cached TF-IDF, multi-language symbol extraction, and benchmarking."""
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from scripts import benchmark_hybrid_predictor as bench
from scripts.file_predictor import predict_files_tfidf
from scripts.hybrid_file_predictor import (
    MAX_BLOB,
    MAX_GIT_OUTPUT_BYTES,
    PinnedIndex,
    _batch_chunks,
    extract_go_symbols,
    extract_js_ts_symbols,
    extract_symbols_for_path,
)
from scripts.hybrid_predictor_adapter import HybridPairAdapter


class FastHybridExtractorTests(unittest.TestCase):
    def test_extract_go_symbols(self):
        go_src = (
            b"package audit\n"
            b"type MultiEmitter struct{}\n"
            b"type Emitter interface{}\n"
            b"func NewWriterEmitter() *MultiEmitter { return nil }\n"
            b"func (m *MultiEmitter) EmitEvent() error { return nil }\n"
        )
        syms = extract_go_symbols(go_src)
        self.assertEqual(syms, ("Emitter", "MultiEmitter", "MultiEmitter.EmitEvent", "NewWriterEmitter"))
        self.assertEqual(extract_go_symbols(b"\xff"), ())

    def test_extract_go_ignores_comments_and_literals_and_accepts_aliases(self):
        go_src = (
            b"package audit\n"
            b"// func commentedOut() {}\n"
            b"/* type Hidden struct{} */\n"
            b"var example = \"func quotedOut() {}\"\n"
            b"var raw = `type RawHidden struct{}`\n"
            b"type Alias = string\n"
            b"type Generic[T any] struct{}\n"
            b"func (g *Generic[T]) Value() T { var zero T; return zero }\n"
        )
        self.assertEqual(
            extract_go_symbols(go_src),
            ("Alias", "Generic", "Generic.Value"),
        )

    def test_extract_js_ts_symbols(self):
        ts_src = (
            b"export interface StyleRule { key: string }\n"
            b"export type HeightMode = 'auto' | 'fixed';\n"
            b"export class StylePipeline {}\n"
            b"export async function transformStyleAttributes(el: any) {}\n"
            b"export const sanitizeInlineStyle = (raw: string) => raw;\n"
        )
        syms = extract_js_ts_symbols(ts_src)
        self.assertEqual(
            syms,
            ("HeightMode", "StylePipeline", "StyleRule", "sanitizeInlineStyle", "transformStyleAttributes"),
        )
        self.assertEqual(extract_symbols_for_path("readme.md", ts_src), ())

    def test_extract_js_ts_generics_typed_arrows_and_literal_decoys(self):
        ts_src = (
            b"export function genericFunction<T>(value: T): T { return value; }\n"
            b"export const identity = <T,>(value: T): T => value;\n"
            b"export const typedHandler: Handler = (raw) => raw;\n"
            b"export const asyncHandler = async <T>(value: T) => value;\n"
            b"// export function commentedOut() {}\n"
            b"const text = 'export function quotedOut() {}';\n"
        )
        self.assertEqual(
            extract_js_ts_symbols(ts_src),
            ("asyncHandler", "genericFunction", "identity", "typedHandler"),
        )


class FastHybridIndexTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo = Path(self.tmp.name)
        self.git("init", "-q")
        (self.repo / "src").mkdir()
        (self.repo / "src" / "settings.py").write_text(
            "def parse_config():\n    pass\n\ndef go():\n    pass\n",
            encoding="utf-8",
        )
        (self.repo / "src" / "audit.go").write_text(
            "package src\nfunc NewWriterEmitter() {}\n",
            encoding="utf-8",
        )
        (self.repo / "src" / "mail.ts").write_text(
            "export function transformStyleAttributes() {}\n",
            encoding="utf-8",
        )
        (self.repo / "src" / "decoy.py").write_text("def unrelated():\n    pass\n", encoding="utf-8")
        self.git("add", ".")
        self.git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "base")
        self.commit = self.git("rev-parse", "HEAD")

    def git(self, *args):
        return subprocess.run(
            ["git", "-C", str(self.repo), *args],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        ).stdout.decode("utf-8").strip()

    def test_defaults_preserve_legacy_scoring_and_python_only_symbols(self):
        index = PinnedIndex(self.repo, self.commit)
        self.assertEqual(index.scorer, "legacy")
        self.assertFalse(index.multi_lang)
        self.assertFalse(index.enable_token_symbols)

        task = "Update parse_config"
        expected = dict(predict_files_tfidf(task, index.paths, top_k=len(index.paths)))
        rows = {row["path"]: row for row in index.rank(task, top_k=len(index.paths))}
        self.assertAlmostEqual(rows["src/settings.py"]["score"], expected["src/settings.py"] + 1.0, places=12)
        self.assertEqual(rows["src/settings.py"]["symbols"], ["parse_config"])
        self.assertEqual(rows["src/audit.go"]["symbols"], [])

        adapter = HybridPairAdapter(self.repo, self.commit, top_k=2)
        result = adapter.predict(task_a=task, task_b=task)
        self.assertEqual(result["risk_score"], 1.0)
        self.assertEqual(result["task_a_files"][0]["path"], "src/settings.py")

    def test_cached_scorer_is_opt_in_and_legacy_scores_are_exact(self):
        cached = PinnedIndex(self.repo, self.commit, scorer="cached")
        self.assertEqual(cached.scorer, "cached")
        task = "Update settings parse_config"
        legacy = PinnedIndex(self.repo, self.commit)
        legacy_rows = {row["path"]: row["score"] for row in legacy.rank(task, top_k=len(legacy.paths))}
        cached_rows = {row["path"]: row["score"] for row in cached.rank(task, top_k=len(cached.paths))}
        expected = dict(predict_files_tfidf(task, legacy.paths, top_k=len(legacy.paths)))
        self.assertAlmostEqual(legacy_rows["src/settings.py"], expected["src/settings.py"] + 1.0, places=12)
        # The fast mode deliberately uses a file-only corpus and is versioned,
        # not a silent replacement for legacy scores.
        self.assertNotEqual(cached_rows["src/settings.py"], legacy_rows["src/settings.py"])
        self.assertEqual(cached.rank(task, 0), [])
        with self.assertRaises(ValueError):
            PinnedIndex(self.repo, self.commit, scorer="unknown")

    def test_multilang_and_tokenized_symbol_matching(self):
        idx = PinnedIndex(
            self.repo,
            self.commit,
            multi_lang=True,
            enable_token_symbols=True,
            scorer="cached",
        )

        # snake_case split match with zero path overlap ('settings.py' vs 'parse config')
        py_top = idx.rank("Fix parse config validation")[0]
        self.assertEqual(py_top["path"], "src/settings.py")
        self.assertIn("parse_config", py_top["symbols"])
        self.assertAlmostEqual(py_top["score"], 0.5, places=6)

        # camelCase task text must be split before token matching; the wrapper
        # name is not itself a declared symbol, so this is a token-only hit.
        ts_top = idx.rank("Update transformStyleAttributesConfig handling")[0]
        self.assertEqual(ts_top["path"], "src/mail.ts")
        self.assertIn("transformStyleAttributes", ts_top["symbols"])
        self.assertAlmostEqual(ts_top["score"], 0.5, places=6)

        # camelCase Go exact+ TS tokenized match
        go_top = idx.rank("Update NewWriterEmitter output")[0]
        self.assertEqual(go_top["path"], "src/audit.go")
        self.assertGreaterEqual(go_top["score"], 1.0)

        no_hit = idx.rank("Let us go parse something generic")
        settings_row = next(r for r in no_hit if r["path"] == "src/settings.py")
        self.assertEqual(settings_row["symbols"], [])

    def test_ablation_flags_disable_multilang_and_token_matching(self):
        adapter_py_exact = HybridPairAdapter(
            self.repo,
            self.commit,
            top_k=4,
            multi_lang=False,
            enable_token_symbols=False,
        )
        res = adapter_py_exact.predict(
            task_a="Update transform style attributes",
            task_b="Fix parse config",
        )
        self.assertEqual(res["task_a_files"][0]["symbols"], [])
        self.assertEqual(res["task_b_files"][0]["symbols"], [])

    def test_large_multi_language_batches_are_split_under_the_cap(self):
        oids = [f"{number:040x}" for number in range(40)]
        size_by_oid = {oid: MAX_BLOB for oid in oids}
        chunks = list(_batch_chunks(oids, size_by_oid))
        self.assertGreater(len(chunks), 1)
        self.assertEqual([oid for chunk in chunks for oid in chunk], oids)
        for chunk in chunks:
            estimated = sum(len(f"{oid} blob {MAX_BLOB}\n".encode("ascii")) + MAX_BLOB + 1 for oid in chunk)
            self.assertLessEqual(estimated, MAX_GIT_OUTPUT_BYTES)

    def test_multilang_index_splits_oversized_batches(self):
        from unittest import mock

        oid_a, oid_b = "a" * 40, "b" * 40
        blobs = {
            oid_a: b"package a\nfunc Alpha() {}\n",
            oid_b: b"package b\nfunc Beta() {}\n",
        }
        entries = {
            "a.go": {"type": "blob", "mode": "100644", "oid": oid_a},
            "b.go": {"type": "blob", "mode": "100644", "oid": oid_b},
        }
        size_output = "".join(f"{oid} {len(blob)}\n" for oid, blob in blobs.items()).encode("ascii")
        batch_calls = []

        def fake_git(repo, args, data=None):
            if args[1].startswith("--batch-check"):
                return size_output
            ids = data.decode("ascii").split()
            batch_calls.append(ids)
            return b"".join(
                f"{oid} blob {len(blobs[oid])}\n".encode("ascii") + blobs[oid] + b"\n"
                for oid in ids
            )

        with mock.patch(
            "scripts.hybrid_file_predictor._resolve_pin",
            return_value=(self.repo, "a" * 40, b"", entries),
        ), mock.patch("scripts.hybrid_file_predictor._git", side_effect=fake_git), mock.patch(
            "scripts.hybrid_file_predictor.MAX_GIT_OUTPUT_BYTES", 80
        ):
            index = PinnedIndex(self.repo, "a" * 40, multi_lang=True)

        self.assertGreaterEqual(len(batch_calls), 2)
        self.assertEqual(index.symbols["a.go"], ("Alpha",))
        self.assertEqual(index.symbols["b.go"], ("Beta",))

    def test_benchmark_script_runs_and_writes_json(self):
        with tempfile.TemporaryDirectory() as out_dir:
            out_json = Path(out_dir) / "bench.json"
            bench.main(["--repeats", "1", "--json", str(out_json)])
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertIn("collisionguard_speed_benchmark", payload)
            self.assertIn("multilang_ablation_smoke", payload)
            self.assertNotIn("parallact_evaluation", payload)
            speed = payload["collisionguard_speed_benchmark"]
            self.assertEqual(speed["legacy_scorer"], "legacy")
            self.assertEqual(speed["cached_scorer"], "cached")
            self.assertGreater(speed["pair_queries"], 0)
            self.assertIn("/", speed["cached_vs_legacy_risk_matches"])


if __name__ == "__main__":
    unittest.main()
