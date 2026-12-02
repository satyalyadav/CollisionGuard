"""Tests for cached TF-IDF, multi-language symbol extraction, and benchmarking."""
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from scripts import benchmark_hybrid_predictor as bench
from scripts.hybrid_file_predictor import (
    PinnedIndex,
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

    def test_multilang_and_tokenized_symbol_matching(self):
        idx = PinnedIndex(self.repo, self.commit, multi_lang=True, enable_token_symbols=True)

        # snake_case split match with zero path overlap ('settings.py' vs 'parse config')
        py_top = idx.rank("Fix parse config validation")[0]
        self.assertEqual(py_top["path"], "src/settings.py")
        self.assertIn("parse_config", py_top["symbols"])
        self.assertAlmostEqual(py_top["score"], 0.5, places=6)

        # camelCase Go exact+ TS tokenized match
        go_top = idx.rank("Update NewWriterEmitter output")[0]
        self.assertEqual(go_top["path"], "src/audit.go")
        self.assertGreaterEqual(go_top["score"], 1.0)

        ts_top = idx.rank("Update transform style attributes handling")[0]
        self.assertEqual(ts_top["path"], "src/mail.ts")
        self.assertIn("transformStyleAttributes", ts_top["symbols"])
        self.assertAlmostEqual(ts_top["score"], 0.5, places=6)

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

    def test_benchmark_script_runs_and_writes_json(self):
        with tempfile.TemporaryDirectory() as out_dir:
            out_json = Path(out_dir) / "bench.json"
            bench.main(["--repeats", "1", "--json", str(out_json)])
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertIn("collisionguard_speed_benchmark", payload)
            self.assertIn("multilang_ablation_smoke", payload)
            self.assertGreater(payload["collisionguard_speed_benchmark"]["query_speedup_vs_uncached"], 1.0)

            empty_eval = bench.evaluate_parallact_clones(Path(out_dir))
            self.assertEqual(empty_eval["scored_pairs"], 0)
            self.assertEqual(len(empty_eval["skipped"]), 12)


if __name__ == "__main__":
    unittest.main()
