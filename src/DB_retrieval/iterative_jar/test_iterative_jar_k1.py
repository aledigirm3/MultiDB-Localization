"""Offline checks for seed selection, benchmark adaptation and result serialization."""

import argparse
import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

SOURCE = Path(__file__).resolve().with_name("iterative_jar_k1.py")
SPEC = importlib.util.spec_from_file_location("iterative_jar_k1", SOURCE)
jar = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(jar)


class PromptTests(unittest.TestCase):
    def test_prompt_matches_original_checkpoint_fingerprint(self):
        # Fingerprint recorded from upstream decomp.py before removing the clone.
        self.assertEqual(jar.fingerprint(jar.COTD_FEW_SHOT),
                         "921ee818137a435729b51a9df7c5efa5372444c0ac3beed66ba02ae082b387c8")


class SeedTests(unittest.TestCase):
    def test_coverage_can_change_coarse_winner(self):
        winner, scores = jar.select_seed(
            np.array([0.9, 0.8]), np.array([[0.8, 0.7], [0.1, 0.7]]), [7, 9])
        self.assertEqual(winner, 9)
        self.assertAlmostEqual(scores["utility"], 6.0, places=6)

    def test_negative_fine_scores_are_clipped_like_upstream(self):
        winner, _ = jar.select_seed(np.array([0.0, 0.0]),
                                    np.array([[-0.8, 0.0], [0.7, 0.1]]), [0, 1])
        self.assertEqual(winner, 0)  # The paper's unclipped seed expression would choose 1.

    def test_seed_tie_keeps_first_candidate(self):
        winner, _ = jar.select_seed(np.array([0.5, 0.5]), np.array([[0.5, 0.5]]), [9, 4])
        self.assertEqual(winner, 9)

    def test_no_coverage_reduces_to_coarse(self):
        winner, _ = jar.select_seed(np.array([0.9, 0.1]), np.array([[0.0, 1.0]]), [4, 8], lambda_cov=0)
        self.assertEqual(winner, 4)

    def test_invalid_inputs(self):
        for coarse, fine, candidates in [([], [[]], []), ([np.nan], [[0.5]], [0]),
                                          ([1], [[0.5, 0.1]], [0])]:
            with self.assertRaises(ValueError):
                jar.select_seed(coarse, fine, candidates)

    def test_cutoff_is_applied_before_seed_reranking(self):
        tables = np.array([[1, 0], [0.8, 0.6], [0, 1]], dtype=np.float32)
        columns = np.array([[1, 0], [1, 0], [0, 1]], dtype=np.float32)
        query = np.array([1, 0], dtype=np.float32)
        concept = np.array([[0, 1]], dtype=np.float32)
        selected, candidates, _ = jar.rank_one(query, concept, tables, columns, [0, 1, 2, 3], 2, 10, 1)
        self.assertEqual(candidates, [0, 1])
        self.assertEqual(selected, 0)
        selected, _, _ = jar.rank_one(query, concept, tables, columns, [0, 1, 2, 3], 3, 10, 1)
        self.assertEqual(selected, 2)


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.questions = [{"question": "Which entry?", "db_id": "gold", "query": "SELECT value FROM a",
                           "sql": {"parsed": "Spider SQL AST must not become SQL text"}}]
        self.schema = [{"db_id": "gold", "table_names_original": ["a"],
                        "column_names_original": [[-1, "*"], [0, "value"]]},
                       {"db_id": "other", "table_names_original": ["b"],
                        "column_names_original": [[-1, "*"], [0, "value"]]}]
        jar.write_json(self.root / "dev.json", self.questions)
        jar.write_json(self.root / "dev_tables.json", self.schema)

    def tearDown(self):
        self.temp.cleanup()

    def test_local_format_preserves_physical_names_and_full_corpus(self):
        questions, tables = jar.load_benchmark(self.root)
        self.assertEqual(len(tables), 2)
        self.assertEqual(jar.table_text(tables[0]), "gold a value")
        self.assertEqual(jar.column_texts(tables[1]), ["b:value"])
        self.assertEqual(questions[0]["question"], "Which entry?")

    def test_duplicate_database_is_rejected(self):
        jar.write_json(self.root / "dev_tables.json", [self.schema[0], self.schema[0]])
        with self.assertRaises(ValueError):
            jar.load_benchmark(self.root)

    def test_decomposition_alignment_checked(self):
        path = self.root / "decomp.json"
        jar.write_json(path, {"questions_sha256": jar.fingerprint(["Which entry?"]),
                              "items": [{"question": "A different question", "concepts": ["entry"]}]})
        with self.assertRaises(ValueError):
            jar.load_decompositions(path, self.questions)
        jar.write_json(path, [["entry"]])
        with self.assertRaises(ValueError):
            jar.load_decompositions(path, self.questions)

    def test_decomposition_checkpoint_resumes_and_stays_aligned(self):
        questions = self.questions + [{"question": "Second question?", "db_id": "other"}]
        jar.write_json(self.root / "dev.json", questions)
        fake_llm = types.ModuleType("llm")
        calls = []

        def respond(messages, **kwargs):
            calls.append(messages)
            return "<sub_c>entry:value</sub_c>\n<FIN></FIN>"

        fake_llm.query_bedrock = respond
        args = argparse.Namespace(dataset_dir=self.root,
                                  output=self.root / "decomp.json", model="test-model", max_tokens=100,
                                  max_new=1)
        with patch.dict("sys.modules", {"llm": fake_llm}), patch("builtins.print"):
            jar.decompose(args)
            self.assertEqual(len(jar.read_json(args.output)["items"]), 1)
            jar.decompose(args)
        concepts, _ = jar.load_decompositions(args.output, questions)
        self.assertEqual(concepts, [["entry:value"], ["entry:value"]])
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][0]["content"],
                         jar.COTD_FEW_SHOT + "\nHuman: Question: Which entry?\n\nAssistant:")
        self.assertIn("Second question?", calls[1][0]["content"])
        self.assertNotIn("SELECT", calls[0][0]["content"])

    def test_invalid_decomposition_response_does_not_write_checkpoint(self):
        fake_llm = types.ModuleType("llm")
        fake_llm.query_bedrock = lambda *a, **k: "<sub_c>entry</sub_c>"  # No FIN.
        args = argparse.Namespace(dataset_dir=self.root,
                                  output=self.root / "decomp.json", model="test-model", max_tokens=100,
                                  max_new=1)
        with patch.dict("sys.modules", {"llm": fake_llm}):
            with self.assertRaises(ValueError):
                jar.decompose(args)
        self.assertFalse(args.output.exists())

    def test_decompose_cli_uses_embedded_prompt(self):
        fake_llm = types.ModuleType("llm")
        fake_llm.query_bedrock = lambda *a, **k: "<sub_c>entry:value</sub_c>\n<FIN></FIN>"
        output = self.root / "decomp.json"
        argv = [str(SOURCE), "decompose", "--dataset-dir", str(self.root),
                "--output", str(output), "--model", "test-model"]
        with patch("sys.argv", argv), patch.dict("sys.modules", {"llm": fake_llm}), \
                patch("builtins.print"):
            jar.main()
        concepts, metadata = jar.load_decompositions(output, self.questions)
        self.assertEqual(concepts, [["entry:value"]])
        self.assertEqual(metadata["prompt_sha256"], jar.fingerprint(jar.COTD_FEW_SHOT))

    def test_completed_decomposition_resolves_project_llm_from_another_directory(self):
        output = self.root / "completed.json"
        checkpoint = {
            "format_version": 1,
            "questions_sha256": jar.fingerprint([q["question"] for q in self.questions]),
            "prompt_sha256": jar.fingerprint(jar.COTD_FEW_SHOT),
            "provider": "bedrock", "model": "test-model", "temperature": 0.0,
            "max_tokens": 16000,
            "items": [{"question": "Which entry?", "concepts": ["entry:value"],
                       "response": "<sub_c>entry:value</sub_c>\n<FIN></FIN>"}],
        }
        jar.write_json(output, checkpoint)
        # Exercise the real src/llm.py import in a fresh process. A completed
        # checkpoint must never contact Bedrock or rewrite existing concepts.
        probe = """
import runpy
import sys
from pathlib import Path
from unittest.mock import patch
source = Path(sys.argv[1]).resolve()
sys.argv = sys.argv[1:]
with patch("botocore.session.get_session", side_effect=AssertionError("Unexpected API call")):
    runpy.run_path(str(source), run_name="__main__")
assert Path(sys.modules["llm"].__file__).resolve() == source.parents[2] / "llm.py"
"""
        result = subprocess.run(
            [sys.executable, "-c", probe, str(SOURCE), "decompose",
             "--dataset-dir", str(self.root), "--output", str(output), "--model", "test-model"],
            cwd=self.root, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(jar.read_json(output), checkpoint)

    def test_run_and_metrics_with_controlled_embeddings_and_no_api(self):
        class FakeEncoder:
            identity = {"model": "controlled-test-vectors"}
            device = "cpu"

            def __init__(self, *args):
                pass

            def encode(self, texts, _cache):
                vectors = {"gold a value": [0, 1], "other b value": [1, 0],
                           "a:value": [0, 1], "b:value": [1, 0],
                           "Which entry?": [1, 0], "entry": [1, 0]}
                return np.array([vectors[t] for t in texts], dtype=np.float32)

        decomp = self.root / "decomp.json"
        jar.write_json(decomp, {"questions_sha256": jar.fingerprint(["Which entry?"]),
                                "items": [{"question": "Which entry?", "concepts": ["entry"]}]})
        args = argparse.Namespace(dataset_dir=self.root, decompositions=decomp,
                                  output=self.root / "preds.json", cache_dir=self.root / "cache",
                                  limit=None, overwrite=False, device="cpu", batch_size=2,
                                  revision="main", candidate_count=20, lambda_cov=2.0, lambda_coarse=4.0)
        with patch.object(jar, "ContrieverEncoder", FakeEncoder), patch("builtins.print"):
            jar.run(args)
        result = jar.read_json(args.output)[0]
        metadata = jar.read_json(args.output.with_suffix(".metadata.json"))
        self.assertEqual(result["DB_result"], "other")  # Gold does not restrict retrieval.
        self.assertEqual(result["SQL"], self.questions[0]["query"])
        self.assertEqual(result["db_id"], "gold")
        self.assertEqual(result["question_id"], 0)
        self.assertEqual(metadata["db_accuracy"], 0)
        self.assertEqual(metadata["candidate_db_hit_rate"], 1)
        self.assertTrue(metadata["includes_single_table_queries"])
        with self.assertRaises(ValueError):
            jar.run(args)  # Existing results protected before model loading.


if __name__ == "__main__":
    unittest.main()
