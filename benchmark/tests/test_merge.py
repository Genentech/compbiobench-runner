import csv
import io
import json
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path

from benchmark.cli import cmd_merge


class MergeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run = self.root / "runs" / "run1"
        self.run.mkdir(parents=True)
        (self.run / "run_metadata.json").write_text(json.dumps({
            "llm": "test", "model": "demo", "timestamp": "001",
        }))

    def add_result(self, question_id, answer):
        result = self.run / "questions" / str(question_id) / "result.json"
        result.parent.mkdir(parents=True)
        result.write_text(json.dumps({
            "question_id": question_id,
            "output": {"answer": answer},
            "execution": {"elapsed_time": 1},
            "cost": {"total_usd": 0},
            "usage": {"input_tokens": 3, "output_tokens": 4},
        }))

    def merge(self, rows, suffix="csv"):
        base = self.root / "input.csv"
        with base.open("w", newline="") as f:
            csv.writer(f).writerows([["question_id", "question"], *rows])
        output = self.root / f"merged.{suffix}"
        with redirect_stdout(io.StringIO()):
            cmd_merge(Namespace(input=str(base), runs_dir=str(self.run.parent), output=str(output)))
        with output.open(newline="") as f:
            return list(csv.DictReader(f, delimiter="\t" if suffix == "tsv" else ","))

    def test_preserves_backslashes_in_questions_and_answers(self):
        question = r'Open C:\data\input.txt'
        answer = 'Use "\\alpha", then\t\\beta\nnext line'
        self.add_result("q1", answer)
        for suffix in ("csv", "tsv"):
            with self.subTest(suffix=suffix):
                row, = self.merge([["q1", question]], suffix)
                self.assertEqual((row["question"], row["answer_test_demo_001"]), (question, answer))

    def test_matches_result_ids_without_inferring_numbers_or_missing_values(self):
        self.add_result(1, "first")
        self.add_result("001", "second")
        self.add_result("NA", "third")
        rows = self.merge([["001", "NA"], ["1", "test"], ["NA", "NULL"]])
        self.assertEqual([r["question_id"] for r in rows], ["001", "1", "NA"])
        self.assertEqual([r["question"] for r in rows], ["NA", "test", "NULL"])
        self.assertEqual([r["answer_test_demo_001"] for r in rows], ["second", "first", "third"])
