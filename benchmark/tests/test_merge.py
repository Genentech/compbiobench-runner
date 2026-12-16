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
    def test_preserves_backslashes_in_questions_and_answers(self):
        question = r'Open C:\data\input.txt'
        answer = 'Use "\\alpha", then\t\\beta\nnext line'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "input.csv"
            with base.open("w", newline="") as f:
                csv.writer(f).writerows([["question_id", "question"], ["q1", question]])
            run = root / "runs" / "run1"
            result = run / "questions" / "q1" / "result.json"
            result.parent.mkdir(parents=True)
            (run / "run_metadata.json").write_text(json.dumps({
                "llm": "test", "model": "demo", "timestamp": "001",
            }))
            result.write_text(json.dumps({
                "question_id": "q1",
                "output": {"answer": answer},
                "execution": {"elapsed_time": 1},
                "cost": {"total_usd": 0},
                "usage": {"input_tokens": 3, "output_tokens": 4},
            }))

            for suffix, sep in [("csv", ","), ("tsv", "\t")]:
                with self.subTest(suffix=suffix), redirect_stdout(io.StringIO()):
                    output = root / f"merged.{suffix}"
                    cmd_merge(Namespace(input=str(base), runs_dir=str(run.parent), output=str(output)))
                    with output.open(newline="") as f:
                        row, = csv.DictReader(f, delimiter=sep)
                    self.assertEqual((row["question"], row["answer_test_demo_001"]), (question, answer))
