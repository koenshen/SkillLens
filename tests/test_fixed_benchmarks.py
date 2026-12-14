"""Offline checks for the fixed QA and SQL benchmark paths."""
import asyncio
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from skilllens import searchqa
from skilllens.benchmarks import bird


class FixedBenchmarksTest(unittest.TestCase):
    def test_sql_extraction_and_execution(self):
        with TemporaryDirectory() as tmp:
            db = Path(tmp) / "sample.sqlite"
            with closing(sqlite3.connect(db)) as conn:
                conn.executescript("CREATE TABLE t(s TEXT); INSERT INTO t VALUES ('New York'),('New York'),('Rome');")
            gold = "SELECT s FROM t"
            def grade(response, timeout=30):
                return bird.score_response(response, gold, db, timeout)
            sql = "SELECT DISTINCT s FROM t ORDER BY s DESC;"
            self.assertEqual(grade(f"reasoning\n```sqlite\n{sql}\n```")["ex"], 1)
            self.assertEqual(bird.extract_sql("text\nWITH x AS (SELECT 'a'';b') SELECT * FROM x; extra"),
                             "WITH x AS (SELECT 'a'';b') SELECT * FROM x;")
            self.assertEqual(grade("SELECT lower(s) FROM t")["ex"], 0)
            self.assertEqual(grade("SELECT missing FROM t")["exec_status"], "error")
            self.assertEqual(grade("DELETE FROM t")["exec_status"], "error")
            metadata = bird.score_response("SELECT name FROM pragma_table_info('t')", "SELECT 's'", db)
            self.assertEqual(metadata["ex"], 1)
            self.assertEqual(grade("PRAGMA query_only=OFF")["exec_status"], "error")
            attach = Path(tmp) / "other.sqlite"
            self.assertEqual(grade(f"ATTACH DATABASE '{attach}' AS other")["exec_status"], "error")
            self.assertFalse(attach.exists())
            endless = "WITH RECURSIVE x(n) AS (VALUES(0) UNION ALL SELECT n+1 FROM x) SELECT sum(n) FROM x"
            self.assertEqual(grade(endless, timeout=0.001)["exec_status"], "timeout")
            self.assertEqual(grade("")["ex"], 0)
            self.assertEqual(grade(gold)["ex"], 1)

    def test_sampling_uses_a_local_seed_and_preserves_order(self):
        for bench, splits in searchqa.FIXED_SPLITS.items():
            items = [{"id": str(i)} for i in range(splits["train"][0])]
            full, plan = searchqa.sample_train_items(items, 1.0, 42)
            self.assertIs(full, items)
            self.assertIsNone(plan)
            half, plan = searchqa.sample_train_items(items, 0.5, 42)
            self.assertEqual((half, plan), searchqa.sample_train_items(items, 0.5, 42))
            self.assertNotEqual(half, searchqa.sample_train_items(items, 0.5, 43)[0])
            indices = [int(t["id"]) for t in half]
            self.assertEqual(indices, sorted(set(indices)))
            self.assertEqual(len(indices), len(items) // 2, bench)
            self.assertCountEqual(plan["selected_ids"] + plan["skipped_ids"], [t["id"] for t in items])

    def test_invalid_ratio_rejected_before_loading(self):
        for value in ("0", "nan", "1.1"):
            with patch.object(searchqa, "load_splits") as load:
                with self.assertRaises(SystemExit):
                    searchqa.main(["--train-keep-ratio", value])
                load.assert_not_called()

    def test_benchmark_reaches_train_extraction_and_both_eval_splits(self):
        for bench, sampled in ((b, flag) for b in searchqa.FIXED_SPLITS for flag in (False, True)):
            with self.subTest(bench=bench, sampled=sampled), TemporaryDirectory() as tmp:
                root = Path(tmp)
                split_data = {s: [{"id": s+"1", "question": "Question?", "context": "known",
                                   "answers": ["x", "right"], "db_id": "sample", "SQL": "SELECT 'A'",
                                   "prompt": f"Schema {s}\n" + "p"*6300 + "\nWrite SQL."}]
                              for s in ("train", "val", "test")}
                split_data["train"] = [dict(split_data["train"][0], id=f"train{i}") for i in range(4)]
                expected = ["train2", "train3"] if sampled else [f"train{i}" for i in range(4)]
                db = bird.database_path(root, "sample")
                db.parent.mkdir()
                with closing(sqlite3.connect(db)) as conn:
                    conn.execute("CREATE TABLE tiny(i)")
                out = root / "output"
                calls = []
                class Client:
                    async def chat_with_usage(self, messages):
                        calls.append(messages)
                        return ("SELECT 'A'" if bench == "bird" else "<answer>right</answer>"), {"tokens_in": 3}

                async def extract(args, **kwargs):
                    self.assertIn(f"input.benchmark={bench}", args.set)
                    trajectories = json.loads(Path(args.input).read_text())["trajectories"]
                    self.assertEqual([t["id"] for t in trajectories], expected)
                    for trajectory in trajectories:
                        self.assertEqual((trajectory["benchmark"], trajectory["reward"]), (bench, 1))
                        if bench == "bird":
                            self.assertIn("EX=1", trajectory["steps"][1]["observation"])
                    result = Path(args.output) / bench / "test-model" / "skill_set.json"
                    result.parent.mkdir(parents=True)
                    result.write_text(json.dumps({"skills": [{"name": "example", "body": "frozen guidance"}]}))

                with (patch.object(searchqa, "load_splits", return_value=split_data),
                      patch("skilllens.client.openai_client.LLMClient", return_value=Client()),
                      patch("skilllens.cli.extract._run_extract", side_effect=extract)):
                    extra = ["--train-keep-ratio", "0.5", "--train-seed", "43"] if sampled else []
                    searchqa.main(["--benchmark", bench, "--db-root", str(root), "--output", str(out), *extra])
                self.assertEqual(len(calls), len(expected) + 2)
                manifest = out / "train_sampling.json"
                self.assertEqual(manifest.exists(), sampled)
                if sampled:
                    sampling = json.loads(manifest.read_text())
                    self.assertEqual((sampling["train_seed"], sampling["selected_ids"]), (43, expected))
                for s in ("train", "val", "test"):
                    rows = list(map(json.loads, (out / s / "results.jsonl").read_text().splitlines()))
                    self.assertEqual([r["id"] for r in rows], expected if s == "train" else [s + "1"])
                    self.assertTrue(all(row["ex" if bench == "bird" else "em"] == 1 for row in rows))
                phases = ["train"] * len(expected) + ["val", "test"]
                for phase, messages in zip(phases, calls, strict=True):
                    if bench == "bird":
                        self.assertEqual(messages[1]["content"], split_data[phase][0]["prompt"])
                        self.assertNotIn(split_data[phase][0]["SQL"], str(messages))
                    self.assertEqual("frozen guidance" in messages[0]["content"], phase != "train")

    def test_bird_reports_client_errors_separately_from_bad_sql(self):
        class Client:
            async def chat_with_usage(self, messages):
                if messages[1]["content"] == "fail": raise RuntimeError("gateway unavailable")
                return "SELECT (", {}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            db = bird.database_path(root, "sample")
            db.parent.mkdir()
            with closing(sqlite3.connect(db)) as conn:
                conn.execute("CREATE TABLE t(i)")
            items = [dict(id=msg,prompt=msg,db_id="sample",SQL="SELECT 1") for msg in ("fail","invalid sql")]
            asyncio.run(searchqa.evaluate(Client(),items,"",1,root/"out",benchmark="bird",db_root=root))
            summary=json.loads((root/"out/eval_summary.json").read_text())
            self.assertEqual(summary,{"n":2,"errors":1,"ex":0.0,"sql_errors":1})


if __name__ == "__main__":
    unittest.main()
