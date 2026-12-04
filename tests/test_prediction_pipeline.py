"""Prediction data provenance, leakage checks and causal online evaluation."""
from contextlib import redirect_stdout
from dataclasses import asdict
import io
import json
from pathlib import Path
import tempfile
import unittest

from prediction.core import RequestFeatures, fit_predictor, load_predictor
from prediction.profiling import (extract_runs, split_dataset, split_by_plan, validate_rows, train_model,
    evaluate_predictor, group_ids, labeled_rows, write_jsonl, read_dataset)
from prediction.__main__ import main
from prediction.workload import freeze_workload


def row(request, group, output=20, prompt=100, **extra):
    return dict(schema_version=1, group_id=group, fake=False, status="ok",
        features=asdict(RequestFeatures(request, "ctx", prompt, 200, response_class="short", model_id="m")),
        actual_output_tokens=output, finish_reason="stop", **extra)


class PredictionPipelineTests(unittest.TestCase):
    def test_group_split_keeps_all_document_replays_together(self):
        rows = [row(f"{g}-{i}", g) for g in "abcdef" for i in range(3)]
        parts = split_dataset(rows, seed=4)
        self.assertEqual(parts, split_dataset(rows, seed=4))
        groups = [group_ids(part) for part in parts.values()]
        for i, left in enumerate(groups):
            for right in groups[i+1:]:
                self.assertFalse(left & right)
        self.assertEqual(sum(map(len, parts.values())), len(rows))
        for part in parts.values():
            self.assertEqual(part, [r for r in rows if r["group_id"] in group_ids(part)])
        with self.assertRaisesRegex(ValueError, "three independent"):
            split_dataset([row("a", "one"), row("b", "two")])

    def test_overlap_checks_cover_training_calibration_and_test(self):
        train = [row("tr", "train")]
        with self.assertRaisesRegex(ValueError, "leakage"):
            train_model(train, "linear", [row("ca", "train")])
        p = train_model(train, "linear", [row("ca", "cal")])
        for group in ("train", "cal"):
            with self.assertRaisesRegex(ValueError, "leakage"):
                evaluate_predictor([row("test", group)], p)
        _, result = evaluate_predictor([row("ok", "test")], p)
        self.assertEqual(result["n_scored"], 1)
        with self.assertRaisesRegex(ValueError, "provenance"):
            evaluate_predictor([row("test", "test")], fit_predictor("linear", train))

    def test_ema_replay_waits_for_request_completion(self):
        p = train_model([row("train", "train")], "ema", alpha=1.)
        rows = [row("a", "test", 100, prediction_order=0, observation_order=2),
                row("b", "test", 10, prediction_order=1, observation_order=5),
                row("c", "test", 100, prediction_order=3, observation_order=4)]
        records, summary = evaluate_predictor(rows, p)
        self.assertEqual([r["prediction"]["estimated_output_tokens"] for r in records], [20, 20, 100])
        self.assertEqual(summary["n_scored"], 3)
        self.assertEqual(p.state_version, 3)

    def test_calibration_ema_is_causal_and_does_not_train_on_calibration(self):
        cal = [row("a", "cal", 100, prediction_order=0, observation_order=2),
               row("b", "cal", 10, prediction_order=1, observation_order=5),
               row("c", "cal", 100, prediction_order=3, observation_order=4)]
        p = train_model([row("train", "train")], "ema", cal, coverage=.5, alpha=1.)
        # Residuals under causal replay are [80, -10, 0], not [80,-90,90].
        self.assertEqual(p.calibration["residual_margin_tokens"], 0)
        self.assertEqual(p.state_version, 0)
        self.assertEqual(p.predict(RequestFeatures("new", "ctx", 100, 200,
                         response_class="short", model_id="m")).estimated_output_tokens, 20)

    def test_unknown_failed_and_mismatched_outputs_are_not_zero_labels(self):
        unknown = row("unknown", "test")
        unknown.update(status="timeout", actual_output_tokens=None)
        mismatch = row("mismatch", "test", 199, prompt_count_matches=False)
        valid = row("valid", "test", 100)
        valid["finish_reason"] = "length"
        rows = [unknown, mismatch, valid]
        self.assertEqual(labeled_rows(rows), [valid])
        p = train_model([row("train", "train")], "ema", alpha=1.)
        records, summary = evaluate_predictor(rows, p)
        self.assertEqual(summary["n_scored"], 1)
        self.assertEqual(summary["n_unknown_or_excluded"], 2)
        self.assertEqual(p.state_version, 1)
        self.assertIsNone(records[0]["actual_output_tokens"])

    def test_model_mismatch_evaluation_is_rejected(self):
        p = train_model([row("train", "train")], "linear")
        other = row("test", "test")
        other["features"]["model_id"] = "different-weights"
        with self.assertRaisesRegex(ValueError, "model differs"):
            evaluate_predictor([other], p)

    def test_fake_rows_are_rejected(self):
        fake = row("fake", "fake")
        fake["fake"] = True
        with self.assertRaisesRegex(ValueError, "fake LLM"):
            train_model([fake], "linear")
        with self.assertRaisesRegex(ValueError, "fake LLM"):
            split_dataset([fake])
        p = train_model([row("train", "train")], "linear")
        with self.assertRaisesRegex(ValueError, "fake LLM"):
            evaluate_predictor([fake], p)

    def test_shadow_extraction_joins_unknown_labels_and_namespaces_replays(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for name in ("run1", "run2"):
                run = Path(folder)/name
                run.mkdir()
                (run/"config.json").write_text(json.dumps(dict(test=False, tasks=[
                    dict(task_id="task", doc_id="doc", doc="The same article.", dataset_id="set")])))
                features = asdict(RequestFeatures("req", "task", 100, 200, model_id="m"))
                other = dict(features, request_id="pending")
                records = [dict(event="prediction", t=0, task_id="task", doc_id="doc", features=features),
                           dict(event="prediction", t=.1, task_id="task", doc_id="doc", features=other),
                           dict(event="observation", t=1, request_id="req", status="ok",
                                actual_output_tokens=77, finish_reason="stop", prompt_count_matches=True)]
                write_jsonl(run/"predictions.jsonl", records)
                paths.append(run)
            rows = extract_runs(paths)
            self.assertEqual(len(rows), 4)
            self.assertEqual(len(group_ids(rows)), 1)
            self.assertEqual(len({r["features"]["request_id"] for r in rows}), 4)
            self.assertEqual(rows[0]["actual_output_tokens"], 77)
            self.assertEqual(rows[0]["feature_provenance"], "before_execution")
            self.assertEqual(rows[1]["status"], "unfinished")
            self.assertIsNone(rows[1]["actual_output_tokens"])
            with self.assertRaisesRegex(ValueError, "duplicate run"):
                extract_runs([paths[0], paths[0]])

    def test_legacy_extraction_keeps_returned_request_of_failed_task(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            task = dict(task_id="task", doc_id="doc", doc="Article", tool_calls=2,
                        step_tokens=192, final_tokens=192, response_class="short", profile="LS")
            (run/"config.json").write_text(json.dumps(dict(tasks=[task], model="/models/m")))
            events = [dict(event="llm_start", t=0, task_id="task", step=0),
                      dict(event="llm_end", t=1, task_id="task", step=0, prompt_tokens=123,
                           completion_tokens=30, finish_reason="stop"),
                      dict(event="llm_start", t=2, task_id="task", step=1),
                      dict(event="task_end", t=3, task_id="task", status="timeout")]
            write_jsonl(run/"events.jsonl", events)
            rows = extract_runs([run])
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["status"], "ok")
            self.assertEqual(rows[0]["features"]["prompt_tokens"], 123)
            self.assertEqual(rows[0]["features"]["model_id"], "m")
            self.assertEqual(rows[0]["features"]["context_class"], "long")
            self.assertEqual(rows[0]["feature_provenance"], "reconstructed_from_returned_usage")
            self.assertEqual(rows[1]["status"], "timeout")
            self.assertIsNone(rows[1]["features"])
            self.assertIsNone(rows[1]["actual_output_tokens"])
            predictor = train_model([row("train", "train")], "linear")
            _, summary = evaluate_predictor(rows, predictor)
            self.assertEqual(summary["by_profile"]["LS"]["n_requests"], 2)
            self.assertEqual(summary["by_profile"]["LS"]["n_scored"], 1)

    def test_original_context_metadata_survives_long_history_and_legacy_rows(self):
        old = row("old", "doc", prompt=3500)
        old["features"].pop("context_class", None)
        old["input_tier"] = "short"
        got = validate_rows([old])[0]
        self.assertEqual(got["features"]["context_class"], "short")
        self.assertEqual(RequestFeatures(**got["features"]).profile, "SS")
        unknown = row("unknown-context", "other", prompt=3500)
        self.assertEqual(RequestFeatures(**validate_rows([unknown])[0]["features"]).profile, "unknown")
        conflict = row("conflict", "bad")
        conflict.update(input_tier="near", profile="SS")
        with self.assertRaisesRegex(ValueError, "conflicting"):
            validate_rows([conflict])

    def test_profile_report_has_four_classes_including_empty_classes(self):
        predictor = train_model([row("train", "train")], "linear", grouping="baseline")
        tests = []
        for profile in ("SS", "SL", "LS", "LL"):
            item = row(profile, profile, 30)
            item["features"].update(context_class="short" if profile[0] == "S" else "long",
                                    response_class="short" if profile[1] == "S" else "long")
            tests.append(item)
        records, summary = evaluate_predictor(tests, predictor)
        self.assertEqual([r["profile"] for r in records], ["SS", "SL", "LS", "LL"])
        self.assertEqual({k: v["n_scored"] for k, v in summary["by_profile"].items()},
                         dict(SS=1, SL=1, LS=1, LL=1))
        _, only = evaluate_predictor(tests[:1], predictor)
        self.assertEqual(only["by_profile"]["LL"]["n_requests"], 0)
        self.assertIsNone(only["by_profile"]["LL"]["mae_tokens"])

    def test_input_tier_stratification_preserves_each_tier_and_document_groups(self):
        rows = [row(f"{tier}-{doc}-{step}", f"{tier}-{doc}", input_tier=tier)
                for tier in ("short", "near", "overload") for doc in range(10) for step in range(3)]
        parts = split_dataset(rows, stratify="input_tier", seed=7)
        self.assertEqual(parts, split_dataset(rows, stratify="input_tier", seed=7))
        for name, n in (("train", 6), ("calibration", 2), ("test", 2)):
            for tier in ("short", "near", "overload"):
                self.assertEqual(len(group_ids([r for r in parts[name] if r["input_tier"] == tier])), n)
        with self.assertRaisesRegex(ValueError, "requires metadata"):
            split_dataset([row(str(i), str(i)) for i in range(4)], stratify="input_tier")

    def test_workload_freezes_full_corpus_and_plan_reuses_the_split(self):
        source = Path(__file__).resolve().parents[1]/"task-generator/source/phase1-articles.toml"
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            root = Path(folder)
            out = root/"workload"
            main(["workload", str(source), "--out-dir", str(out), "--seed", "4"])
            plan = json.loads((out/"plan.json").read_text())
            self.assertEqual((plan["n_articles"], plan["n_tasks"], plan["n_requests"]), (30, 60, 180))
            self.assertEqual(plan["profile_counts"], dict(SS=10, SL=10, LS=20, LL=20))
            from agent import load_workload
            self.assertEqual(len(load_workload(out/"workload.jsonl")), 60)
            for name, n in (("train", 6), ("calibration", 2), ("test", 2)):
                self.assertEqual(plan["partitions"][name]["input_tier_counts"],
                                 dict(short=n, near=n, overload=n))
                self.assertEqual(len(load_workload(out/f"workload.{name}.jsonl")), n*3*2)
            rows = [row(doc["doc_id"], doc["group_id"], input_tier=doc["input_tier"])
                    for doc in plan["documents"]]
            data = root/"profiles.jsonl"
            write_jsonl(data, rows)
            parts = split_by_plan(rows, out/"plan.json")
            self.assertEqual({k: sorted(group_ids(v)) for k, v in parts.items()}, plan["groups"])
            split = root/"split"
            main(["split", str(data), "--plan", str(out/"plan.json"), "--out-dir", str(split)])
            self.assertEqual(len(read_dataset(split/"test.jsonl")), 6)
            again = freeze_workload(source, root/"again", seed=4)
            self.assertEqual(plan["plan_sha256"], again["plan_sha256"])
            with self.assertRaisesRegex(ValueError, "absent from frozen"):
                split_by_plan([row("new", "unseen")], out/"plan.json")
            (out/"source.toml").write_bytes((out/"source.toml").read_bytes()+b"\n")
            with self.assertRaisesRegex(ValueError, "snapshot checksum"):
                split_by_plan(rows, out/"plan.json")

    def test_workload_development_documents_are_training_only_and_capacity_checked(self):
        source = Path(__file__).resolve().parents[1]/"task-generator/source/phase1-articles.toml"
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            development = root/"pilot"
            development.mkdir()
            tasks = [dict(task_id=f"{doc}-short", doc_id=doc) for doc in ("S01", "N01", "O01")]
            (development/"config.json").write_text(json.dumps(dict(tasks=tasks)))
            plan = freeze_workload(source, root/"frozen", development_runs=[development])
            selected = [d for d in plan["documents"] if d["doc_id"] in ("S01", "N01", "O01")]
            self.assertEqual({d["partition"] for d in selected}, {"train"})
            self.assertEqual(len(plan["forced_train_group_ids"]), 3)
            tasks = [dict(task_id=f"S{i:02}-short", doc_id=f"S{i:02}") for i in range(1, 8)]
            (development/"config.json").write_text(json.dumps(dict(tasks=tasks)))
            with self.assertRaisesRegex(ValueError, "exceed training capacity"):
                freeze_workload(source, root/"overflow", development_runs=[development])
            self.assertFalse((root/"overflow").exists())

    def test_cli_grouping_flags_and_profile_csv(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            root = Path(folder)
            train, test, artifact = root/"train.jsonl", root/"test.jsonl", root/"baseline.json"
            write_jsonl(train, [row("train", "train")])
            testrow = row("test", "test")
            testrow["features"]["context_class"] = "short"
            write_jsonl(test, [testrow])
            main(["train", str(train), "--method", "linear", "--grouping", "baseline",
                  "--min-group-samples", "4", "--out", str(artifact)])
            model = load_predictor(artifact)
            self.assertEqual((model.grouping, model.min_group_samples), ("baseline", 4))
            main(["evaluate", str(test), "--artifact", str(artifact), "--out-dir", str(root/"eval")])
            result = json.loads((root/"eval/summary.json").read_text())["summaries"][0]
            self.assertEqual((result["grouping"], result["min_group_samples"]), ("baseline", 4))
            self.assertTrue((root/"eval/by_profile.csv").exists())

    def test_cli_roundtrip_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            root = Path(folder)
            run, data, split, result = root/"run", root/"data.jsonl", root/"split", root/"eval"
            run.mkdir()
            tasks, records = [], []
            order = 0
            for g in "abcdef":
                tasks.append(dict(task_id=g, doc_id=g, doc=f"Independent article {g}.", dataset_id="set"))
                for i in range(3):
                    features = asdict(RequestFeatures(f"{g}-{i}", g, 100+i, 200,
                                      response_class="short", model_id="m"))
                    records.extend([dict(event="prediction", t=order, task_id=g, doc_id=g, features=features),
                                    dict(event="observation", t=order+1, request_id=f"{g}-{i}",
                                         status="ok", actual_output_tokens=10+i, finish_reason="stop")])
                    order += 2
            (run/"config.json").write_text(json.dumps(dict(tasks=tasks, test=False)))
            write_jsonl(run/"predictions.jsonl", records)
            main(["extract", str(run), "--out", str(data)])
            self.assertEqual(len(read_dataset(data)), 18)
            main(["split", str(data), "--out-dir", str(split)])
            artifacts = []
            for method in ("linear", "ema", "offline"):
                artifact = root/f"{method}.json"
                main(["train", str(split/"train.jsonl"), "--method", method, "--calibration",
                      str(split/"calibration.jsonl"), "--out", str(artifact)])
                model = load_predictor(artifact)
                self.assertIn("train_group_ids", model.provenance)
                artifacts.append(artifact)
            before = {p: p.read_bytes() for p in artifacts}
            main(["evaluate", str(split/"test.jsonl"), "--artifact", *map(str, artifacts), "--out-dir", str(result)])
            summary = json.loads((result/"summary.json").read_text())
            self.assertTrue(summary["complete"])
            self.assertEqual({part["method"] for part in summary["summaries"]}, {"linear", "ema", "offline"})
            self.assertEqual(len({part["n_scored"] for part in summary["summaries"]}), 1)
            self.assertTrue((result/"summary.csv").exists())
            self.assertTrue((result/"predictions.jsonl").exists())
            self.assertEqual(before, {p: p.read_bytes() for p in artifacts})
            with self.assertRaises(SystemExit):
                main(["train", str(split/"train.jsonl"), "--method", "ema", "--out", str(artifacts[1])])


if __name__ == "__main__":
    unittest.main()
