"""Original workload profiles, sparse fallback and artifact compatibility."""

import argparse
import asyncio
from dataclasses import asdict, replace
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import httpx

from prediction import (EMAPredictor, LinearPredictor, Observation, RequestFeatures,
                        calibrate, create_predictor, fit_predictor, load_predictor,
                        save_predictor)
from prediction.features import context_class_from_task
from prediction.runtime import PredictionSession, add_prediction_arguments


def features(request="request", profile="SS", step=0, prompt=1234):
    return RequestFeatures(request_id=request, context_id="task", prompt_tokens=prompt,
        max_output_tokens=768, step=step, context_class="short" if profile[0] == "S" else "long",
        response_class="short" if profile[1] == "S" else "long")


def row(request, profile, output, step=0, prompt=1234):
    return dict(features=asdict(features(request, profile, step, prompt)),
                status="ok", actual_output_tokens=output, finish_reason="stop")


class PredictionProfileTests(unittest.TestCase):
    def test_original_context_class_does_not_change_as_history_grows(self):
        initial = features(profile="SS", prompt=350)
        final = replace(initial, request_id="final", step=2, prompt_tokens=5000,
                        previous_output_tokens=150)
        self.assertEqual(initial.profile, "SS")
        self.assertEqual(final.profile, "SS")
        self.assertEqual(replace(final, response_class="long").profile, "SL")
        self.assertEqual(replace(final, context_class="long").profile, "LS")
        self.assertEqual(replace(final, context_class="unknown").profile, "unknown")
        self.assertEqual(RequestFeatures(**json.loads(json.dumps(asdict(final)))), final)

    def test_context_metadata_recovery_never_guesses_from_prompt_tokens(self):
        for task, expected in (
            ({"context_class": "short", "profile": "SL", "response_class": "long"}, "short"),
            ({"input_tier": "near"}, "long"),
            ({"input_tier": "overload"}, "long"),
            ({"input_tier": "short"}, "short"),
            ({"profile": "LS", "response_class": "short"}, "long"),
            ({"profile": "LL"}, "long"),
            ({"prompt_tokens": 9000, "document_tokens": 9000}, "unknown"),
            ({}, "unknown"),
        ):
            with self.subTest(task=task):
                self.assertEqual(context_class_from_task(task), expected)
        for task in (
            {"context_class": "short", "input_tier": "near"},
            {"context_class": "short", "profile": "LL"},
            {"profile": "SS", "response_class": "long"},
            {"context_class": "medium"},
        ):
            with self.subTest(task=task), self.assertRaises(ValueError):
                context_class_from_task(task)

    def test_supported_ss_and_ls_are_separate_at_identical_prompt_length(self):
        rows = [row(f"ss-{i}", "SS", 40, step=2) for i in range(3)]
        rows += [row(f"ls-{i}", "LS", 150, step=2) for i in range(3)]
        methods = ["linear", "ema"]
        if importlib.util.find_spec("sklearn"):
            methods.append("offline")
        for method in methods:
            with self.subTest(method=method):
                model = fit_predictor(method, rows)
                self.assertEqual(model.grouping, "profile")
                short = model.predict(features("new-ss", "SS", step=2))
                long = model.predict(features("new-ls", "LS", step=2))
                self.assertEqual(short.estimated_output_tokens, 40)
                self.assertEqual(long.estimated_output_tokens, 150)
                if method != "offline":
                    self.assertIsNone(short.fallback_reason)
                    self.assertIsNone(long.fallback_reason)
        for method in ("linear", "ema"):
            baseline = fit_predictor(method, rows, grouping="baseline")
            self.assertEqual(baseline.predict(features("ss", "SS", step=2)).estimated_output_tokens, 95)
            self.assertEqual(baseline.predict(features("ls", "LS", step=2)).estimated_output_tokens, 95)

    def test_sparse_step_falls_back_to_supported_same_profile(self):
        rows = [row(f"ss0-{i}", "SS", 40, step=0) for i in range(2)]
        rows += [row(f"ss1-{i}", "SS", 60, step=1) for i in range(2)]
        rows += [row(f"ls-{i}", "LS", 150, step=0) for i in range(3)]
        for method in ("linear", "ema"):
            with self.subTest(method=method):
                model = fit_predictor(method, rows, min_group_samples=3)
                prediction = model.predict(features("query", "SS", step=0))
                self.assertEqual(prediction.estimated_output_tokens, 50)
                self.assertEqual(prediction.fallback_reason, "profile_fallback_profile")

    def test_sparse_profile_falls_back_to_supported_response_group_explicitly(self):
        rows = [row("ss", "SS", 40)] + [row(f"ls-{i}", "LS", 150) for i in range(3)]
        for method in ("linear", "ema"):
            with self.subTest(method=method):
                model = fit_predictor(method, rows, min_group_samples=3)
                prediction = model.predict(features("query", "SS"))
                self.assertEqual(prediction.estimated_output_tokens, 123)
                self.assertEqual(prediction.fallback_reason, "profile_fallback_response_step")
                absent_response = model.predict(features("query-long-response", "SL"))
                self.assertEqual(absent_response.fallback_reason, "profile_fallback_global")

    def test_online_profile_group_becomes_specific_only_after_minimum_observations(self):
        model = create_predictor("ema", alpha=1., min_group_samples=3)
        cold = model.predict(features("query"))
        self.assertEqual(cold.estimated_output_tokens, 768)
        self.assertEqual(cold.fallback_reason, "unseen_group_max_tokens")
        for i in range(3):
            observed = features(f"completed-{i}")
            model.observe(observed, Observation(observed.request_id, "ok", 40+i))
            prediction = model.predict(features("query"))
            self.assertEqual(prediction.estimated_output_tokens, 40+i)
            self.assertEqual(prediction.fallback_reason,
                             "profile_fallback_global" if i < 2 else None)
        self.assertEqual(model.state_version, 3)

    def test_profile_calibration_does_not_mix_supported_ss_and_ls_margins(self):
        # Constant point estimates isolate the reservation calibration behavior.
        model = LinearPredictor(intercept=100, grouping="profile", min_group_samples=3)
        samples = [row(f"ss-{i}", "SS", 110) for i in range(3)]
        samples += [row(f"ls-{i}", "LS", 200) for i in range(3)]
        calibrated = calibrate(model, samples, coverage=.95)
        short = calibrated.predict(features("new-ss", "SS"))
        long = calibrated.predict(features("new-ls", "LS"))
        self.assertEqual(short.estimated_output_tokens, long.estimated_output_tokens)
        self.assertEqual(short.upper_output_tokens, 110)
        self.assertEqual(long.upper_output_tokens, 200)
        self.assertEqual(short.calibration_scope, "profile_step:SS:0")
        self.assertEqual(long.calibration_scope, "profile_step:LS:0")
        self.assertFalse(calibrated.calibration["guarantee"])
        self.assertIsNone(model.calibration)

    def test_legacy_artifacts_keep_baseline_predictions_and_model_version(self):
        old_states = {
            "linear": {"slope": 0.0, "intercept": 80},
            "ema": {"alpha": .3, "groups": {'["short",0]': 30}, "global_mean": 70,
                    "observed_request_ids": []},
            "offline": {"tree": {
                "feature_names": ["prompt_tokens", "max_output_tokens", "step", "previous_output_tokens",
                    "has_previous_output", "response_short", "response_long", "target_words_low",
                    "target_words_high", "has_target_words"],
                "children_left": [-1], "children_right": [-1], "feature": [-2],
                "threshold": [-2.0], "value": [70.0],
            }},
        }
        expected = {"linear": 80, "ema": 30, "offline": 70}
        for method, state in old_states.items():
            with self.subTest(method=method), tempfile.TemporaryDirectory() as folder:
                data = dict(schema_version=1, method=method, model_ids=[], state_version=0,
                            calibration=None, provenance={}, state=state)
                checksum = hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"),
                                                     allow_nan=False).encode()).hexdigest()
                version = f"{method}-{checksum[:16]}"
                data["model_version"] = version
                path = Path(folder)/"old.json"
                path.write_text(json.dumps(data))
                loaded = load_predictor(path)
                self.assertEqual(loaded.grouping, "baseline")
                self.assertEqual(loaded.model_version, version)
                for profile in ("SS", "LS"):
                    self.assertEqual(loaded.predict(features(profile=profile)).estimated_output_tokens,
                                     expected[method])
                saved = Path(folder)/"saved.json"
                save_predictor(loaded, saved)
                self.assertEqual(json.loads(saved.read_text()), data)
                # Factory defaults must not reinterpret an explicit old artifact.
                self.assertEqual(create_predictor(method, artifact=path).model_version, version)

    def test_runtime_uses_article_metadata_and_legacy_profile_without_length_guess(self):
        parser = argparse.ArgumentParser()
        add_prediction_arguments(parser)
        args = parser.parse_args(["--prediction", "ema"])

        def respond(request):
            payload = json.loads(request.content)
            if request.url.path == "/apply-template":
                return httpx.Response(200, json={"prompt": payload["messages"][0]["content"]})
            return httpx.Response(200, json={"tokens": list(range(5000))})

        async def run(folder):
            async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
                session = PredictionSession(args, client, "http://model", folder,
                                            "profile-run", lambda: 1.)
                try:
                    tasks = [
                        dict(task_id="article-task", doc_id="s01", context_class="short",
                             input_tier="short", response_class="short", profile="SS"),
                        dict(task_id="legacy-task", doc_id="l01", profile="LS", response_class="short"),
                    ]
                    for task, expected_profile in zip(tasks, ("SS", "LS")):
                        measured, _, _ = await session.prepare(task, 2, [{"role": "user", "content": "history"}],
                                                                768, previous_output_tokens=150)
                        self.assertEqual(measured.prompt_tokens, 5000)
                        self.assertEqual(measured.profile, expected_profile)
                        session.observe(measured, "timeout")
                finally:
                    session.close()

        with tempfile.TemporaryDirectory() as folder:
            asyncio.run(run(folder))
            predictions = [json.loads(line) for line in (Path(folder)/"predictions.jsonl").read_text().splitlines()
                           if json.loads(line)["event"] == "prediction"]
        self.assertEqual([record["profile"] for record in predictions], ["SS", "LS"])


if __name__ == "__main__":
    unittest.main()
