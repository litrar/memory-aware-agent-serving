"""Predictor contracts, causal learning, calibration and portable artifacts."""
from dataclasses import asdict, replace
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from prediction import (
    EMAPredictor, KVConfig, KVEstimator, LinearPredictor, Observation,
    RequestFeatures, bytes_per_token_from_gguf, calibrate, create_predictor,
    fit_predictor, load_predictor, save_predictor,
)


def feature(request="r", prompt=100, cap=200, **kwargs):
    return RequestFeatures(request, "context", prompt, cap, **kwargs)


def row(request, prompt, output, cap=200, **kwargs):
    return dict(features=asdict(feature(request, prompt, cap)),
                actual_output_tokens=output, status="ok", **kwargs)


class PredictionCoreTests(unittest.TestCase):
    def test_request_validation_and_serialization(self):
        f = feature(target_words=[60, 90])
        self.assertEqual(f.target_words, (60, 90))
        self.assertEqual(RequestFeatures(**json.loads(json.dumps(asdict(f)))), f)
        for kwargs in (dict(prompt_tokens=-1), dict(prompt_tokens=True),
                       dict(max_output_tokens=0), dict(step=-1),
                       dict(context_class="medium"),
                       dict(target_words=(90, 60)), dict(previous_output_tokens=float("nan"))):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                replace(f, **kwargs)

    def test_linear_fit_clips_and_rejects_model_mismatch(self):
        model = fit_predictor("linear", [row("a", 10, 20), row("b", 20, 40)])
        self.assertAlmostEqual(model.slope, 2)
        self.assertAlmostEqual(model.intercept, 0)
        self.assertEqual(model.predict(feature(prompt=15)).estimated_output_tokens, 30)
        self.assertEqual(model.predict(feature(prompt=1000)).estimated_output_tokens, 200)
        mismatch = model.predict(feature(model_id="different"))
        self.assertEqual(mismatch.estimated_output_tokens, 200)
        self.assertEqual(mismatch.fallback_reason, "model_mismatch_max_tokens")
        self.assertEqual(LinearPredictor().predict(feature()).estimated_output_tokens, 200)

    def test_constant_prompt_ols_and_invalid_labels(self):
        rows = [row("a", 10, 20), row("b", 10, 40),
                row("fake", 10, 200, fake=True),
                row("mismatch", 10, 200, prompt_count_matches=False),
                dict(features=None, actual_output_tokens=200),
                row("timeout", 10, None)]
        model = fit_predictor("linear", rows)
        self.assertEqual(model.predict(feature(prompt=10)).estimated_output_tokens, 30)
        with self.assertRaises(ValueError):
            fit_predictor("linear", [row("unknown", 10, None)])

    def test_ema_predict_is_pure_and_observe_is_grouped(self):
        model = EMAPredictor(alpha=.5)
        f = feature("first", response_class="short")
        before = model.to_dict()
        self.assertEqual(model.predict(f).estimated_output_tokens, 200)
        self.assertEqual(model.to_dict(), before)
        model.observe(f, Observation(f.request_id, "timeout", None))
        self.assertEqual(model.to_dict(), before)
        model.observe(f, Observation(f.request_id, "ok", 40, "length"))
        next_f = replace(f, request_id="second")
        self.assertEqual(model.predict(next_f).estimated_output_tokens, 40)
        model.observe(next_f, Observation(next_f.request_id, "ok", 80, "stop"))
        self.assertEqual(model.predict(f).estimated_output_tokens, 60)
        self.assertEqual(model.state_version, 2)
        with self.assertRaisesRegex(ValueError, "already observed"):
            model.observe(f, Observation(f.request_id, "ok", 40))
        with self.assertRaisesRegex(ValueError, "does not match"):
            model.observe(f, Observation("another", "ok", 40))
        other = replace(f, request_id="other-model", model_id="other")
        model.observe(other, Observation(other.request_id, "ok", 40))
        self.assertEqual(model.state_version, 2)
        self.assertEqual(model.predict(other).fallback_reason, "model_mismatch_max_tokens")

    def test_calibration_is_causal_and_does_not_mutate_deployment_ema(self):
        model = fit_predictor("ema", [row("train", 10, 10, cap=1000)], alpha=1)
        before = model.to_dict()
        rows = [row("a", 10, 1000, cap=1000, prediction_order=0, observation_order=3),
                row("b", 10, 20, cap=1000, prediction_order=1, observation_order=2),
                dict(features=None, actual_output_tokens=None, status="timeout")]
        fitted = calibrate(model, rows, coverage=.2)
        self.assertEqual(model.to_dict(), before)
        self.assertEqual(fitted.state_version, model.state_version)
        self.assertEqual(fitted.calibration["residual_margin_tokens"], 10)
        self.assertFalse(fitted.calibration["guarantee"])
        predicted = fitted.predict(feature(cap=1000))
        self.assertEqual(predicted.estimated_output_tokens, 10)
        self.assertEqual(predicted.upper_output_tokens, 20)
        with self.assertRaises(ValueError):
            calibrate(model, [row("x", 10, 20, prediction_order=5, observation_order=4)])

    def test_artifact_roundtrip_and_checksum(self):
        model = EMAPredictor(alpha=.5)
        f = feature()
        model.observe(f, Observation(f.request_id, "ok", 40))
        model.provenance = {"train_group_ids": ["doc-a"]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"model.json"
            save_predictor(model, path)
            loaded = load_predictor(path)
            self.assertEqual(loaded.to_dict(), model.to_dict())
            self.assertEqual(loaded.predict(f), model.predict(f))
            with self.assertRaises(ValueError):
                create_predictor("linear", path)
            data = json.loads(path.read_text())
            data["state"]["alpha"] = .9
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_predictor(path)

    def test_kv_estimates_full_context_and_unknown_precision_remains_unknown(self):
        f = feature(prompt=2000, cap=768)
        prediction = LinearPredictor(intercept=450).predict(f)
        config = KVConfig(36, 8, 128, 128)
        self.assertEqual(config.bytes_per_token, 147456)
        estimate = KVEstimator(config=config).estimate(f, prediction)
        self.assertEqual(estimate.estimated_context_tokens, 2450)
        self.assertEqual(estimate.estimated_kv_bytes, 2450*147456)
        self.assertIsNone(estimate.upper_kv_bytes)
        self.assertIsNone(KVEstimator().estimate(f, prediction).estimated_kv_bytes)

    def test_gguf_explicit_head_dimensions_and_unsupported_layout(self):
        metadata = {"general.architecture": "qwen3", "qwen3.block_count": 36,
                    "qwen3.attention.head_count_kv": 8, "qwen3.embedding_length": 2560,
                    "qwen3.attention.head_count": 32, "qwen3.attention.key_length": 128,
                    "qwen3.attention.value_length": 128}
        with patch("metrics.gguf_metadata", return_value=metadata):
            self.assertEqual(bytes_per_token_from_gguf("unused"), 147456)
            metadata["qwen3.attention.sliding_window"] = 1024
            self.assertIsNone(bytes_per_token_from_gguf("unused"))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"bad.gguf"
            path.write_bytes(b"GGUF")
            self.assertIsNone(bytes_per_token_from_gguf(path))

    @unittest.skipUnless(importlib.util.find_spec("sklearn"), "offline training needs scikit-learn")
    def test_offline_tree_portable_inference_and_persistence(self):
        rows = []
        for i in range(12):
            f = feature(str(i), prompt=100+(i % 6), response_class="short" if i<6 else "long")
            rows.append(dict(features=asdict(f), actual_output_tokens=20 if i<6 else 160))
        model = fit_predictor("offline", rows)
        self.assertEqual(model.predict(feature(response_class="short")).estimated_output_tokens, 20)
        self.assertEqual(model.predict(feature(response_class="long")).estimated_output_tokens, 160)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"offline.json"
            save_predictor(model, path)
            loaded = load_predictor(path)
            self.assertEqual(loaded.predict(feature(response_class="long")),
                             model.predict(feature(response_class="long")))


if __name__ == "__main__":
    unittest.main()
