"""Request profiling, document-grouped splits, and causal predictor evaluation.

Dataset files contain metadata and token counts, never the article or reply text.
Returned requests are usable even when a later step of their task failed. Unknown
or mismatched labels remain in the dataset but are never converted to zero.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import random
import time
from dataclasses import asdict

from .features import context_class_from_task

SCHEMA_VERSION = 1


def read_jsonl(path):
    path = Path(path)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False, ensure_ascii=False) + "\n")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _tasks(run, config):
    """Resolve task provenance only when a run carries a workload reference."""
    source = run / config.get("workload_manifest", "workload.jsonl")
    if source.exists():
        from agent import load_workload
        return {task["task_id"]: task for task in load_workload(source)}
    return {task["task_id"]: task for task in config.get("tasks", [])}


def _group(task, event):
    doc_id = task.get("doc_id", event.get("doc_id"))
    dataset_id = task.get("dataset_id", event.get("dataset_id"))
    if task.get("doc"):
        # Identical articles stay together even across seeds, profiles, manifests,
        # model settings, copied result folders, or dataset renamings.
        group_id = "document:" + hashlib.sha256(task["doc"].encode()).hexdigest()
    elif doc_id:
        group_id = "reference:" + digest([dataset_id or "unknown", doc_id])
    else:
        raise ValueError("document identity is required for leakage-safe splitting")
    return dict(group_id=group_id, doc_id=doc_id, dataset_id=dataset_id,
                input_tier=task.get("input_tier", event.get("input_tier")),
                profile=task.get("profile", event.get("profile")))


def _enrich_features(features, metadata):
    """Recover the original input category; history length never defines it."""
    result = dict(features)
    source_context = context_class_from_task(metadata)
    feature_context = result.get("context_class", "unknown")
    if feature_context not in ("short", "long", "unknown"):
        raise ValueError("context_class must be short, long or unknown")
    if feature_context != "unknown" and source_context != "unknown" and feature_context != source_context:
        raise ValueError("feature context_class contradicts workload metadata")
    result["context_class"] = source_context if feature_context == "unknown" else feature_context
    # Validate a known response against an explicit profile, without using cap or
    # generated output length to infer any category.
    context_class_from_task(dict(metadata, context_class=result["context_class"],
                                 response_class=result.get("response_class", "unknown")))
    return result


def _model_id(config):
    prediction = config.get("prediction") or {}
    return prediction.get("effective_model_id") or (Path(config["model"]).name if config.get("model") else "local")


def _base(run, config, task, event, run_order):
    return dict(schema_version=SCHEMA_VERSION, source_run=str(run.resolve()),
                source_run_order=run_order, fake=bool(config.get("test") or event.get("test")),
                **_group(task, event))


def _shadow_rows(run, config, tasks, run_order):
    records = read_jsonl(run / "predictions.jsonl")
    predictions, observations = {}, {}
    for order, event in enumerate(records):
        if event.get("event") == "prediction":
            key = event["features"]["request_id"]
            if key in predictions:
                raise ValueError(f"duplicate prediction request_id: {key}")
            predictions[key] = (order, event)
        elif event.get("event") == "observation":
            key = event["request_id"]
            if key in observations:
                raise ValueError(f"duplicate observation request_id: {key}")
            observations[key] = (order, event)
    if set(observations) - set(predictions):
        raise ValueError("observation has no matching prediction record")
    rows = []
    for original_id, (order, event) in predictions.items():
        obs_order, observation = observations.get(original_id, (None, {}))
        if obs_order is not None and obs_order <= order:
            raise ValueError("observation precedes its prediction")
        task = tasks.get(event.get("task_id"), {})
        features = _enrich_features(event["features"], dict(event, **task))
        # Explicitly namespace IDs so c2_n4 replay folders can be combined.
        features["request_id"] = f"{run.resolve()}::{original_id}"
        features["context_id"] = f"{run.resolve()}::{features['context_id']}"
        rows.append(dict(_base(run, config, task, event, run_order),
            original_request_id=original_id, features=features,
            prediction_order=order, observation_order=obs_order,
            prediction_time_s=event.get("t"), observation_time_s=observation.get("t"),
            actual_output_tokens=observation.get("actual_output_tokens"),
            actual_prompt_tokens=observation.get("actual_prompt_tokens"),
            prompt_count_matches=observation.get("prompt_count_matches"),
            finish_reason=observation.get("finish_reason"),
            status=observation.get("status", "unfinished"),
            feature_provenance="before_execution", prediction=event.get("prediction"),
            tokenization_s=event.get("tokenization_s"), prediction_s=event.get("prediction_s")))
    return rows


def _legacy_rows(run, config, tasks, run_order):
    events = read_jsonl(run / "events.jsonl")
    rows, pending, attempts, previous = [], {}, {}, {}

    def begin(event, order):
        tid, step = event["task_id"], event["step"]
        if tid not in tasks:
            raise ValueError(f"task {tid} is absent from workload provenance")
        if (tid, step) in pending:
            raise ValueError(f"overlapping legacy requests for {(tid, step)}")
        task = tasks[tid]
        attempt = attempts.get((tid, step), 0)
        attempts[(tid, step)] = attempt + 1
        row = dict(_base(run, config, task, event, run_order), features=None,
            original_request_id=f"{tid}:{step}:{attempt}",
            prediction_order=order * 2, observation_order=None,
            prediction_time_s=event.get("t"), observation_time_s=None,
            actual_output_tokens=None, actual_prompt_tokens=None,
            prompt_count_matches=None, finish_reason=None, status="unfinished",
            feature_provenance="reconstructed_from_returned_usage")
        row["_feature_inputs"] = dict(
            request_id=f"{run.resolve()}::{tid}:{step}:{attempt}",
            context_id=f"{run.resolve()}::{tid}", step=step,
            max_output_tokens=task["final_tokens"] if step == task["tool_calls"] else task["step_tokens"],
            response_class=task.get("response_class", "unknown"),
            context_class=context_class_from_task(task),
            previous_output_tokens=previous.get(tid),
            target_words=task.get("target_words"), model_id=_model_id(config))
        rows.append(row)
        pending[(tid, step)] = row
        return row

    for order, event in enumerate(events):
        kind, tid = event.get("event"), event.get("task_id")
        if kind == "llm_start":
            begin(event, order)
        elif kind == "llm_end":
            key = (tid, event["step"])
            if key not in pending:
                begin(event, order - .5)
            row = pending.pop(key)
            prompt = event.get("prompt_tokens_requested")
            if prompt is None:
                prompt = event.get("prompt_tokens")
            if prompt is None and event.get("prompt_n") is not None and event.get("cache_n") is not None:
                prompt = event["prompt_n"] + event["cache_n"]
            if prompt is not None:
                row["features"] = dict(row["_feature_inputs"], prompt_tokens=prompt)
            output = event.get("completion_tokens")
            row.update(status="ok", actual_output_tokens=output,
                actual_prompt_tokens=prompt, finish_reason=event.get("finish_reason"),
                observation_order=order * 2, observation_time_s=event.get("t"))
            if output is not None:
                previous[tid] = output
        elif kind == "task_end":
            for key in [key for key in pending if key[0] == tid]:
                row = pending.pop(key)
                row.update(status=event.get("status", "error"), observation_order=order * 2,
                           observation_time_s=event.get("t"))
    for row in rows:
        row.pop("_feature_inputs")
    return rows


def extract_runs(runs):
    runs = [Path(run).resolve() for run in runs]
    if len(set(runs)) != len(runs):
        raise ValueError("duplicate run directories")
    rows = []
    for run_order, run in enumerate(runs):
        config = json.loads((run / "config.json").read_text(encoding="utf-8"))
        tasks = _tasks(run, config)
        shadow = run / "predictions.jsonl"
        if shadow.exists() and shadow.stat().st_size:
            found = _shadow_rows(run, config, tasks, run_order)
        else:
            found = _legacy_rows(run, config, tasks, run_order)
        rows.extend(found)
    if not rows:
        raise ValueError("no request records were found")
    return validate_rows(rows)


def validate_rows(rows):
    from .core import RequestFeatures
    seen = set()
    for row in rows:
        if row.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("unsupported profiling schema_version")
        if not row.get("group_id"):
            raise ValueError("profiling row is missing its document group_id")
        features = row.get("features")
        if features is not None:
            parsed = RequestFeatures(**_enrich_features(features, row))
            features = asdict(parsed)
            row["features"] = features
            if parsed.request_id in seen:
                raise ValueError(f"duplicate dataset request_id: {parsed.request_id}")
            seen.add(parsed.request_id)
        label = row.get("actual_output_tokens")
        if label is not None and (type(label) is not int or label < 0):
            raise ValueError("actual_output_tokens must be a nonnegative integer or null")
        if label is not None and features is not None and label > features["max_output_tokens"]:
            raise ValueError("observed output exceeds its recorded request cap")
        for key in ("prediction_order", "observation_order", "tokenization_s", "prediction_s"):
            value = row.get(key)
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)):
                raise ValueError(f"{key} must be finite")
        if row.get("observation_order") is not None and row.get("prediction_order") is not None:
            if row["observation_order"] <= row["prediction_order"]:
                raise ValueError("observation must follow prediction")
    return rows


def read_dataset(path):
    rows = validate_rows(read_jsonl(path))
    if not rows:
        raise ValueError("dataset must not be empty")
    return rows


def _real(rows):
    if any(row.get("fake") or row.get("test") for row in rows):
        raise ValueError("fake LLM data cannot train, calibrate, or evaluate real predictors")


def labeled_rows(rows):
    _real(rows)
    return [row for row in rows if row.get("features") is not None
            and row.get("status") == "ok" and row.get("actual_output_tokens") is not None
            and row.get("prompt_count_matches") is not False]


def group_ids(rows):
    return {row["group_id"] for row in rows}


def partition_groups(group_metadata, seed=0, train_fraction=.6, calibration_fraction=.2,
                     stratify=None, forced_train_groups=()):
    """Assign complete documents, optionally within each original input tier.

    Strata with at least three independent groups receive a nonempty train,
    calibration and test allocation. Smaller strata cannot promise all three.
    Already inspected development documents consume, rather than expand, the
    training allocation; exceeding that capacity is an explicit error.
    """
    if not (math.isfinite(train_fraction) and math.isfinite(calibration_fraction)
            and 0 < train_fraction < 1 and 0 < calibration_fraction < 1
            and train_fraction + calibration_fraction < 1):
        raise ValueError("positive train/calibration fractions must sum to less than one")
    groups = sorted(group_metadata)
    if len(groups) < 3:
        raise ValueError("at least three independent document groups are required")
    if stratify not in (None, "input_tier"):
        raise ValueError("stratify must be input_tier or omitted")
    forced = set(forced_train_groups)
    if not forced <= set(groups):
        raise ValueError("forced training documents are absent from the corpus")
    strata = {"all": groups}
    if stratify is not None:
        strata = {}
        for group in groups:
            tier = group_metadata[group].get(stratify)
            if not isinstance(tier, str) or not tier.strip():
                raise ValueError("input_tier stratification requires metadata for every document")
            strata.setdefault(tier, []).append(group)
    partition = {"train": set(), "calibration": set(), "test": set()}
    for stratum, selected in sorted(strata.items()):
        selected = list(selected)
        rng = random.Random(seed if stratify is None else f"{seed}:{stratum}")
        rng.shuffle(selected)
        n = len(selected)
        if n >= 3:
            n_train = min(max(1, int(n * train_fraction)), n - 2)
            n_cal = min(max(1, int(n * calibration_fraction)), n - n_train - 1)
        else:
            n_train, n_cal = 1, 0
        inspected = [group for group in selected if group in forced]
        if len(inspected) > n_train:
            raise ValueError(f"{stratum}: {len(inspected)} development documents exceed training capacity {n_train}")
        remainder = [group for group in selected if group not in forced]
        training = inspected + remainder[:n_train-len(inspected)]
        remaining = remainder[n_train-len(inspected):]
        partition["train"].update(training)
        partition["calibration"].update(remaining[:n_cal])
        partition["test"].update(remaining[n_cal:])
    return partition


def split_dataset(rows, seed=0, train_fraction=.6, calibration_fraction=.2, *, stratify=None):
    _real(rows)
    metadata = {}
    for row in rows:
        group = row["group_id"]
        tier = row.get("input_tier")
        if group in metadata and metadata[group].get("input_tier") != tier:
            raise ValueError("a document group has conflicting input_tier metadata")
        metadata[group] = dict(input_tier=tier)
    partition = partition_groups(metadata, seed, train_fraction, calibration_fraction, stratify)
    return {name: [row for row in rows if row["group_id"] in selected]
            for name, selected in partition.items()}


def split_by_plan(rows, path):
    """Apply the frozen pre-inference document split; never redraw held-out data."""
    _real(rows)
    plan = json.loads(Path(path).read_text(encoding="utf-8"))
    if plan.get("schema_version") != 1 or plan.get("kind") != "prediction_workload_plan":
        raise ValueError("unsupported prediction workload plan")
    claimed = plan.pop("plan_sha256", None)
    if claimed is None or claimed != digest(plan):
        raise ValueError("workload plan checksum mismatch")
    snapshot = Path(path).parent / plan["source_snapshot"]
    if hashlib.sha256(snapshot.read_bytes()).hexdigest() != plan["source_sha256"]:
        raise ValueError("workload source snapshot checksum mismatch")
    assignments = plan.get("groups", {})
    if set(assignments) != {"train", "calibration", "test"}:
        raise ValueError("workload plan must define train/calibration/test document groups")
    partition = {name: set(groups) for name, groups in assignments.items()}
    combined = set()
    for name, groups in partition.items():
        if len(groups) != len(assignments[name]) or combined & groups:
            raise ValueError("workload plan contains duplicate or overlapping document groups")
        combined.update(groups)
    unknown = group_ids(rows) - combined
    if unknown:
        raise ValueError(f"{len(unknown)} dataset documents are absent from frozen workload plan")
    return {name: [row for row in rows if row["group_id"] in groups]
            for name, groups in partition.items()}


def chronological_events(rows):
    """Yield (kind, index) in recorded event order, preserving in-flight requests.

    Extracted run streams replay in command-line input order. Within each run,
    original sidecar/event line positions distinguish identical timestamps. Hand
    authored rows without orders are interpreted as sequential predict/observe.
    """
    events = []
    for index, row in enumerate(rows):
        stream = row.get("source_run_order", 0)
        p = row.get("prediction_order", index * 2)
        o = row.get("observation_order")
        if o is None and "observation_order" not in row:
            o = p + 1
        events.append(((stream, p, 0, index), "predict", index))
        if o is not None:
            events.append(((stream, o, 1, index), "observe", index))
    for _, kind, index in sorted(events):
        yield kind, index


def _disjoint(left, right, description):
    overlap = group_ids(left) & group_ids(right)
    if overlap:
        raise ValueError(f"document leakage: {description} share {len(overlap)} groups")


def train_model(rows, method, calibration_rows=None, coverage=.95, alpha=.3, *,
                grouping="profile", min_group_samples=3):
    from .core import fit_predictor, calibrate
    _real(rows)
    if not labeled_rows(rows):
        raise ValueError("training requires at least one known valid request label")
    predictor = fit_predictor(method, labeled_rows(rows), alpha=alpha,
                              grouping=grouping, min_group_samples=min_group_samples)
    calibration_rows = calibration_rows or []
    if calibration_rows:
        _real(calibration_rows)
        _disjoint(rows, calibration_rows, "training and calibration")
        if not labeled_rows(calibration_rows):
            raise ValueError("calibration requires known valid labels")
        # Keep unlabeled entries to preserve causal state in concurrent replay.
        predictor = calibrate(predictor, calibration_rows, coverage=coverage)
    predictor.provenance = dict(train_group_ids=sorted(group_ids(rows)),
        calibration_group_ids=sorted(group_ids(calibration_rows)),
        training_rows_sha256=digest(rows), calibration_rows_sha256=digest(calibration_rows),
        n_train_requests=len(rows), n_train_labels=len(labeled_rows(rows)),
        n_calibration_requests=len(calibration_rows), n_calibration_labels=len(labeled_rows(calibration_rows)),
        target="completion tokens under the recorded cap; length stops are valid labels")
    return predictor


def percentile(values, q):
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    return values[low] + (values[high] - values[low]) * (position - low)


def summarize(records):
    eligible = [row for row in records if row.get("eligible_label") and row.get("prediction")]
    errors = [row["prediction"]["estimated_output_tokens"] - row["actual_output_tokens"] for row in eligible]
    reserved = [row["prediction"]["upper_output_tokens"] for row in eligible
                if row["prediction"].get("upper_output_tokens") is not None]
    # The upper estimate is the evaluated reservation when available; otherwise
    # explicitly fall back to the point estimate, rather than implying coverage.
    budgets = [row["prediction"].get("upper_output_tokens")
               if row["prediction"].get("upper_output_tokens") is not None
               else row["prediction"]["estimated_output_tokens"] for row in eligible]
    actual = [row["actual_output_tokens"] for row in eligible]
    under = [max(y - budget, 0) for y, budget in zip(actual, budgets)]
    over = [max(budget - y, 0) for y, budget in zip(actual, budgets)]
    n = len(errors)
    times = [row["prediction_ms"] for row in records if row.get("prediction_ms") is not None]
    fallbacks = {}
    for row in records:
        reason = (row.get("prediction") or {}).get("fallback_reason")
        if reason:
            fallbacks[reason] = fallbacks.get(reason, 0) + 1
    tokenization = [row["tokenization_s"] * 1000 for row in records if row.get("tokenization_s") is not None]
    recorded_prediction = [row["recorded_prediction_s"] * 1000 for row in records if row.get("recorded_prediction_s") is not None]
    return dict(n_requests=len(records), n_predicted=len(times), n_scored=n,
        fallback_counts=fallbacks, n_fallback=sum(fallbacks.values()),
        n_model_mismatch_fallback=sum((row.get("prediction") or {}).get("fallback_reason") == "model_mismatch_max_tokens" for row in records),
        recorded_tokenization_ms_p50=percentile(tokenization, .5),
        recorded_tokenization_ms_p95=percentile(tokenization, .95),
        recorded_prediction_ms_p95=percentile(recorded_prediction, .95),
        n_unknown_or_excluded=len(records)-n,
        mae_tokens=sum(map(abs, errors))/n if n else None,
        bias_tokens=sum(errors)/n if n else None,
        point_underestimation_rate=sum(e < 0 for e in errors)/n if n else None,
        reservation_basis="upper_when_available_else_point", n_with_upper=len(reserved),
        coverage=sum(u == 0 for u in under)/n if n else None,
        reservation_underestimation_rate=sum(u > 0 for u in under)/n if n else None,
        underestimation_p95_tokens=percentile(under, .95),
        underestimation_max_tokens=max(under, default=None),
        mean_overreservation_tokens=sum(over)/n if n else None,
        prediction_ms_p50=percentile(times, .5), prediction_ms_p95=percentile(times, .95))


def evaluate_predictor(rows, predictor, check_groups=True):
    from .core import RequestFeatures, Observation
    _real(rows)
    if check_groups:
        provenance = getattr(predictor, "provenance", {})
        if "train_group_ids" not in provenance or "calibration_group_ids" not in provenance:
            raise ValueError("artifact lacks train/calibration document provenance; use the train command")
        used = set(provenance["train_group_ids"]) | set(provenance["calibration_group_ids"])
        if group_ids(rows) & used:
            raise ValueError("document leakage: evaluation overlaps artifact training/calibration groups")
    compatible_models = set(getattr(predictor, "model_ids", []))
    if compatible_models and any(row.get("features") and row["features"]["model_id"] not in compatible_models for row in rows):
        raise ValueError("evaluation model differs from trained artifact; use matching model identity")
    eligible = {id(row) for row in labeled_rows(rows)}
    results, parsed = {}, {}
    for kind, index in chronological_events(rows):
        row = rows[index]
        if kind == "predict":
            result = dict(request_id=(row.get("features") or {}).get("request_id"),
                group_id=row["group_id"], status=row.get("status"),
                actual_output_tokens=row.get("actual_output_tokens"),
                eligible_label=id(row) in eligible, response_class=(row.get("features") or {}).get("response_class"),
                step=(row.get("features") or {}).get("step"),
                profile=row.get("profile") if row.get("profile") in ("SS", "SL", "LS", "LL") else "unknown",
                context_class=(row.get("features") or {}).get("context_class", "unknown"),
                prediction=None, prediction_ms=None,
                tokenization_s=row.get("tokenization_s"), recorded_prediction_s=row.get("prediction_s"))
            if row.get("features") is not None:
                features = RequestFeatures(**row["features"])
                parsed[index] = features
                if features.profile != "unknown":
                    result["profile"] = features.profile
                started = time.perf_counter()
                result["prediction"] = asdict(predictor.predict(features))
                result["prediction_ms"] = (time.perf_counter()-started)*1000
            results[index] = result
        elif index in parsed and id(row) in eligible:
            predictor.observe(parsed[index], Observation(parsed[index].request_id, "ok",
                              row["actual_output_tokens"], row.get("finish_reason")))
    records = [results[index] for index in range(len(rows))]
    summary = summarize(records)
    profiles = ["SS", "SL", "LS", "LL"]
    if any(record["profile"] == "unknown" for record in records):
        profiles.append("unknown")
    summary["by_profile"] = {profile: summarize([r for r in records if r["profile"] == profile])
                             for profile in profiles}
    summary["by_profile_step"] = {profile: {str(step): summarize(
        [r for r in records if r["profile"] == profile and r["step"] == step])
        for step in sorted({r["step"] for r in records if r["profile"] == profile}, key=str)}
        for profile in profiles}
    summary["by_response_class"] = {str(group): summarize([r for r in records if r["response_class"] == group])
                                   for group in sorted({r["response_class"] for r in records}, key=str)}
    summary["by_step"] = {str(group): summarize([r for r in records if r["step"] == group])
                         for group in sorted({r["step"] for r in records}, key=str)}
    return records, summary


def write_summary_csv(path, summaries):
    rows = []
    for summary in summaries:
        rows.append({k: v for k, v in summary.items() if not isinstance(v, (dict, list))})
    with Path(path).open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
