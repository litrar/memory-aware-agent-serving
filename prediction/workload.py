"""Freeze a full article profiling workload and held-out documents before inference."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import tomllib

from .profiling import _group, _tasks, digest, partition_groups

PARTITIONS = ("train", "calibration", "test")
TIERS = ("short", "near", "overload")


def _jsonl_bytes(rows):
    return "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows).encode("utf-8")


def freeze_workload(source, out_dir, seed=0, development_runs=()):
    """Generate two response tasks per article and a reusable document split.

    Current Phase 1 source: 30 independent articles -> 60 tasks -> 180 requests.
    Each ten-article input tier receives 6/2/2 train/calibration/test documents.
    Development runs force any already inspected source article into training.
    They never contribute labels or change the task text/settings.
    """
    from agent import article_task

    source, out_dir = Path(source).resolve(), Path(out_dir)
    raw = source.read_bytes()
    corpus = tomllib.loads(raw.decode("utf-8"))
    if corpus.get("schema_version") != 1 or not corpus.get("articles") or not corpus.get("task_settings"):
        raise ValueError("workload requires a schema-version-1 article source TOML")
    articles = corpus["articles"]
    by_id, metadata, doc_to_group = {}, {}, {}
    for article in articles:
        doc_id, tier = article["article_id"], article["tier"]
        if not isinstance(doc_id, str) or not doc_id or doc_id in by_id:
            raise ValueError("article IDs must be nonempty and unique")
        if tier not in TIERS:
            raise ValueError(f"unsupported article input tier: {tier}")
        if not isinstance(article.get("doc"), str) or not article["doc"].strip():
            raise ValueError("each article must contain document text")
        group = _group(dict(doc=article["doc"], doc_id=doc_id), {})["group_id"]
        if group in metadata:
            raise ValueError("article source contains identical documents with different IDs")
        by_id[doc_id], doc_to_group[doc_id] = article, group
        metadata[group] = dict(input_tier=tier, doc_id=doc_id)
    counts = Counter(article["tier"] for article in articles)
    if any(counts[tier] < 3 for tier in TIERS):
        raise ValueError("need at least three independent articles in every short/near/overload tier")

    forced, development = set(), []
    seen_runs = set()
    for run in development_runs:
        run = Path(run).resolve()
        if run in seen_runs:
            raise ValueError("duplicate development run")
        seen_runs.add(run)
        config = json.loads((run / "config.json").read_text(encoding="utf-8"))
        tasks = _tasks(run, config)
        if not tasks:
            raise ValueError(f"development run has no resolvable workload: {run}")
        matching, ignored = set(), set()
        for task in tasks.values():
            # Matching IDs are conservatively considered exposed even if article
            # wording changed. An identical article also matches across renaming.
            group = doc_to_group.get(task.get("doc_id"))
            if group is None and task.get("doc"):
                candidate = _group(task, {})["group_id"]
                group = candidate if candidate in metadata else None
            if group is not None:
                matching.add(group)
            else:
                ignored.add(task.get("doc_id", task.get("task_id", "unknown")))
        forced.update(matching)
        development.append(dict(run=str(run), matched_group_ids=sorted(matching),
                                ignored_doc_ids=sorted(ignored)))

    groups = partition_groups(metadata, seed=seed, stratify="input_tier", forced_train_groups=forced)
    assignment = {group: name for name in PARTITIONS for group in groups[name]}
    order = sorted(by_id)
    random.Random(seed).shuffle(order)
    tasks, documents = [], []
    for doc_id in order:
        article, group = by_id[doc_id], doc_to_group[doc_id]
        selected = [article_task(corpus, article, response) for response in ("short", "long")]
        tasks.extend(selected)
        documents.append(dict(doc_id=doc_id, input_tier=article["tier"], group_id=group,
                              partition=assignment[group], task_ids=[t["task_id"] for t in selected]))
    partitions = {name: [task for task in tasks if doc_to_group[task["doc_id"]] in groups[name]]
                  for name in PARTITIONS}
    workload_bytes = _jsonl_bytes(tasks)
    partition_bytes = {name: _jsonl_bytes(selected) for name, selected in partitions.items()}
    plan = dict(schema_version=1, kind="prediction_workload_plan", seed=seed,
        source_path=str(source), source_snapshot="source.toml",
        source_sha256=hashlib.sha256(raw).hexdigest(), dataset_id=corpus.get("dataset_id"),
        strategy="document_grouped_input_tier", train_fraction=.6, calibration_fraction=.2,
        development_runs=development, forced_train_group_ids=sorted(forced),
        groups={name: sorted(groups[name]) for name in PARTITIONS}, documents=documents,
        n_articles=len(articles), n_tasks=len(tasks),
        n_requests=sum(task["tool_calls"] + 1 for task in tasks),
        task_ids=[task["task_id"] for task in tasks],
        profile_counts=dict(sorted(Counter(task["profile"] for task in tasks).items())),
        workload=dict(path="workload.jsonl", sha256=hashlib.sha256(workload_bytes).hexdigest()),
        partitions={name: dict(path=f"workload.{name}.jsonl",
            sha256=hashlib.sha256(partition_bytes[name]).hexdigest(),
            n_articles=len(groups[name]), n_tasks=len(partitions[name]),
            n_requests=sum(t["tool_calls"]+1 for t in partitions[name]),
            input_tier_counts=dict(sorted(Counter(metadata[g]["input_tier"] for g in groups[name]).items())))
            for name in PARTITIONS},
        note="Frozen before profiling; requests are observations, not independent documents. Development documents are training-only.")
    plan["plan_sha256"] = digest(plan)
    # All validation and capacity checks precede creating the output directory.
    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "source.toml").write_bytes(raw)
    (out_dir / "workload.jsonl").write_bytes(workload_bytes)
    for name in PARTITIONS:
        (out_dir / f"workload.{name}.jsonl").write_bytes(partition_bytes[name])
    (out_dir / "plan.json").write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return plan
