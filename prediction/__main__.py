"""python -m prediction: extract, split, train, and evaluate request profiles."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .core import save_predictor, load_predictor
from .profiling import (read_dataset, write_jsonl, extract_runs, split_dataset,
                        train_model, evaluate_predictor, write_summary_csv,
                        group_ids, digest, split_by_plan)


def _json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    workload = commands.add_parser("workload", help="freeze all article tasks and train/calibration/test documents before profiling")
    workload.add_argument("source", type=Path)
    workload.add_argument("--out-dir", type=Path, required=True)
    workload.add_argument("--seed", type=int, default=0)
    workload.add_argument("--development-run", type=Path, nargs="+", action="extend", default=[])
    extract = commands.add_parser("extract", help="extract request profiles from saved runner executions")
    extract.add_argument("runs", type=Path, nargs="+")
    extract.add_argument("--out", type=Path, required=True)
    split = commands.add_parser("split", help="split entire document groups, preserving request order")
    split.add_argument("data", type=Path)
    split.add_argument("--out-dir", type=Path, required=True)
    split.add_argument("--seed", type=int, default=0)
    split.add_argument("--train-fraction", type=float, default=.6)
    split.add_argument("--calibration-fraction", type=float, default=.2)
    split_strategy = split.add_mutually_exclusive_group()
    split_strategy.add_argument("--stratify", choices=("input_tier",))
    split_strategy.add_argument("--plan", type=Path, help="use frozen workload plan instead of redrawing groups")
    train = commands.add_parser("train", help="fit a predictor and optional independent residual calibration")
    train.add_argument("data", type=Path)
    train.add_argument("--method", choices=("linear", "ema", "offline", "max_tokens"), required=True)
    train.add_argument("--calibration", type=Path)
    train.add_argument("--coverage", type=float, default=.95)
    train.add_argument("--alpha", type=float, default=.3)
    train.add_argument("--grouping", choices=("profile", "baseline"), default="profile")
    train.add_argument("--min-group-samples", type=int, default=3)
    train.add_argument("--out", type=Path, required=True)
    evaluate = commands.add_parser("evaluate", help="replay held-out requests without future-label leakage")
    evaluate.add_argument("data", type=Path)
    evaluate.add_argument("--artifact", "--artifacts", type=Path, nargs="+", required=True)
    evaluate.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "workload":
            from .workload import freeze_workload
            plan = freeze_workload(args.source, args.out_dir, args.seed, args.development_run)
            print(f"Frozen {plan['n_articles']} articles, {plan['n_tasks']} tasks, "
                  f"{plan['n_requests']} requests -> {args.out_dir}/workload.jsonl")
            print(f"Use split --plan {args.out_dir}/plan.json after extracting profiles.")
        elif args.command == "extract":
            rows = extract_runs(args.runs)
            write_jsonl(args.out, rows)
            print(f"Extracted {len(rows)} requests, {len(group_ids(rows))} document groups -> {args.out}")
        elif args.command == "split":
            rows = read_dataset(args.data)
            parts = split_by_plan(rows, args.plan) if args.plan else split_dataset(
                rows, args.seed, args.train_fraction, args.calibration_fraction, stratify=args.stratify)
            args.out_dir.mkdir(parents=True, exist_ok=False)
            for name, part in parts.items():
                write_jsonl(args.out_dir / f"{name}.jsonl", part)
            _json(args.out_dir / "split.json", dict(schema_version=1, seed=args.seed,
                input_sha256=digest(rows), stratify=args.stratify if not args.plan else "frozen_plan",
                plan_path=str(args.plan.resolve()) if args.plan else None,
                plan_file_sha256=hashlib.sha256(args.plan.read_bytes()).hexdigest() if args.plan else None,
                train_fraction=args.train_fraction if not args.plan else None,
                calibration_fraction=args.calibration_fraction if not args.plan else None,
                groups={name: sorted(group_ids(part)) for name, part in parts.items()},
                n_requests={name: len(part) for name, part in parts.items()},
                order="source run input order; original request order within each run"))
            print(f"Wrote train/calibration/test document partitions -> {args.out_dir}")
        elif args.command == "train":
            if args.out.exists():
                raise FileExistsError(f"refusing to overwrite artifact: {args.out}")
            rows = read_dataset(args.data)
            calibration = read_dataset(args.calibration) if args.calibration else None
            predictor = train_model(rows, args.method, calibration, args.coverage, args.alpha,
                                    grouping=args.grouping, min_group_samples=args.min_group_samples)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            save_predictor(predictor, args.out)
            print(f"Saved {predictor.method} artifact {predictor.model_version} -> {args.out}")
        else:
            rows = read_dataset(args.data)
            artifacts = [path.resolve() for path in args.artifact]
            if len(set(artifacts)) != len(artifacts):
                raise ValueError("duplicate artifact paths")
            # Validate all artifacts and their splits before creating output.
            evaluated = []
            for artifact in artifacts:
                predictor = load_predictor(artifact)
                initial_version = predictor.model_version
                records, summary = evaluate_predictor(rows, predictor)
                summary = dict(artifact=str(artifact), method=predictor.method,
                    grouping=predictor.grouping, min_group_samples=predictor.min_group_samples,
                    model_version=initial_version, **summary)
                evaluated.append((records, summary))
            args.out_dir.mkdir(parents=True, exist_ok=False)
            records = [dict(artifact=summary["artifact"], **record)
                       for part, summary in evaluated for record in part]
            summaries = [summary for _, summary in evaluated]
            write_jsonl(args.out_dir / "predictions.jsonl", records)
            _json(args.out_dir / "summary.json", dict(schema_version=1, complete=True,
                data_sha256=digest(rows), target="capped request completion tokens",
                online_protocol="predict at recorded request position; observe only at recorded completion position",
                summaries=summaries))
            write_summary_csv(args.out_dir / "summary.csv", summaries)
            profile_rows = [dict(artifact=summary["artifact"], method=summary["method"],
                                grouping=summary["grouping"], min_group_samples=summary["min_group_samples"],
                                profile=profile, **metrics)
                            for summary in summaries for profile, metrics in summary["by_profile"].items()]
            write_summary_csv(args.out_dir / "by_profile.csv", profile_rows)
            for summary in summaries:
                print(f"{summary['method']}: scored {summary['n_scored']}/{summary['n_requests']}; "
                      f"MAE={summary['mae_tokens']}; coverage={summary['coverage']}")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        parser.exit(2, f"prediction: {error}\n")


if __name__ == "__main__":
    main()
