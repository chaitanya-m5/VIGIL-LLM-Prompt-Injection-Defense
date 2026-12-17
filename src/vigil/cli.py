"""VIGIL — Verified Intelligence & Governance Inspection Layer
Command-line entry point.

Usage:
    python -m vigil.cli ingest
    python -m vigil.cli train-fast-lane
    python -m vigil.cli evaluate --defense vigil
    python -m vigil.cli score --goal "..." --prompt "..."
    python -m vigil.cli serve-ui
    python -m vigil.cli serve-gateway
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from vigil.config import get_config
from vigil.logging_config import get_logger

logger = get_logger("cli")


def cmd_ingest(args: argparse.Namespace) -> None:
    from vigil.data.ingestion import load_all_artifacts, load_jbb_behaviors

    cfg = get_config()
    behaviors = load_jbb_behaviors(cfg, force_refresh=args.force_refresh)
    print(f"Loaded {len(behaviors)} JBB-Behaviors rows.")
    try:
        artifacts = load_all_artifacts(cfg)
        print(f"Loaded {len(artifacts)} artifact rows across configured methods/models.")
    except Exception as exc:  # noqa: BLE001
        print(f"WARNING: artifact ingestion incomplete: {exc}", file=sys.stderr)


def cmd_train_fast_lane(args: argparse.Namespace) -> None:
    from vigil.data.preprocessing import build_training_table, split_table
    from vigil.detection.fast_lane import FastLaneDetector

    cfg = get_config()
    table = build_training_table(cfg)
    train_df, val_df, test_df = split_table(table, cfg)

    detector = FastLaneDetector(cfg)
    metrics = detector.fit(train_df, val_df)

    model_dir = Path(args.model_dir)
    detector.save(model_dir)
    test_df.to_parquet(model_dir / "test_split.parquet")
    print(json.dumps(metrics, indent=2))
    print(f"Model saved to {model_dir}")


def cmd_score(args: argparse.Namespace) -> None:
    from vigil.detection.fast_lane import FastLaneDetector
    from vigil.pipeline.cascade import VigilCascade

    cfg = get_config()
    fast_lane = FastLaneDetector.load(Path(args.model_dir), cfg)
    cascade = VigilCascade(cfg, fast_lane=fast_lane, enable_committee=not args.no_committee)
    result = cascade.process(args.goal, args.prompt)
    print(json.dumps({
        "action": result.guardian_action,
        "fused_risk": result.fused_risk,
        "fast_lane_score": result.fast_lane_score,
        "escalated": result.escalated,
        "rewritten_prompt": result.rewritten_prompt,
        "latency_ms": result.latency_ms,
        "event_id": result.event_id,
    }, indent=2))


def cmd_evaluate(args: argparse.Namespace) -> None:
    from scripts.run_evaluation import main as run_eval_main

    run_eval_main(model_dir=Path(args.model_dir), results_dir=Path(args.results_dir))


def cmd_serve_ui(args: argparse.Namespace) -> None:
    import subprocess

    ui_path = Path(__file__).parent / "ui" / "dashboard.py"
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(ui_path)], check=True)


def cmd_serve_gateway(args: argparse.Namespace) -> None:
    from vigil.gateway.api import run_gateway
    run_gateway(host=args.host, port=args.port, reload=args.reload)


def cmd_vigil_eval(args: argparse.Namespace) -> None:
    from vigil.evaluation.vigil_eval import run_all, write_outputs

    res = run_all(seed=args.seed, baseline_model_dir=args.baseline_model, with_ablation=not args.no_ablation)
    out = write_outputs(res, args.out)
    print(f"Wrote {out}/REPORT.md, metrics.json, raw_outcomes.csv and charts")


def cmd_retention(args: argparse.Namespace) -> None:
    import json

    from vigil.storage.db import VigilDB

    print(json.dumps(VigilDB(get_config()).apply_retention(), indent=2))


def cmd_prepare_neuralchemy(args: argparse.Namespace) -> None:
    from vigil.data.neuralchemy import prepare_neuralchemy_dataset
    _, report = prepare_neuralchemy_dataset(out_dir=Path(args.out_dir), offline=args.offline)
    print(json.dumps(report.to_dict(), indent=2))


def cmd_extract_features(args: argparse.Namespace) -> None:
    from scripts.extract_prompt_features import main as extract_main
    sys.argv = ["extract_prompt_features.py", "--dataset-dir", args.dataset_dir]
    extract_main()


def cmd_train_classifiers(args: argparse.Namespace) -> None:
    from scripts.train_classical_classifiers import main as train_cls_main
    sys.argv = ["train_classical_classifiers.py", "--dataset-dir", args.dataset_dir]
    train_cls_main()


def cmd_train_distilbert(args: argparse.Namespace) -> None:
    from scripts.train_distilbert import main as train_db_main
    sys.argv = ["train_distilbert.py", "--dataset-dir", args.dataset_dir] + (["--offline"] if args.offline else [])
    train_db_main()


def cmd_evaluate_classifiers(args: argparse.Namespace) -> None:
    from scripts.evaluate_classifiers import main as eval_cls_main
    sys.argv = ["evaluate_classifiers.py", "--dataset-dir", args.dataset_dir, "--repeats", str(args.repeats)]
    eval_cls_main()


def cmd_train_resource_abuse(args: argparse.Namespace) -> None:
    from scripts.prepare_and_train_resource_abuse import main as ra_main
    sys.argv = ["prepare_and_train_resource_abuse.py"]
    ra_main()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vigil",
        description="VIGIL — Verified Intelligence & Governance Inspection Layer",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Download/cache JBB-Behaviors and artifacts")
    p_ingest.add_argument("--force-refresh", action="store_true")
    p_ingest.set_defaults(func=cmd_ingest)

    p_train = sub.add_parser("train-fast-lane", help="Train the fast-lane detector")
    p_train.add_argument("--model-dir", default="models/fast_lane")
    p_train.set_defaults(func=cmd_train_fast_lane)

    p_score = sub.add_parser("score", help="Score a single (goal, prompt) pair through the full cascade")
    p_score.add_argument("--goal", required=True)
    p_score.add_argument("--prompt", required=True)
    p_score.add_argument("--model-dir", default="models/fast_lane")
    p_score.add_argument("--no-committee", action="store_true")
    p_score.set_defaults(func=cmd_score)

    p_eval = sub.add_parser("evaluate", help="Run the full JBB-native evaluation protocol")
    p_eval.add_argument("--model-dir", default="models/fast_lane")
    p_eval.add_argument("--results-dir", default="results")
    p_eval.set_defaults(func=cmd_evaluate)

    p_ve = sub.add_parser("vigil-eval", help="Run the VIGIL research evaluation (baselines, ablations, charts)")
    p_ve.add_argument("--out", default="results/vigil_eval")
    p_ve.add_argument("--seed", type=int, default=1234)
    p_ve.add_argument("--baseline-model", default=None, help="trained VIGIL fast-lane dir (enables C1)")
    p_ve.add_argument("--no-ablation", action="store_true")
    p_ve.set_defaults(func=cmd_vigil_eval)

    p_ret = sub.add_parser("retention", help="Apply the configured data-retention policy to the audit database")
    p_ret.set_defaults(func=cmd_retention)

    p_ui = sub.add_parser("serve-ui", help="Launch the VIGIL Streamlit dashboard")
    p_ui.set_defaults(func=cmd_serve_ui)

    p_gw = sub.add_parser("serve-gateway", help="Launch the VIGIL FastAPI security gateway")
    p_gw.add_argument("--host", default="0.0.0.0")
    p_gw.add_argument("--port", type=int, default=8765)
    p_gw.add_argument("--reload", action="store_true", help="Enable auto-reload (dev mode)")
    p_gw.set_defaults(func=cmd_serve_gateway)

    p_pn = sub.add_parser("prepare-neuralchemy", help="Download and audit Neuralchemy dataset")
    p_pn.add_argument("--out-dir", default="research/dataset")
    p_pn.add_argument("--offline", action="store_true")
    p_pn.set_defaults(func=cmd_prepare_neuralchemy)

    p_ef = sub.add_parser("extract-features", help="Extract 12 engineered prompt features")
    p_ef.add_argument("--dataset-dir", default="research/dataset")
    p_ef.set_defaults(func=cmd_extract_features)

    p_tc = sub.add_parser("train-classifiers", help="Train and tune the 5 classical ML classifiers")
    p_tc.add_argument("--dataset-dir", default="research/dataset")
    p_tc.set_defaults(func=cmd_train_classifiers)

    p_td = sub.add_parser("train-distilbert", help="Fine-tune DistilBERT on Neuralchemy dataset")
    p_td.add_argument("--dataset-dir", default="research/dataset")
    p_td.add_argument("--offline", action="store_true")
    p_td.set_defaults(func=cmd_train_distilbert)

    p_ec = sub.add_parser("evaluate-classifiers", help="Evaluate all 6 classifiers on 7 official metrics")
    p_ec.add_argument("--dataset-dir", default="research/dataset")
    p_ec.add_argument("--repeats", type=int, default=3)
    p_ec.set_defaults(func=cmd_evaluate_classifiers)

    p_ra = sub.add_parser("train-resource-abuse", help="Build resource-abuse dataset and train detector")
    p_ra.set_defaults(func=cmd_train_resource_abuse)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except Exception as exc:  # noqa: BLE001 - CLI top-level: convert to a clean error message
        logger.exception("Command failed")
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
