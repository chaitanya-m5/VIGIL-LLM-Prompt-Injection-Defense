#!/usr/bin/env python
"""Phase 3 script: extract the 12 documented features for train, validation, and test splits.

Saves feature-enriched Parquet datasets under ``research/dataset/`` and feature
configuration under ``research/dataset/feature_config.json``.

Run:
    .\\.venv\\Scripts\\python.exe scripts/extract_prompt_features.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vigil.data.neuralchemy import EXPECTED_SPLITS, load_neuralchemy_splits  # noqa: E402
from vigil.features.prompt_features import FEATURE_NAMES, PromptFeatureExtractor  # noqa: E402
from vigil.logging_config import get_logger  # noqa: E402

logger = get_logger("scripts.extract_prompt_features")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract 12 engineered prompt features.")
    parser.add_argument("--dataset-dir", default="research/dataset")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--no-embeddings", action="store_true")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    splits = load_neuralchemy_splits(dataset_dir)
    extractor = PromptFeatureExtractor(
        use_embeddings=not args.no_embeddings,
        batch_size=args.batch_size,
    )

    stats: dict[str, dict] = {}
    for split_name in EXPECTED_SPLITS:
        t0 = time.perf_counter()
        df = splits[split_name].copy()
        feat_df = extractor.transform_df(df["text"].tolist())
        enriched = pd.concat([df.reset_index(drop=True), feat_df.reset_index(drop=True)], axis=1)
        out_path = dataset_dir / f"{split_name}_features.parquet"
        enriched.to_parquet(out_path, index=False)
        elapsed = round(time.perf_counter() - t0, 3)

        by_label = {}
        for lbl in (0, 1):
            sub = enriched.loc[enriched["label"] == lbl, list(FEATURE_NAMES)]
            by_label[str(lbl)] = {col: round(float(sub[col].mean()), 4) for col in FEATURE_NAMES}
        stats[split_name] = {
            "rows": len(enriched),
            "extraction_seconds": elapsed,
            "mean_by_label": by_label,
        }
        logger.info("Extracted features for %s (%d rows) in %.2fs -> %s", split_name, len(enriched), elapsed, out_path)

    cfg_path = dataset_dir / "feature_config.json"
    cfg_payload = extractor.to_config_dict()
    cfg_payload["extraction_stats"] = stats
    cfg_path.write_text(json.dumps(cfg_payload, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
