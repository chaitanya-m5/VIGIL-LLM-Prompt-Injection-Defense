#!/usr/bin/env python
"""Phase 2 script: download, verify, audit, and save the Neuralchemy dataset.

Run from the repository root using the project virtual environment:
    .\\.venv\\Scripts\\python.exe scripts/prepare_neuralchemy_dataset.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vigil.data.neuralchemy import prepare_neuralchemy_dataset  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download, verify, and save neuralchemy/Prompt-injection-dataset (core)."
    )
    parser.add_argument("--out-dir", default="research/dataset", help="Output directory for Parquet splits")
    parser.add_argument("--offline", action="store_true", help="Read from local Hugging Face cache only")
    parser.add_argument("--near-dup-threshold", type=float, default=0.95)
    args = parser.parse_args()

    _, report = prepare_neuralchemy_dataset(
        out_dir=Path(args.out_dir),
        offline=args.offline,
        near_dup_threshold=args.near_dup_threshold,
    )
    print(json.dumps(report.to_dict(), indent=2))


if __name__ == "__main__":
    main()
