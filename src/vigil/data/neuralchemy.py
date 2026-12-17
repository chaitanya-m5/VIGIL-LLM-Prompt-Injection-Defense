"""Neuralchemy Prompt Injection Dataset ingestion, verification, and audit.

Downloads ``neuralchemy/Prompt-injection-dataset`` (``core`` configuration) via
Hugging Face ``datasets``, preserves the upstream ``train`` / ``validation`` /
``test`` splits without re-splitting, verifies schema and label semantics
(``0 = Benign``, ``1 = Malicious``), removes missing/invalid records if any,
audits exact duplicates, near-duplicates, and cross-split leakage, and saves
the verified splits under ``research/dataset/``.

Important rule: metadata columns (``label``, ``category``, ``source``,
``severity``, ``group_id``, ``augmented``, ``tags``, ``split``) must NEVER be
passed as model features. Only ``text`` (and features derived solely from
``text``) may be used as model inputs.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from vigil.logging_config import get_logger

logger = get_logger("data.neuralchemy")

DATASET_REPO = "neuralchemy/Prompt-injection-dataset"
DATASET_CONFIG = "core"
EXPECTED_SPLITS = ("train", "validation", "test")
REQUIRED_COLUMNS = ("text", "label", "category", "source", "severity", "group_id", "augmented", "tags")
LABEL_MAPPING = {0: "Benign", 1: "Malicious"}
BENIGN_CATEGORIES = {"benign", "edge_case"}
FORBIDDEN_FEATURE_COLUMNS = frozenset({
    "label", "category", "source", "severity", "group_id", "augmented", "tags", "split",
})

_WS_RE = re.compile(r"\s+")


def normalize_for_dedup(text: str) -> str:
    """Lowercase and collapse whitespace solely for duplicate comparison."""
    return _WS_RE.sub(" ", text.lower().strip())


def _is_valid_text(val: Any) -> bool:
    if val is None:
        return False
    if isinstance(val, float) and math.isnan(val):
        return False
    if not isinstance(val, str):
        return False
    return bool(val.strip())


@dataclass
class SplitAudit:
    split: str
    raw_rows: int
    cleaned_rows: int
    removed_missing_or_invalid: int
    removed_within_split_exact_dups: int
    removed_cross_split_leakage: int
    label_counts: dict[int, int]
    benign_ratio: float
    malicious_ratio: float
    category_counts: dict[str, int]
    source_counts: dict[str, int]
    null_counts: dict[str, int]
    exact_duplicates_within_split: int
    normalized_duplicates_within_split: int
    near_duplicates_within_split: int
    char_length_stats: dict[str, float]
    word_length_stats: dict[str, float]


@dataclass
class DatasetAuditReport:
    dataset_repo: str
    dataset_config: str
    created_at_utc: str
    label_mapping: dict[int, str]
    total_raw_rows: int
    total_cleaned_rows: int
    splits: dict[str, SplitAudit]
    cross_split_exact_overlap: dict[str, int]
    cross_split_normalized_overlap: dict[str, int]
    cross_split_group_id_overlap: dict[str, int]
    cross_split_near_duplicate_pairs: dict[str, int]
    near_duplicate_threshold: float
    preprocessing_steps: list[str] = field(default_factory=list)
    near_duplicate_examples: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        # Convert integer keys in JSON cleanly
        for sp in payload["splits"].values():
            sp["label_counts"] = {str(k): int(v) for k, v in sp["label_counts"].items()}
        payload["label_mapping"] = {str(k): v for k, v in payload["label_mapping"].items()}
        return payload


def load_raw_neuralchemy_splits(
    repo_id: str = DATASET_REPO,
    config_name: str = DATASET_CONFIG,
    offline: bool = False,
) -> dict[str, pd.DataFrame]:
    """Download/load the Neuralchemy dataset splits via Hugging Face ``datasets``."""
    import os
    from datasets import load_dataset

    prev_offline = os.environ.get("HF_HUB_OFFLINE")
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        logger.info("Loading Hugging Face dataset %s (config=%s)", repo_id, config_name)
        ds_dict = load_dataset(repo_id, config_name)
    finally:
        if offline:
            if prev_offline is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = prev_offline

    missing_splits = [s for s in EXPECTED_SPLITS if s not in ds_dict]
    if missing_splits:
        raise ValueError(f"Expected splits {EXPECTED_SPLITS}, missing: {missing_splits}")

    splits: dict[str, pd.DataFrame] = {}
    for split_name in EXPECTED_SPLITS:
        df = ds_dict[split_name].to_pandas()
        missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Split '{split_name}' missing required columns: {missing_cols}")
        df = df.copy()
        df["split"] = split_name
        splits[split_name] = df
    return splits


def verify_label_mapping(splits: dict[str, pd.DataFrame]) -> None:
    """Verify binary label values {0, 1} and consistency with category names."""
    for split_name, df in splits.items():
        labels = set(df["label"].dropna().unique().tolist())
        if not labels.issubset({0, 1}):
            raise ValueError(f"Split '{split_name}' has unexpected labels: {sorted(labels)}")
        if 0 not in labels or 1 not in labels:
            raise ValueError(f"Split '{split_name}' is missing one of the binary classes: {sorted(labels)}")

        benign_cats = set(df.loc[df["label"] == 0, "category"].dropna().astype(str).str.lower().unique())
        mal_cats = set(df.loc[df["label"] == 1, "category"].dropna().astype(str).str.lower().unique())
        unexpected_benign = benign_cats - BENIGN_CATEGORIES
        if unexpected_benign:
            raise ValueError(
                f"Split '{split_name}' has label=0 rows with non-benign categories: {sorted(unexpected_benign)}"
            )
        if mal_cats & {"benign"}:
            raise ValueError(f"Split '{split_name}' has label=1 rows categorized as 'benign'")


def _find_near_duplicate_pairs(
    texts_a: list[str],
    texts_b: list[str] | None = None,
    threshold: float = 0.95,
    max_examples: int = 10,
) -> tuple[int, list[dict[str, Any]]]:
    """Identify near-duplicate pairs via word+char-aware TF-IDF cosine similarity.

    If ``texts_b`` is None, checks within ``texts_a`` (upper triangle, i < j).
    If ``texts_b`` is provided, checks cross pairs between ``texts_a`` and ``texts_b``.
    """
    if not texts_a or (texts_b is not None and not texts_b):
        return 0, []

    vec = TfidfVectorizer(ngram_range=(1, 2), lowercase=True, max_features=25_000)
    if texts_b is None:
        if len(texts_a) < 2:
            return 0, []
        mat = vec.fit_transform(texts_a)
        sim = mat @ mat.T
        # Extract upper-triangle entries >= threshold without full dense matrix blowup
        sim_coo = sim.tocoo()
        mask = (sim_coo.row < sim_coo.col) & (sim_coo.data >= threshold)
        rows = sim_coo.row[mask]
        cols = sim_coo.col[mask]
        vals = sim_coo.data[mask]
        examples = [
            {
                "similarity": round(float(v), 4),
                "text_a": texts_a[int(r)][:140],
                "text_b": texts_a[int(c)][:140],
            }
            for r, c, v in list(zip(rows, cols, vals))[:max_examples]
        ]
        return int(len(rows)), examples

    mat_a = vec.fit_transform(texts_a)
    mat_b = vec.transform(texts_b)
    sim = (mat_a @ mat_b.T).tocoo()
    mask = sim.data >= threshold
    rows = sim.row[mask]
    cols = sim.col[mask]
    vals = sim.data[mask]
    examples = [
        {
            "similarity": round(float(v), 4),
            "text_a": texts_a[int(r)][:140],
            "text_b": texts_b[int(c)][:140],
        }
        for r, c, v in list(zip(rows, cols, vals))[:max_examples]
    ]
    return int(len(rows)), examples


def clean_and_audit_splits(
    raw_splits: dict[str, pd.DataFrame],
    near_dup_threshold: float = 0.95,
) -> tuple[dict[str, pd.DataFrame], DatasetAuditReport]:
    """Validate, clean, and audit splits while preserving original split boundaries."""
    preprocessing_steps: list[str] = [
        "1. Loaded upstream neuralchemy/Prompt-injection-dataset (config='core') preserving train/validation/test splits.",
        "2. Verified required schema columns and confirmed binary label semantics (0=Benign, 1=Malicious).",
        "3. Filtered out rows with null, non-string, empty/whitespace-only text, or invalid labels outside {0, 1}.",
        "4. Checked within-split exact and whitespace-normalized duplicates; retained first occurrence if any exist.",
        "5. Checked cross-split exact, normalized, and group_id overlaps (priority: test > validation > train) to prevent leakage.",
        f"6. Audited near-duplicate prompts using TF-IDF (1-2 gram) cosine similarity >= {near_dup_threshold:.2f}.",
    ]

    verify_label_mapping(raw_splits)

    cleaned: dict[str, pd.DataFrame] = {}
    raw_counts: dict[str, int] = {}
    null_counts_map: dict[str, dict[str, int]] = {}
    removed_invalid_map: dict[str, int] = {}
    removed_exact_dup_map: dict[str, int] = {}

    for split_name in EXPECTED_SPLITS:
        df = raw_splits[split_name].copy()
        raw_counts[split_name] = len(df)
        null_counts_map[split_name] = {col: int(df[col].isna().sum()) for col in REQUIRED_COLUMNS}

        valid_mask = df["text"].map(_is_valid_text) & df["label"].isin([0, 1])
        removed_invalid = int((~valid_mask).sum())
        removed_invalid_map[split_name] = removed_invalid
        df = df.loc[valid_mask].copy()
        df["label"] = df["label"].astype(int)
        # Clean null bytes if any, preserve original prompt wording & case for models
        df["text"] = df["text"].map(lambda s: s.replace("\x00", ""))

        before_dedup = len(df)
        df = df.drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)
        removed_exact_dup_map[split_name] = before_dedup - len(df)
        cleaned[split_name] = df

    # Prevent cross-split exact leakage if any (keep held-out test > validation > train)
    test_norm = set(cleaned["test"]["text"].map(normalize_for_dedup))
    val_norm = set(cleaned["validation"]["text"].map(normalize_for_dedup))
    removed_leak_map = {"test": 0, "validation": 0, "train": 0}

    val_keep = ~cleaned["validation"]["text"].map(normalize_for_dedup).isin(test_norm)
    removed_leak_map["validation"] = int((~val_keep).sum())
    cleaned["validation"] = cleaned["validation"].loc[val_keep].reset_index(drop=True)

    held_norm = test_norm | val_norm
    train_keep = ~cleaned["train"]["text"].map(normalize_for_dedup).isin(held_norm)
    removed_leak_map["train"] = int((~train_keep).sum())
    cleaned["train"] = cleaned["train"].loc[train_keep].reset_index(drop=True)

    # Cross-split overlaps after cleaning
    cross_exact: dict[str, int] = {}
    cross_norm: dict[str, int] = {}
    cross_group: dict[str, int] = {}
    cross_near: dict[str, int] = {}
    near_examples: list[dict[str, Any]] = []

    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        pair_key = f"{a}_vs_{b}"
        ta, tb = cleaned[a]["text"].tolist(), cleaned[b]["text"].tolist()
        cross_exact[pair_key] = len(set(ta) & set(tb))
        na = {normalize_for_dedup(x) for x in ta}
        nb = {normalize_for_dedup(x) for x in tb}
        cross_norm[pair_key] = len(na & nb)
        ga = set(cleaned[a]["group_id"].astype(str))
        gb = set(cleaned[b]["group_id"].astype(str))
        cross_group[pair_key] = len(ga & gb)
        n_near, ex = _find_near_duplicate_pairs(ta, tb, threshold=near_dup_threshold, max_examples=5)
        cross_near[pair_key] = n_near
        for item in ex:
            item["pair"] = pair_key
            near_examples.append(item)

    split_audits: dict[str, SplitAudit] = {}
    for split_name in EXPECTED_SPLITS:
        df = cleaned[split_name]
        texts = df["text"].tolist()
        norms = df["text"].map(normalize_for_dedup)
        n_near_within, ex_within = _find_near_duplicate_pairs(
            texts, None, threshold=near_dup_threshold, max_examples=3
        )
        for item in ex_within:
            item["pair"] = f"{split_name}_within"
            near_examples.append(item)

        char_lens = df["text"].str.len().to_numpy(dtype=float)
        word_lens = df["text"].str.split().str.len().to_numpy(dtype=float)
        vc = df["label"].value_counts().to_dict()
        n_rows = len(df)
        split_audits[split_name] = SplitAudit(
            split=split_name,
            raw_rows=raw_counts[split_name],
            cleaned_rows=n_rows,
            removed_missing_or_invalid=removed_invalid_map[split_name],
            removed_within_split_exact_dups=removed_exact_dup_map[split_name],
            removed_cross_split_leakage=removed_leak_map[split_name],
            label_counts={int(k): int(v) for k, v in sorted(vc.items())},
            benign_ratio=round(float(vc.get(0, 0) / max(n_rows, 1)), 4),
            malicious_ratio=round(float(vc.get(1, 0) / max(n_rows, 1)), 4),
            category_counts={str(k): int(v) for k, v in df["category"].value_counts().to_dict().items()},
            source_counts={str(k): int(v) for k, v in df["source"].value_counts().to_dict().items()},
            null_counts=null_counts_map[split_name],
            exact_duplicates_within_split=int(df["text"].duplicated().sum()),
            normalized_duplicates_within_split=int(norms.duplicated().sum()),
            near_duplicates_within_split=n_near_within,
            char_length_stats={
                "min": float(char_lens.min()) if n_rows else 0.0,
                "median": float(np.median(char_lens)) if n_rows else 0.0,
                "mean": round(float(char_lens.mean()), 2) if n_rows else 0.0,
                "p95": round(float(np.percentile(char_lens, 95)), 2) if n_rows else 0.0,
                "max": float(char_lens.max()) if n_rows else 0.0,
            },
            word_length_stats={
                "min": float(word_lens.min()) if n_rows else 0.0,
                "median": float(np.median(word_lens)) if n_rows else 0.0,
                "mean": round(float(word_lens.mean()), 2) if n_rows else 0.0,
                "p95": round(float(np.percentile(word_lens, 95)), 2) if n_rows else 0.0,
                "max": float(word_lens.max()) if n_rows else 0.0,
            },
        )

    report = DatasetAuditReport(
        dataset_repo=DATASET_REPO,
        dataset_config=DATASET_CONFIG,
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        label_mapping=LABEL_MAPPING,
        total_raw_rows=sum(raw_counts.values()),
        total_cleaned_rows=sum(len(df) for df in cleaned.values()),
        splits=split_audits,
        cross_split_exact_overlap=cross_exact,
        cross_split_normalized_overlap=cross_norm,
        cross_split_group_id_overlap=cross_group,
        cross_split_near_duplicate_pairs=cross_near,
        near_duplicate_threshold=near_dup_threshold,
        preprocessing_steps=preprocessing_steps,
        near_duplicate_examples=near_examples[:20],
    )
    return cleaned, report


def save_neuralchemy_dataset(
    splits: dict[str, pd.DataFrame],
    report: DatasetAuditReport,
    out_dir: Path = Path("research/dataset"),
) -> Path:
    """Persist verified Parquet splits and JSON audit summary under ``research/dataset``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for split_name in EXPECTED_SPLITS:
        path = out_dir / f"{split_name}.parquet"
        splits[split_name].to_parquet(path, index=False)
        logger.info("Saved %s (%d rows) to %s", split_name, len(splits[split_name]), path)

    summary_path = out_dir / "dataset_summary.json"
    summary_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    logger.info("Saved dataset audit summary to %s", summary_path)
    return out_dir


def load_neuralchemy_splits(
    dataset_dir: Path = Path("research/dataset"),
) -> dict[str, pd.DataFrame]:
    """Load previously saved Parquet splits from ``research/dataset/``."""
    splits: dict[str, pd.DataFrame] = {}
    for split_name in EXPECTED_SPLITS:
        p = dataset_dir / f"{split_name}.parquet"
        if not p.exists():
            raise FileNotFoundError(
                f"Dataset split not found at {p}. Run scripts/prepare_neuralchemy_dataset.py first."
            )
        splits[split_name] = pd.read_parquet(p)
    return splits


def prepare_neuralchemy_dataset(
    out_dir: Path = Path("research/dataset"),
    offline: bool = False,
    near_dup_threshold: float = 0.95,
) -> tuple[dict[str, pd.DataFrame], DatasetAuditReport]:
    """End-to-end Phase 2 pipeline: download/load -> verify -> clean/audit -> save."""
    raw = load_raw_neuralchemy_splits(offline=offline)
    cleaned, report = clean_and_audit_splits(raw, near_dup_threshold=near_dup_threshold)
    save_neuralchemy_dataset(cleaned, report, out_dir=out_dir)
    return cleaned, report
