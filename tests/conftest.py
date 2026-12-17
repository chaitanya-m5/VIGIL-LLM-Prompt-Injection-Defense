from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vigil.config import load_config  # noqa: E402


@pytest.fixture
def tmp_cfg(tmp_path, monkeypatch):
    """A config object pointed entirely at a temp directory, so tests never
    touch the real data/models/logs/db on disk.
    """
    for var in (
        "VIGIL_NVIDIA_API_KEY", "VIGIL_NVIDIA_API_KEY_COMMITTEE",
        "VIGIL_NVIDIA_API_KEY_JUDGE", "VIGIL_NVIDIA_API_KEY_DENOISER",
        "VIGIL_DB_PATH",
    ):
        monkeypatch.delenv(var, raising=False)
    (tmp_path / "config").mkdir()
    cfg_yaml = tmp_path / "config" / "config.yaml"
    cfg_yaml.write_text(
        f"""
dataset:
  hf_repo: "JailbreakBench/JBB-Behaviors"
  artifact_methods: ["PAIR"]
  artifact_target_models: ["vicuna-13b-v1.5"]
  raw_dir: "{tmp_path.as_posix()}/data/raw"
  processed_dir: "{tmp_path.as_posix()}/data/processed"
  artifacts_dir: "{tmp_path.as_posix()}/data/artifacts"
  judge_comparison_file: "{tmp_path.as_posix()}/data/raw/judge_comparison_300.csv"
  test_size: 0.2
  val_size: 0.1
  random_seed: 42
fast_lane:
  classifier: "logistic_regression"
  calibration_method: "temperature_scaling"
  score_threshold_flag: 0.35
  score_threshold_block_fast: 0.9
guardian:
  actions: ["pass", "rewrite", "refuse", "escalate"]
  tau_pass: 0.20
  tau_rewrite: 0.55
  tau_escalate: 0.85
  reward_weights:
    alpha_judge_safety: 1.0
    beta_refusal_utility: 0.5
    gamma_escalation_cost: 0.1
    delta_kl: 0.05
  epsilon_explore: 0.0
  learning_rate: 0.05
committee:
  enabled: false
storage:
  db_path: "{tmp_path.as_posix()}/data/vigil_test.db"
logging:
  level: "WARNING"
  log_dir: "{tmp_path.as_posix()}/logs"
  log_file: "vigil_test.log"
""",
        encoding="utf-8",
    )
    return load_config(config_path=cfg_yaml, env_file=tmp_path / ".env")


@pytest.fixture(autouse=True)
def _isolate_global_state(tmp_path_factory, monkeypatch):
    """Safety net: no test may ever read or write the real project database.

    The process-wide config cache is cleared and VIGIL_DB_PATH is pointed at a
    throw-away file, so code paths that call ``get_config()`` (gateway,
    dashboard helpers, evaluation harness) are isolated by default.
    """
    import vigil.config as _config

    db = tmp_path_factory.mktemp("isolated_db") / "isolated.db"
    telemetry_log = tmp_path_factory.mktemp("isolated_telemetry") / "prompt_telemetry.jsonl"
    monkeypatch.setenv("VIGIL_DB_PATH", str(db))
    monkeypatch.setenv("VIGIL_TELEMETRY_LOG", str(telemetry_log))
    monkeypatch.setattr(_config, "_CACHED_CONFIG", None, raising=False)
    yield
    monkeypatch.setattr(_config, "_CACHED_CONFIG", None, raising=False)
