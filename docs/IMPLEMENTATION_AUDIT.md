# VIGIL implementation overview

This document describes the current VIGIL codebase. It is a source overview, not a test report or a claim that every optional integration has been exercised against a live service.

## Product scope

VIGIL inspects prompts and untrusted content before an application sends them to an LLM. The project includes direct and indirect injection detectors, six prompt classifiers, risk fusion and policy, a protected gateway, human approvals, document scanning, secure RAG, and SQLite audit records.

## Implemented components

| Component | Location | Role |
|---|---|---|
| Configuration and logging | `src/vigil/config.py`, `logging_config.py` | Load YAML settings, environment overrides, and application logs |
| Direct and indirect detection | `src/vigil/detection/` | Normalize input, detect injection signals, score context using trust levels |
| Risk and policy | `src/vigil/detection/risk_fusion.py`, `src/vigil/guardian/policy.py` | Combine channel risks and select allow, rewrite, escalate, or refuse |
| Prompt classifiers | `src/vigil/detection/ml_classifier.py`, `models/classifiers/` | Load Logistic Regression, Decision Tree, Random Forest, Linear SVM, LightGBM, and DistilBERT artifacts |
| Gateway | `src/vigil/gateway/` | Validate requests, coordinate scanning and policy, optionally forward to a target, inspect responses |
| Human approval | `src/vigil/governance/` | Hold escalated requests for an authorized reviewer |
| Document security and RAG | `src/vigil/context_security/`, `src/vigil/rag/` | Parse, chunk, scan, quarantine, and retrieve content with provenance |
| Persistence | `src/vigil/storage/` | Store events, approvals, quarantine records, and audit-chain entries in SQLite |
| Dashboard and API | `src/vigil/ui/`, `src/vigil/gateway/api.py` | Provide the Streamlit interface and FastAPI endpoints |
| Dataset and model workflows | `src/vigil/data/`, `scripts/`, `src/vigil/cli.py` | Prepare datasets, extract features, train classifiers, and run evaluations |

## Runtime decision flow

1. The gateway validates the request and scans the user prompt and each external or retrieved content chunk.
2. Context chunks that meet the quarantine policy are withheld before request-level risk is calculated.
3. The gateway combines the direct, external, and retrieved-context risks, then applies mandatory rules and configured thresholds.
4. `allow` continues only when forwarding is enabled and a target is configured. `rewrite` sanitizes and re-evaluates. `escalate` creates a pending approval and holds the request. `refuse` blocks it.
5. If a target responds, the response guard checks the output before it is returned.
6. The gateway records the decision, available telemetry, and audit events.

Mandatory rules can force refusal and cannot be bypassed by approval. The default risk thresholds are configured in `config/config.yaml`.

## Classifier training data

The six prompt classifiers are trained from the prepared splits of `neuralchemy/Prompt-injection-dataset` (`core` configuration), under `research/dataset/`. The five classical models consume engineered text features; DistilBERT consumes the text and labels. The fast-lane detector is a separate model trained from JailbreakBench behaviors and configured attack artifacts.

## Operational boundaries

- A target LLM is optional; without one, the gateway can still inspect and decide but cannot generate an answer.
- REST approval decisions require the configured reviewer token. The dashboard has its own reviewer allow-list.
- The default RAG index and multi-turn session state are in memory.
- The model and dataset artifacts under local `models/` and cache directories are not all included in source control.
- Evaluation results are synthetic and should not be read as independent production benchmarks. See `EVALUATION_METHODOLOGY.md` and `LIMITATIONS.md`.

## Useful commands

```bash
python -m vigil.cli serve-ui
python -m vigil.cli serve-gateway --port 8765
python -m vigil.cli prepare-neuralchemy
python -m vigil.cli extract-features
python -m vigil.cli train-classifiers
python -m vigil.cli train-distilbert
python -m vigil.cli evaluate-classifiers
```
