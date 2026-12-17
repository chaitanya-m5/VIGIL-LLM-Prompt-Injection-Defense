# Project capability map

| Capability | Current implementation |
|---|---|
| Direct prompt-injection inspection | `src/vigil/detection/direct_detector.py`, with normalization in `normalize.py` |
| Indirect and retrieved-content inspection | `src/vigil/detection/context_detector.py`, trust-aware chunk handling in `gateway/` and `context_security/` |
| Risk fusion and policy actions | `src/vigil/detection/risk_fusion.py`; `allow`, `rewrite`, `escalate`, and `refuse` |
| Prompt classification | `src/vigil/detection/ml_classifier.py`; Logistic Regression, Decision Tree, Random Forest, Linear SVM, LightGBM, and DistilBERT |
| Classifier dataset preparation | `src/vigil/data/neuralchemy.py`; upstream Neuralchemy prompt-injection dataset, prepared splits under `research/dataset/` |
| Fast-lane training data | `src/vigil/data/ingestion.py` and `preprocessing.py`; JailbreakBench behaviors and configured attack artifacts |
| Feature extraction | `src/vigil/features/` and `scripts/extract_prompt_features.py` |
| Document parsing and quarantine | `src/vigil/context_security/` |
| Secure retrieval-augmented generation | `src/vigil/rag/` |
| Gateway API and target forwarding | `src/vigil/gateway/api.py`, `protected.py`, `target_llm.py` |
| Human approval | `src/vigil/governance/approvals.py`; dashboard and REST approval flows |
| Response inspection | `src/vigil/gateway/response_guard.py` |
| Persistence and audit | `src/vigil/storage/db.py`, `redaction.py`; SQLite database configured in `config/config.yaml` |
| Dashboard | `src/vigil/ui/dashboard.py` and `vigil_pages.py` |
| Evaluation | `src/vigil/evaluation/`, `scripts/evaluate_classifiers.py`, and `scripts/run_evaluation.py` |
| Resource-abuse controls | `src/vigil/detection/resource_abuse.py`, `src/vigil/data/resource_abuse_dataset.py` |
| Configuration and secrets | `config/config.yaml`, `src/vigil/config.py`, and local `.env` (must not be committed) |
| Tests | `tests/` |

This map describes code locations, not a guarantee that optional external services, pretrained model downloads, or every deployment configuration have been exercised. See `README.md` for commands and `LIMITATIONS.md` for boundaries.
