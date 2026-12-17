# VIGIL implementation status and next steps

This page tracks the current project scope. The end-user workflow and setup instructions are in the [README](../README.md).

## Current implementation

| Area | Status | Main location |
|---|---|---|
| Direct prompt-injection detection and normalization | Implemented | `src/vigil/detection/direct_detector.py`, `normalize.py` |
| Indirect content scanning and trust levels | Implemented | `src/vigil/detection/context_detector.py` |
| Risk fusion, mandatory rules, and four policy actions | Implemented | `src/vigil/detection/risk_fusion.py`, `guardian/` |
| Six prompt classifiers and training workflows | Implemented; model artifacts are local | `src/vigil/detection/ml_classifier.py`, `scripts/`, `models/classifiers/` |
| Document scanning and quarantine | Implemented | `src/vigil/context_security/` |
| Secure RAG workflow | Implemented; default index is in memory | `src/vigil/rag/` |
| Protected REST gateway and optional target forwarding | Implemented | `src/vigil/gateway/` |
| Human approval and audit storage | Implemented | `src/vigil/governance/`, `src/vigil/storage/` |
| Streamlit dashboard | Implemented | `src/vigil/ui/` |
| Synthetic evaluation and classifier evaluation | Implemented | `src/vigil/evaluation/`, `scripts/` |

## Known constraints

- Detection can miss unseen, paraphrased, multilingual, or story-framed attacks and can flag benign text.
- The dashboard's isolated Direct and Indirect Injection pages display detector recommendations; approval requests are created by the protected gateway flow.
- The default installation has no target LLM configured. Ollama or another supported target must be configured to generate responses.
- RAG indexing and session tracking are in-memory by default.
- The research evaluation uses synthetic scenarios, not an independent production benchmark. See [evaluation methodology](EVALUATION_METHODOLOGY.md) and [limitations](LIMITATIONS.md).

## Possible future work

- Evaluate against independent benchmarks and human-written red-team prompts.
- Improve multilingual and paraphrase robustness and measure false positives across application-specific traffic.
- Add persistent, shared RAG indexing and multi-worker session state.
- Add stronger reviewer identity and access management for deployments that require it.
- Document and validate deployment settings for a production target LLM.

These are follow-up opportunities; they are not required to run the current local dashboard and gateway.
