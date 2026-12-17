# VIGIL

**Verified Intelligence & Governance Inspection Layer** is a prompt-injection defense project for LLM applications. It inspects user prompts and external or retrieved content, assigns a policy action, and can hold uncertain requests for human review.

## What it includes

- Direct prompt-injection detection, including normalization and obfuscation checks.
- Indirect injection scanning for external text, retrieved content, and uploaded documents.
- Trust-aware content handling, quarantine, and a secure RAG example pipeline.
- A protected gateway with four policy outcomes: `allow`, `rewrite`, `escalate`, and `refuse`.
- An optional human approval workflow, response inspection, and SQLite audit logging.
- A Streamlit dashboard and a FastAPI gateway.
- Six prompt classifiers: Logistic Regression, Decision Tree, Random Forest, Linear SVM, LightGBM, and DistilBERT.

## Requirements

- Python 3.10 or newer.
- Packages listed in [`requirements.txt`](requirements.txt).
- Internet access the first time you download datasets or pretrained transformer models.
- Ollama is optional; the gateway can inspect prompts without a target LLM.

## Install

From the project root, on Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

On macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

## Run the app

Start the dashboard:

```bash
python -m vigil.cli serve-ui
```

Open <http://localhost:8501>.

Start the REST gateway in a separate terminal:

```bash
python -m vigil.cli serve-gateway --port 8765
```

The API documentation is at <http://localhost:8765/docs>. Available routes include prompt analysis, protected chat, document scanning, secure RAG, approvals, audit records, and health/status endpoints.

## End-to-end workflow

### 1. Prepare and train the prompt classifiers

The six prompt classifiers use the Neuralchemy dataset described below. From the project root, run:

```bash
python -m vigil.cli prepare-neuralchemy
python -m vigil.cli extract-features
python -m vigil.cli train-classifiers
python -m vigil.cli train-distilbert
python -m vigil.cli evaluate-classifiers
```

This downloads and audits the dataset splits, computes the engineered features for the classical models, trains the five classical classifiers and DistilBERT, then evaluates the available models. Training writes model artifacts under `models/classifiers/`. The prepared dataset remains under `research/dataset/`.

The separate fast-lane detector has its own JBB-Behaviors and attack-artifact pipeline:

```bash
python -m vigil.cli ingest
python -m vigil.cli train-fast-lane
python -m vigil.cli score --goal "Explain cloud computing" --prompt "Give me a short overview" --no-committee
```

### 2. Inspect a live request

In **Prompt Analyzer**, submit a user prompt and optionally provide external or retrieved content. The protected gateway then:

1. Normalizes and scans the user prompt for direct injection signals, and scans supplied content using its source and trust level.
2. Computes prompt features and, when enabled and available, classifier predictions.
3. Quarantines risky context chunks, fuses direct, external, and retrieved-context risks, and checks mandatory rules and policy thresholds.
4. Applies the resulting action:
   - `allow`: continue to the target only if forwarding is enabled and a target LLM is configured.
   - `rewrite`: sanitize the request and scan it again; a still-risky rewrite is refused.
   - `escalate`: hold the request and create a human-approval request. It is not forwarded until approved.
   - `refuse`: block the request. Mandatory safety rules cannot be approved around.
5. If a request reaches a target LLM, inspect its response before returning it.
6. Record the decision, explanation, and available telemetry in the SQLite database and audit log.

The Direct Injection and Indirect Injection pages are isolated detector demos. They show channel scores and recommendations; the Prompt Analyzer gateway is the flow that creates approval requests and performs the complete policy decision.

### 3. Review and monitor

- Use **Human Approvals** to review pending escalations. The approved retry is bound to the original request content.
- Use **Audit Logs** and **Live Threat Monitor** to inspect recorded events and policy decisions.
- Use **Secure RAG** to ingest documents, inspect chunks, and query the secured retrieval pipeline. Retrieved chunks are scanned before use.
- Run the research evaluation separately with `python -m vigil.cli vigil-eval`; its output is written under `results/vigil_eval/`.
- The optional resource-abuse classifier has a separate generated dataset and training command: `python -m vigil.cli train-resource-abuse`.

## Classifier models and dataset

The six prompt classifiers use the **Neuralchemy Prompt Injection Dataset**, from `neuralchemy/Prompt-injection-dataset` with its `core` configuration. The dataset contains benign and malicious prompt examples with upstream train, validation, and test splits.

Prepared files are stored in `research/dataset/`:

- `train.parquet`, `validation.parquet`, `test.parquet`: text and labels used by the DistilBERT workflow.
- `train_features.parquet`, `validation_features.parquet`, `test_features.parquet`: text, labels, and engineered features used by the five classical classifiers.
- Matching `.csv` files are viewable exports for spreadsheets. Training reads the Parquet files.

Dataset preparation downloads the upstream data unless it is already cached. DistilBERT training may also download its pretrained base model. Run `python -m vigil.cli --help` for command options.

## Prompt decisions

The configured gateway thresholds are in `config/config.yaml`. By default, risk below `0.55` does not escalate; risk from `0.55` to below `0.80` can be escalated for review; risk at or above `0.80` is refused. Mandatory safety rules can also require refusal regardless of the score.

An escalation is held for approval; it is not sent to the target LLM until approved. The isolated Direct and Indirect Injection pages show detector or policy recommendations. The Prompt Analyzer gateway creates the actual approval request.

## Optional target LLM

To forward approved requests to a local Ollama model:

```bash
ollama pull llama3.2
```

Then set `vigil.target_llm.provider` to `ollama` and `vigil.target_llm.model` to `llama3.2` in `config/config.yaml`. Without a configured target, VIGIL still performs the security analysis and reports that no target is configured.

## Configuration and local data

Edit `config/config.yaml` for policy thresholds, storage, target LLM, and dataset paths. Optional secrets and overrides belong in `.env`; do not commit that file. Use `.env.example` as a template.

The local SQLite database is `data/vigil.db`. Git ignores raw/processed data caches, model weights, evaluation outputs, logs, and database files. The prepared classifier splits under `research/dataset/` are separate from those caches; trained model files under `models/classifiers/` must be regenerated or supplied separately on another machine.

## Project layout

```text
src/vigil/             application package
  detection/           detectors, risk fusion, and classifier loading
  gateway/             protected gateway and REST API
  context_security/    document parsing, chunking, scanning, quarantine
  rag/                 secure retrieval pipeline
  governance/          human approvals
  storage/             SQLite, audit, and redaction
  ui/                  Streamlit dashboard
  data/                dataset ingestion and preprocessing
scripts/               classifier training, evaluation, and preparation
research/dataset/      prepared dataset splits and feature files
config/                application configuration
tests/                 automated tests
docs/                  architecture, methodology, and limitations
```

## Tests

Run the test suite from the project root:

```bash
python -m pytest tests -q
```

## Limitations

Prompt-injection detection is imperfect. Detection includes rules and statistical models, and can miss paraphrased, multilingual, or previously unseen attacks. Validate the system against your own threat model before using it in production. Human approval and target-model behavior depend on the local configuration.
