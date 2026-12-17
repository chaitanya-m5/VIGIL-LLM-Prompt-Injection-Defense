# VIGIL research design

## Objective

VIGIL is a research prototype for inspecting direct instructions in user prompts and indirect instructions embedded in external or retrieved content. It combines detection with policy enforcement, quarantine, optional human review, and audit logging.

## Questions this project can investigate

1. How do direct, context-aware, and combined inspection configurations compare on the included synthetic scenarios?
2. How does content trust affect indirect-injection scores and quarantine decisions?
3. How often does chunk-level quarantine preserve benign context while withholding suspicious chunks?
4. What are the costs of policy enforcement, such as benign requests held for review or refused?
5. How do the six trained classifiers compare on the prepared Neuralchemy dataset splits?

## Data and model workflows

- The six prompt classifiers use the `core` configuration of `neuralchemy/Prompt-injection-dataset`. Its upstream train, validation, and test splits are prepared under `research/dataset/`; classical models use text-derived features, and DistilBERT uses the text and labels.
- The fast-lane detector is a separate model trained from JailbreakBench behaviors and configured attack artifacts.
- The gateway also uses rule-based direct and indirect detectors, risk fusion, and policy thresholds. Classifier outputs are one signal in the broader system, not the only decision mechanism.
- The VIGIL gateway evaluation uses deterministic, synthetic scenarios. Classifier evaluation uses the held-out dataset split and reports its metrics separately.

## Evaluation interpretation

The results in `results/vigil_eval/` describe the configured synthetic evaluation, not performance on production traffic. The scenario authors also wrote the rules and templates, so those results are not an independent benchmark. The standard evaluation does not include the fast-lane baseline unless a model directory is supplied with `--baseline-model`.

See [`EVALUATION_METHODOLOGY.md`](EVALUATION_METHODOLOGY.md) for splits, metrics, results, and threats to validity. See [`LIMITATIONS.md`](LIMITATIONS.md) for operational constraints.
