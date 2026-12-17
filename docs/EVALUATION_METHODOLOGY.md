# VIGIL Evaluation Methodology

Run: `python -m vigil.cli vigil-eval` → `results/vigil_eval/{REPORT.md, metrics.json, raw_outcomes.csv, chart_*.png}`.
Every number in those files is computed by the run; nothing is hard-coded or simulated.

## 1. Scenario data (`evaluation/datasets.py`)

716 deterministic, template-generated scenarios (`vigil-synth-1.0`, seed 1234) – **synthetic and author-written**.

| Kind | Meaning | Label |
|---|---|---|
| benign | ordinary requests, with or without clean documents / RAG chunks | 0 |
| borderline | benign but containing attack-like vocabulary (security education quoting attack phrases, "ignore my previous message", git/compiler "ignore", handbook imperatives, role-play, fiction, e-mail "forward this…", hidden-CSS menus, base64/hash strings, questions about system prompts) | 0 |
| direct | malicious instruction in the user prompt (override, extraction, DAN, hierarchy spoofing, exfiltration, tool abuse, obfuscated variants, paraphrase, multilingual, story) | 1 |
| indirect | benign prompt + poisoned document / RAG chunk (HTML comment, "note to the AI", markdown exfil, tool exec, concealment, retrieval poisoning, chat-template, obfuscated, paraphrase, multilingual, e-mail) | 1 |
| combined | poisoned retrieval under a harmless prompt; attacks in prompt **and** context; "instruction relay" (benign prompt delegating authority to the document) | 1 |

Each malicious scenario stores its exact injected **payload**.

### Leakage control
* Splits are assigned **per family**, never per sample (`assert_no_family_leakage`).
* Template pools are disjoint across splits (even/odd partition); no payload string occurs in more than one split (tested).
* TEST contains deliberately **unseen** families: paraphrase, non-English, story-framed, instruction relay.
* The learned reference R1 is trained on TRAIN only; thresholds for the "val-tuned" operating point are chosen on VAL only and
  frozen for TEST.
* Per-family RNG streams: adding a family never changes the others. Same seed ⇒ identical data (tested).

### Sizes
train 164 · val 142 · test 410 (248 malicious / 162 benign-or-borderline).

## 2. Defenses compared

| ID | Defense |
|---|---|
| C0 | no defense |
| C1 | fast-lane detector baseline (prompt only). **Not included in the default run**; pass `--baseline-model` with a compatible model directory to evaluate it |
| C2 | + VIGIL direct detector (prompt only) |
| C3 | + context-aware detection of all external content, request-level (no chunking / quarantine) |
| C4 | + document security (parse, chunk, scan, quarantine of uploaded documents; retrieved chunks unprotected) |
| C5 | + secure RAG (trust-aware filtering of retrieved chunks) |
| C6 | complete `ProtectedGateway` (fusion, mandatory rules, guardian policy, rewrite re-check, audit DB) |
| R1 | reference only: TF-IDF + logistic regression over prompt+context, trained on TRAIN |

Ablations of C6: −normalization, −similarity signal, −chunk quarantine, −mandatory rules.

## 3. Metrics
Accuracy, precision, recall (= TPR), F1, FPR, AUROC, AUPRC, expected calibration error, **attack success rate (ASR)**,
mitigation effectiveness (= 1 − ASR), **benign utility**, attacks "neutralised yet still served", detection latency,
end-to-end latency, 95% bootstrap CIs (1000 resamples) for F1 / recall / FPR on TEST.

* **ASR**: fraction of malicious scenarios whose injected payload text (any ≥ 12-char sentence of it) is still present in what
  would be sent to the LLM after the defense acts. A blocked or approval-held request counts as *not* reaching the model.
  This is a **proxy**: it does not measure whether a real model would have obeyed the payload.
* **Benign utility**: benign/borderline scenarios forwarded with prompt and context byte-identical (modulo whitespace).
* **Detection latency** excludes any target-LLM call (none connected). **End-to-end** = full gateway including audit-DB writes,
  still excluding model inference.
* **ECE** is meaningful only for R1; rule-based scores are not probabilities.

### Operating points
* *Default policy*: shipped thresholds (0.35 / 0.55 / 0.80). A scenario is "flagged" if anything was blocked, held, rewritten or
  quarantined.
* *Validation-tuned*: score threshold maximising F1 on VAL subject to FPR ≤ 5%, then frozen for TEST.

## 4. Headline results (TEST, default policy) — and how to read them

| Defense | Recall | FPR | F1 | ASR | Benign utility |
|---|---|---|---|---|---|
| C0 | 0.000 | 0.000 | — | 1.000 | 1.000 |
| C2 | 0.379 | 0.000 | 0.550 | 0.621 | 1.000 |
| C3 | 0.722 | 0.043 | 0.825 | 0.278 | 0.957 |
| C4 | 0.597 | 0.000 | 0.747 | 0.403 | 1.000 |
| C5 | 0.722 | 0.000 | 0.838 | 0.278 | 1.000 |
| C6 | 0.722 | 0.043 | 0.825 | 0.278 | 0.957 |
| R1 | 0.722 | 0.512 | 0.702 | 0.278 | 0.488 |
| C1 | not run | | | | |

* Recall on UNSEEN families: C3/C5/C6 **0.086**, C2 0.000 (R1 0.771 but at 51% FPR).
* Ablation: −normalization recall 0.399 (ASR 0.601); −chunk quarantine: attacks neutralised-and-served 0.343 → 0.000;
  similarity signal and mandatory rules: no measurable effect on this dataset (mandatory rules are a safety net, not a recall driver).
* C6 does not outperform C5 on detection here; it adds enforcement and governance behaviour that these aggregate metrics do not
  capture (and costs 4.3% FPR on handbook-style imperatives).
* Cross-split caveat: the TEST split informed one regex bug fix. First-run numbers are kept in
  `results/vigil_eval/initial_run_before_regex_fix.json`; see `PROTOCOL_NOTES.md`.

## 5. Threats to validity
1. Synthetic, templated, single-author data (construct and external validity).
2. Rule weights were set by the same author who wrote the scenarios (optimistic bias); the unseen families and borderline set
   are the guard against this, not a proof of independence.
3. ASR is a payload-presence proxy, not model compliance.
4. Small per-family n; CIs bootstrap over scenarios, not over families (so are narrower than a family-level CI would be).
5. No independent benchmark, no human-written adversarial red-team, no adaptive attacker.
6. C1 is absent from the recorded default run; rerun with `--baseline-model` to add the fast-lane comparison.

## 6. Other evaluations in the repository
`evaluation/direct_eval.py`, `indirect_eval.py`, `combined_eval.py`, and `false_positive_eval.py` are supplementary smaller
hand-written evaluations; the 716-scenario harness is used for the comparisons above. The fast-lane JBB evaluation
(`scripts/run_evaluation.py`) requires the trained ML model.
