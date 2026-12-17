# Limitations and assumptions

VIGIL is a research prototype. It can reduce prompt-injection risk, but it cannot guarantee that every malicious instruction will be detected or safely handled.

## Detection and classification

- Direct and indirect detectors use patterns, normalization, engineered features, and configured thresholds. New phrasing, multilingual content, paraphrases, and attacks hidden in ordinary-looking instructions can evade them.
- Benign security discussions, quoted examples, and imperative text can still be flagged. Risk scores and classifier confidence are model signals, not proof that content is safe or malicious.
- The six prompt classifiers depend on the prepared training data and local model artifacts. Their evaluation on a held-out dataset does not establish performance on a different application or user population.
- The gateway's `allow`, `rewrite`, `escalate`, or `refuse` decision combines multiple signals and policies. Looking at an isolated detector page does not exercise the complete gateway or create an approval request.

## Evaluation

- The VIGIL gateway evaluation uses synthetic, author-written scenarios. It is not an independent benchmark or a substitute for a deployment-specific red-team evaluation.
- One regex correction was made after inspecting the test split, so the reported results are not fully blind. The details are documented in `results/vigil_eval/PROTOCOL_NOTES.md`.
- Attack-success rate in the synthetic evaluation measures whether payload text would reach the target, not whether a real LLM would obey it.
- The default gateway evaluation omits the fast-lane baseline unless a trained model directory is explicitly supplied.

See [`EVALUATION_METHODOLOGY.md`](EVALUATION_METHODOLOGY.md) for the exact protocol and reported results.

## Runtime and deployment

- No target LLM is configured by default. Without one, the gateway can inspect and decide but cannot generate a response.
- NVIDIA-backed committee, judge, or denoiser functionality requires valid credentials and network access. A local Ollama target must be installed and configured separately.
- The default RAG index and multi-turn session tracking are in memory and are lost when the process stops. They are not shared between multiple workers.
- PDF inspection extracts text; it does not analyze text embedded in images or guarantee detection of every hidden-content technique. DOCX/PDF parsing also depends on the optional parser packages.
- Human-approval authentication uses configured reviewer identities in the dashboard and a shared token for the REST API. It does not provide SSO, MFA, or a full role-based access-control system.
- Secret and personal-data redaction is pattern-based and best effort, not a complete DLP system. Review storage and retention settings before using real sensitive data.
- Threat intelligence is local analysis of recorded events, not a live external threat feed.

## Safe use

Test the full gateway with your own prompts, documents, target model, and policy thresholds before deployment. Keep `.env`, databases, and any sensitive prompts out of public repositories. Review approval and audit settings for the environment where the system will run.
