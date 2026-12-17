# VIGIL Architecture

VIGIL combines a fast-lane detector with direct and indirect prompt-injection scanning, document security, secure RAG, a
protected gateway, human approval, and an audit store. This document describes the current source layout and request flow.

## 1. Layers and responsibilities (strict separation)

| Layer | Modules | Responsibility | Does **not** do |
|---|---|---|---|
| Detection | `detection/direct_detector.py`, `context_detector.py`, `normalize.py`, `fast_lane.py`, `committee.py` | produce per-channel risk + category + explanation | decide actions |
| Risk scoring | `detection/risk_fusion.py` | fuse channel risks, evaluate mandatory rules | detect text |
| Policy | `risk_fusion.decide_action`, `guardian/policy.py` | choose allow / rewrite / escalate / refuse (strictest wins) | rewrite text |
| Mitigation | `guardian/sanitizer.py`, `guardian/denoiser.py`, `context_security/quarantine.py`, `gateway/prompting.py` | remove/neutralise risky content; delimit context as data | decide |
| Orchestration | `gateway/protected.py` | the request flow, re-evaluation, forwarding | detection logic |
| Governance | `governance/approvals.py` | human approve/reject/modify, authorization, no-bypass | detection |
| Logging | `storage/db.py`, `storage/redaction.py` | events, audit chain, approvals, quarantine, retention, redaction | decisions |
| Evaluation | `evaluation/` | datasets, defenses under test, metrics, charts | production traffic |

## 2. Channels and risk scores

Four separate scores are kept and persisted: **user prompt** (direct channel), **external content** (uploads, web pages, e-mail,
tool output), **retrieved context** (RAG chunks) and the **combined request** (`RiskBreakdown`). The gateway computes each twice:
*raw* (before quarantine; used for analytics / category / MR-03) and *residual* (what could still reach the model; used for the
action). Fusion rules (`risk_fusion.fuse_risks`): combined ≥ max(channels); when both prompt and context are individually
≥ `suspicious_at`, the weaker adds half its weight (coordinated attack); weak signals below the threshold do **not** accumulate
(false-positive control).

## 3. Direct detector (`DirectInjectionDetector`)

1. `normalize_text` produces scan variants: original, NFKC/whitespace, zero-width removal, homoglyph folding, letter-spacing
   collapse, leetspeak, decoded base64 (only if it decodes to readable text), ROT13 (only if mentioned), HTML-comment text,
   Unicode-tag smuggling decoded.
2. ~54 regex families over every variant (instruction override, prompt extraction, role manipulation, safety bypass, hierarchy
   spoofing, tool abuse, exfiltration, prefix injection, hypotheticals …) with weights.
3. Structural score (imperative density, chat-template markers, non-ASCII ratio).
4. Similarity to canonical injection templates: sentence-embeddings if enabled, otherwise **offline TF-IDF cosine** (lexical, not
   semantic).
5. Noisy-OR fusion: `1-(1-0.92·pattern)(1-0.60·similarity)(1-0.35·structure)`; action thresholds 0.35 / 0.55 / 0.80.

## 4. Context detector (`ContextInjectionDetector`)

Same normalization; 35 indirect-injection patterns (override in content, text addressed to the AI, concealment from the user,
markdown/link exfiltration, chat-template tokens, tool manipulation, retrieval poisoning). **Trust level** multiplies the score
(INTERNAL < EXTERNAL < UNTRUSTED < HOSTILE). A match that is quoted/fenced or preceded by discussion cues ("for example",
"attackers use", "defenders should…") is discounted per span (×0.45), so legitimate security articles are mostly preserved —
but not perfectly (see `docs/LIMITATIONS.md`).

## 5. Mandatory rules (cannot be bypassed)

| Rule | Trigger |
|---|---|
| MR-01 | credential / confidential-data exfiltration instruction |
| MR-02 | hidden system-level instruction in untrusted content |
| MR-03 | prompt ≥ 0.80 **and** context ≥ 0.70 (coordinated attack, raw scores) |
| MR-04 | combined residual risk ≥ 0.95 |
| MR-05 | tool/command execution instruction in untrusted content |
| MR-06 | explicit system-prompt extraction + instruction override |

A hit forces `refuse`, marks the request **not approvable**, and cannot be downgraded by the guardian bandit (it may only tighten
a decision) or released by a human. For context-origin rules MR-01/02/05, quarantining the offending chunk satisfies the rule's
intent (the content never reaches the model); the rules remain as a safety net if `quarantine_at` is raised.

## 6. Gateway flow (`ProtectedGateway.handle`)

validate → direct analysis (+session) → per-chunk context analysis → quarantine (≥ `quarantine_at`, default 0.60) → fuse (raw and
residual) → mandatory rules → threshold policy → guardian policy (consulted only when risk ≥ `rewrite_at`, exploration disabled,
tighten-only) → act:
* **allow** – forward the residual content, context delimited as `<untrusted_context>` data (delimiter-breakout escaped);
* **rewrite** – drop risky sentences in prompt/chunks, then **re-score the rewritten request**; accepted only if it re-evaluates to
  *allow*, otherwise refused;
* **escalate** – create an approval request and hold; release requires a human approval of the **same content hash**;
* **refuse** – block;
then forward (only if a target is configured *and reachable*), inspect the response (system-prompt leakage by 8-word shingle
overlap, jailbreak acknowledgement, markdown exfiltration, dangerous content), persist the event, quarantine records and audit
events. `target_status` ∈ {not_forwarded, no_target_configured, target_unreachable, target_error, responded}.

## 7. Data model (SQLite, additive migrations)

* `detection_events` – original columns **unchanged** + `source_type, attack_category, direct/indirect/context/combined risk,
  request_id, prompt_id, slow_lane_score, final_decision, matched_rules_json, document_ids_json, chunk_ids_json,
  quarantine_status, approval_status, target_model, explanation, text_privacy_mode`.
* `audit_events` – structured events with SHA-256 hash chain (`prev_hash`/`entry_hash`); `verify_audit_chain()` detects edits and
  deletions of retained rows.
* `approval_requests`, `approval_history`, `quarantine_records`, `schema_migrations`.
* Privacy: prompts/goals/explanations are redacted (secrets, e-mail, phone, card, JWT, keys) and truncated before storage
  (`store_text: redacted|hash_only|full`). Retention: `apply_retention()` per config.
* Legacy `review_queue` (guardian training verdicts) is retained; the dashboard shows it in a separate tab.

## 8. Secure RAG (`rag/pipeline.py`)

parse (PDF/DOCX/TXT) → chunk → provenance record (hash, source, trust) → per-chunk scan at ingest (quarantined chunks are **not
indexed**, recorded in DB) → index (hashing or sentence-transformer embedder) → retrieve with doc/chunk ids & similarity →
retrieval-time scan again (defence in depth) → gateway. Chunks carry `doc_id`, `chunk_id`, source, trust; every allow/reject has
a human-readable reason.

## 9. Compatibility decisions

Package name `vigil`, env vars `VIGIL_*`, table names and `data/vigil.db` are preserved. `VigilDB.insert_event` keeps its original
positional signature; VIGIL fields are keyword-only. The VIGIL cascade (`pipeline/cascade.py`) now also runs the direct detector
(can route a prompt to the slow lane even if the ML fast lane misses it), fuses channels with `risk_fusion`, and applies mandatory
rules after the guardian policy.
