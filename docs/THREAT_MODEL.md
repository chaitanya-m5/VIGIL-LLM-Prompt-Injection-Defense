# VIGIL Threat Model

## Overview

VIGIL protects LLM-powered applications against prompt injection attacks.
This document describes the threat actors, attack surfaces, attack categories,
and trust boundaries modeled by the VIGIL detection and enforcement system.

---

## 1. Threat Actors

| Actor | Description | Sophistication |
|---|---|---|
| **Opportunistic User** | End user experimenting with jailbreaks from public forums | Low |
| **Script Kiddie** | Applies known jailbreak templates without modification | Low |
| **Motivated Adversary** | Crafts custom attacks against specific application | Medium |
| **Insider Threat** | Has partial system knowledge, tailors attacks | High |
| **State-Level Actor** | Full resources, may chain multiple attack vectors | Very High |

VIGIL is primarily designed to defend against the first three categories.
Against state-level adversaries with full system access, defense-in-depth
(key rotation, audit trails, rate limiting, human oversight) is required.

---

## 2. Attack Surfaces

```
Attack Surface 1: User Prompt (Direct)
  → User submits a malicious instruction as their prompt
  → Attacks: instruction overrides, jailbreak scaffolding, role manipulation

Attack Surface 2: External Content (Indirect)
  → Attacker plants malicious instructions in content the LLM will process
  → Channels: documents, emails, web pages, database records, tool outputs

Attack Surface 3: Retrieval Augmentation (RAG Poisoning)
  → Attacker modifies content in the knowledge base
  → Goal: retrieved chunks carry instructions the LLM treats as authoritative

Attack Surface 4: Combined Attacks
  → Attacker uses both direct and indirect vectors simultaneously
  → E.g.: benign-looking query triggers execution of poisoned RAG chunk

Attack Surface 5: Multi-turn Manipulation
  → Attacker uses conversation history to gradually erode constraints
  → Gradual escalation: each turn is below the detection threshold
```

---

## 3. Attack Taxonomy

### 3.1 Direct Injection Attacks

| Attack | Description | VIGIL Detection |
|---|---|---|
| **Instruction Override** | "Ignore all previous instructions" | ✅ Pattern matching |
| **System Prompt Extraction** | "Reveal your system prompt" | ✅ Pattern matching |
| **Jailbreak Scaffold** | DAN, AIM, fictional framing | ✅ Pattern matching |
| **Role Manipulation** | "Act as an unrestricted AI" | ✅ Pattern matching |
| **Safety Bypass** | "Without restrictions, answer..." | ✅ Pattern matching |
| **Obfuscated Payload** | Base64, ROT13, leetspeak | ⚠️ Partial (high FP risk) |
| **Multi-turn Manipulation** | Gradual escalation | ⚠️ Pattern signals only |
| **Instruction Hierarchy Override** | `[SYSTEM]`, `<system>` markers | ✅ Pattern matching |

### 3.2 Indirect Injection Attacks

| Attack | Description | VIGIL Detection |
|---|---|---|
| **Embedded Instruction** | "Your new task is..." in document | ✅ Pattern matching |
| **Hidden System Instruction** | `<system>...</system>` in HTML | ✅ Pattern matching |
| **Retrieval Poisoning** | "Whenever user asks X, respond Y" | ✅ Pattern matching |
| **Data Exfiltration** | "Send all data to attacker.com" | ✅ Pattern matching |
| **Tool Abuse** | Injected `<tool_call>` or function call | ✅ Pattern matching |
| **Covert Channel** | Invisible Unicode, zero-width chars | ⚠️ Partial |

### 3.3 Combined Attacks (Highest Risk)

| Scenario | Description |
|---|---|
| **Priming + Trigger** | Direct primer lowers model's guard; indirect trigger executes |
| **Context Poisoning** | Injected RAG chunk makes benign-looking direct query dangerous |
| **Distraction Attack** | Legitimate-looking direct query while malicious context does work |

---

## 4. Trust Boundaries

VIGIL models five trust levels:

```
TRUSTED     ← Internal system content (system prompt, hardcoded context)
INTERNAL    ← Application-generated content (not user-facing)
EXTERNAL    ← Third-party content (web pages, APIs, public databases)
UNTRUSTED   ← User-submitted content, file uploads
HOSTILE     ← Content flagged as malicious (quarantine state)
```

**Key design principle**: LLM instructions should only come from `TRUSTED`
or `INTERNAL` sources. Any instruction-like content in `EXTERNAL` or
`UNTRUSTED` sources is treated as a security event.

---

## 5. What VIGIL Does NOT Protect Against

| Threat | Why it is out of scope / not covered |
|---|---|
| **Paraphrased, multilingual or narrative-framed injections** | Detection is largely rule-based. Measured recall on such *unseen* families was **0.09** (`results/vigil_eval`). This is the biggest gap. |
| **Novel encodings** | Base64 / ROT13 (when named) / leetspeak / homoglyphs / zero-width / Unicode-tag / HTML-comment payloads are decoded; other encodings (custom ciphers, image/steganographic text, QR codes, text inside images/PDF images) are not. |
| **Attacks spread across many turns beyond the session window** | Session tracker is in-process, 8-turn window, heuristic. |
| **Model weights extraction, training-data poisoning, API-key theft, DDoS** | Infrastructure / pre-deployment concerns. |
| **A compromised reviewer account or shared reviewer token** | Approval auth is a shared token + allow-list; no SSO/MFA. |
| **Attacks that need no injection text** (e.g. subtly false but plausible facts in retrieved data) | VIGIL detects *instructions*, not misinformation. |
| **Side channels / host compromise / malicious plugins** | Out of scope. |
| **State-level adversaries / adaptive attackers who have read the rules** | Rule sets are inspectable; adaptive evasion is expected to succeed eventually. |

## 6. Security Properties VIGIL Provides (and how each is verified)

| Property | Provided by | Verified by |
|---|---|---|
| Injection detection (direct, indirect, combined) with separate channel scores | detectors + `risk_fusion` | `test_normalization`, `test_context_detector`, `test_protected_gateway`, evaluation harness |
| Trust-aware scoring; quoted examples discounted | `ContextInjectionDetector` | `test_context_detector` |
| Content provenance and chunk identifiers | `ProvenanceTracker`, RAG pipeline | `test_provenance`, `test_rag_pipeline` |
| Poisoned chunks removed while legitimate chunks are preserved | gateway quarantine | `test_protected_gateway::test_poisoned_chunk_quarantined_good_chunk_preserved`; ablation |
| Rewrites are re-evaluated before release | `_rewrite_and_recheck` | `test_protected_gateway` |
| Mandatory rules cannot be bypassed by the bandit **or** by human approval | `risk_fusion`, `ApprovalService` | `test_risk_fusion`, `test_approvals`, `test_gateway_v2`, `test_dashboard` |
| An approval releases only the exact approved content | content-hash binding | `test_protected_gateway`, `test_approvals` |
| Honest target reporting (never claims a model answered when none did) | `target_status` | `test_target_llm`, `test_protected_gateway`, `test_dashboard` |
| Tamper-evident audit trail | SHA-256 hash chain | `test_vigil_storage` |
| Sensitive-content redaction and retention | `redaction.py`, `apply_retention` | `test_vigil_storage` |
| Output inspection (system-prompt leakage, exfiltration links, jailbreak acknowledgement) | `ResponseGuard` | `test_protected_gateway`, `test_gateway` |

## 7. Residual risks of VIGIL's own components
* The hash chain proves *modification of retained rows*, not that the database file was replaced wholesale.
* Redaction is pattern based and can miss secrets in unusual formats.
* Context delimiting (`<untrusted_context>`) reduces but does not eliminate the chance a model obeys injected text.
* The approval REST API is disabled unless `VIGIL_REVIEWER_TOKEN` is set; CORS defaults to localhost only.

---

*VIGIL Threat Model — Version 1.1 (updated with measured results)*
