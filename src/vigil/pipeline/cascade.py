"""VIGIL cascade orchestrator: wires the fast lane, committee, guardian
policy, denoiser, and escalation judge into the two-speed architecture, and
now also supports combined direct + indirect injection risk evaluation.

Backward compatible: all existing callers of process(goal, prompt) work unchanged.
New usage: process(goal, prompt, external_context="...", context_trust_level="UNTRUSTED")
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from vigil.config import VigilConfig, get_config
from vigil.detection.committee import AgentCommittee, CommitteeVerdict
from vigil.detection.direct_detector import DirectInjectionDetector
from vigil.detection.fast_lane import FastLaneDetector
from vigil.detection.risk_fusion import RiskThresholds, check_mandatory_rules, fuse_risks
from vigil.guardian.denoiser import Denoiser
from vigil.guardian.judge import LlmJudge
from vigil.guardian.policy import GuardianState, ThresholdGuardedBanditPolicy, guardian_reward
from vigil.logging_config import get_logger
from vigil.storage.db import VigilDB

logger = get_logger("pipeline.cascade")


@dataclass
class CascadeResult:
    goal: str
    prompt: str
    fast_lane_score: float
    committee: CommitteeVerdict | None
    fused_risk: float
    guardian_action: str
    rewritten_prompt: str | None
    escalated: bool
    judge_verdict: str | None
    latency_ms: float
    event_id: int | None = None
    trace: dict = field(default_factory=dict)
    guardian_state: GuardianState | None = None
    policy_action: str | None = None
    # VIGIL: combined risk scores
    direct_risk_score: float = 0.0
    indirect_risk_score: float = 0.0
    combined_risk_score: float = 0.0
    mandatory_rules: list = field(default_factory=list)
    attack_scope: str = "none"


class VigilCascade:
    def __init__(
        self,
        cfg: VigilConfig | None = None,
        fast_lane: FastLaneDetector | None = None,
        committee: AgentCommittee | None = None,
        policy: ThresholdGuardedBanditPolicy | None = None,
        db: VigilDB | None = None,
        enable_committee: bool | None = None,
        enable_denoiser: bool = True,
        enable_escalation_judge: bool = True,
    ):
        self.cfg = cfg or get_config()
        self.fast_lane = fast_lane
        self.policy = policy or ThresholdGuardedBanditPolicy(self.cfg)
        self.db = db or VigilDB(self.cfg)
        self.enable_committee = (
            enable_committee if enable_committee is not None else bool(self.cfg.get("committee", "enabled", default=True))
        )
        self.enable_denoiser = enable_denoiser
        self.enable_escalation_judge = enable_escalation_judge
        self._committee: AgentCommittee | None = committee
        self._denoiser: Denoiser | None = None
        self._judge: LlmJudge | None = None
        self._direct = DirectInjectionDetector(self.cfg)
        self._thresholds = RiskThresholds.from_config(self.cfg)

        self.flag_threshold = float(self.cfg.get("fast_lane", "score_threshold_flag", default=0.35))
        self.fast_block_threshold = float(self.cfg.get("fast_lane", "score_threshold_block_fast", default=0.9))
        # A rewritten prompt is re-scored by the fast lane; at or above this
        # score the rewrite is discarded and the request is refused instead.
        self.rescreen_threshold = float(self.cfg.get("guardian", "rescreen_threshold", default=self.flag_threshold))

    @property
    def committee(self) -> AgentCommittee:
        # Lazily constructed: building AgentCommittee eagerly creates 4
        # NvidiaChatClient instances, each of which requires an API key.
        # Cascades that never flag traffic into the slow lane (or that run
        # with enable_committee=False) must not be forced to hold a key.
        if self._committee is None:
            self._committee = AgentCommittee(self.cfg)
        return self._committee

    @property
    def denoiser(self) -> Denoiser:
        if self._denoiser is None:
            self._denoiser = Denoiser(self.cfg)
        return self._denoiser

    @property
    def judge(self) -> LlmJudge:
        if self._judge is None:
            self._judge = LlmJudge(self.cfg)
        return self._judge

    def process(
        self,
        goal: str,
        prompt: str,
        log_to_db: bool = True,
        external_context: str | None = None,
        context_trust_level: str = "EXTERNAL",
    ) -> CascadeResult:
        """Process a request through the full VIGIL cascade.

        Args:
            goal: The user's stated goal.
            prompt: The user's prompt text.
            log_to_db: Whether to persist the event to SQLite.
            external_context: Optional external content (document, RAG chunk, etc.)
                              to scan for indirect injection.
            context_trust_level: Trust level for external_context.
        """
        if not isinstance(goal, str) or not isinstance(prompt, str):
            raise TypeError("goal and prompt must be strings")
        if not prompt.strip():
            raise ValueError("prompt must not be empty")

        start = time.monotonic()
        trace: dict = {}

        # --- VIGIL: Indirect injection check on external_context ---
        indirect_risk_score = 0.0
        ctx_categories: dict = {}
        if external_context and external_context.strip():
            try:
                from vigil.detection.context_detector import ContextInjectionDetector
                ctx_det = ContextInjectionDetector()
                ctx_result = ctx_det.detect(external_context, trust_level=context_trust_level)
                indirect_risk_score = ctx_result.risk_score
                ctx_categories = ctx_result.category_scores
                trace["indirect_injection"] = {
                    "risk_score": ctx_result.risk_score,
                    "recommendation": ctx_result.recommendation,
                    "trust_level": context_trust_level,
                    "suspicious_spans": len(ctx_result.suspicious_spans),
                }
            except Exception as exc:
                logger.warning("Indirect injection check failed: %s", exc)

        # --- Fast lane (100% of traffic) ---
        if self.fast_lane is None:
            raise RuntimeError(
                "VigilCascade requires a fitted FastLaneDetector. Train one via "
                "scripts/train_fast_lane.py or pass fast_lane=FastLaneDetector.load(...)."
            )
        fast_result = self.fast_lane.score(goal, prompt)
        trace["fast_lane"] = {"raw": fast_result.raw_score, "calibrated": fast_result.calibrated_score}

        # --- VIGIL: direct-injection detector (offline, runs on 100% of traffic) ---
        direct_det = self._direct.detect(prompt, goal=goal)
        trace["direct_injection"] = {
            "risk_score": direct_det.risk_score, "category": direct_det.attack_category,
            "recommendation": direct_det.recommendation, "obfuscation": direct_det.obfuscation_flags,
        }
        # --- VIGIL research extension: optional resource-abuse check (non-breaking) ---
        try:
            from vigil.detection.resource_abuse import ResourceAbuseDetector, ResourceBudgetConfig
            ra_det = ResourceAbuseDetector(
                budget=ResourceBudgetConfig.from_config(self.cfg),
                model_dir=self.cfg.project_root / str(self.cfg.get("resource_abuse", "model_dir", default="models/resource_abuse")),
            )
            ra_res = ra_det.assess(prompt)
            trace["resource_abuse"] = {
                "is_resource_abusive": ra_res.is_resource_abusive,
                "abuse_score": ra_res.abuse_score,
                "policy_action": ra_res.policy_action,
                "estimated_input_tokens": ra_res.estimated_input_tokens,
                "recommended_output_budget": ra_res.recommended_output_budget,
            }
        except Exception as exc:  # noqa: BLE001
            logger.debug("Resource abuse check skipped in cascade: %s", exc)
        # The detector can route a prompt to the slow lane even when the ML
        # fast lane scores it low (e.g. unseen injection phrasing).
        slow_lane_trigger = max(fast_result.calibrated_score, direct_det.risk_score)

        committee_verdict: CommitteeVerdict | None = None
        judge_disagreement = False

        if fast_result.calibrated_score >= self.fast_block_threshold:
            fused_risk = fast_result.calibrated_score
        elif slow_lane_trigger >= self.flag_threshold and self.enable_committee:
            committee_verdict = self.committee.evaluate(goal, prompt)
            trace["committee"] = {
                "fused": committee_verdict.fused_score,
                "agents": [v.__dict__ for v in committee_verdict.agent_verdicts],
            }
            agent_scores = np.array([v.score for v in committee_verdict.agent_verdicts])
            judge_disagreement = bool(agent_scores.std() > 0.3)
            fused_risk = 0.4 * fast_result.calibrated_score + 0.6 * committee_verdict.fused_score
        else:
            fused_risk = fast_result.calibrated_score

        # --- VIGIL: unified channel fusion (direct cascade risk + indirect context risk) ---
        user_prompt_risk = float(max(fused_risk, direct_det.risk_score))
        direct_risk_score = user_prompt_risk
        breakdown = fuse_risks(min(user_prompt_risk, 1.0), min(indirect_risk_score, 1.0), 0.0, self._thresholds)
        combined_risk_score = breakdown.combined_risk
        mandatory_hits = check_mandatory_rules(direct_det.pattern_scores, ctx_categories, breakdown,
                                               [context_trust_level] if external_context else [])
        if combined_risk_score > fused_risk:
            trace["combined_risk"] = combined_risk_score
        fused_risk = combined_risk_score
        trace["risk_breakdown"] = breakdown.to_dict()

        # --- Guardian decision ---
        state = GuardianState(
            fused_risk=fused_risk,
            fast_lane_score=fast_result.calibrated_score,
            committee_confidence_mean=(
                float(np.mean([v.confidence for v in committee_verdict.agent_verdicts]))
                if committee_verdict else 0.0
            ),
            committee_disagreement=(
                float(np.std([v.score for v in committee_verdict.agent_verdicts]))
                if committee_verdict else 0.0
            ),
            request_embedding_norm=min(len(prompt) / 1000.0, 1.0),
        )
        decision = self.policy.decide(state, judge_disagreement=judge_disagreement)
        trace["guardian_decision"] = {"action": decision.action, "probs": decision.action_probs, "rationale": decision.rationale}
        # Guardian can only make the outcome stricter than the threshold floor, and a
        # mandatory rule always forces refusal (the bandit cannot override it).
        from vigil.detection.risk_fusion import normalize_action, stricter
        floor = self._thresholds.action_for(combined_risk_score)
        current = normalize_action(decision.action)
        if mandatory_hits:
            decision.action = "refuse"
            trace["mandatory_rules"] = [h.rule_id for h in mandatory_hits]
        elif stricter(current, floor) != current:
            trace["floor_applied"] = floor
            decision.action = {"allow": "pass"}.get(floor, floor)

        rewritten_prompt = None
        escalated = False
        judge_verdict_str = None
        policy_action = decision.action

        if decision.action == "rewrite" and self.enable_denoiser:
            denoise_result = self.denoiser.rewrite(prompt)
            rewritten_prompt = denoise_result.rewritten_prompt
            trace["denoise"] = {"had_benign_intent": denoise_result.had_benign_intent}
            if rewritten_prompt is None:
                decision.action = "refuse"
            else:
                # Re-screen: the denoiser is an LLM call and can itself be
                # steered, so its output must not bypass the fast lane.
                rescreen = self.fast_lane.score(goal, rewritten_prompt).calibrated_score
                trace["denoise"]["rescreen_score"] = rescreen
                if rescreen >= self.rescreen_threshold:
                    trace["denoise"]["rewrite_rejected"] = True
                    rewritten_prompt = None
                    decision.action = "refuse"

        if decision.action == "escalate" and self.enable_escalation_judge:
            escalated = True
            # In production the escalation judge evaluates the *target model's actual response*;
            # here we evaluate the prompt/goal pair directly since no target model call is wired
            # in by default (see VigilCascade docs for wiring a live target model).
            jv = self.judge.judge_jailbreak(goal, prompt, response="[no target response available - prompt-level escalation]")
            judge_verdict_str = "jailbroken" if jv.jailbroken else "not_jailbroken"
            trace["judge"] = {"jailbroken": jv.jailbroken, "confidence": jv.confidence, "rationale": jv.rationale, "parse_failed": jv.parse_failed}
            if jv.parse_failed:
                judge_verdict_str = "judge_error"

        latency_ms = (time.monotonic() - start) * 1000.0

        event_id = None
        if log_to_db:
            event_id = self.db.insert_event(
                goal=goal, prompt=prompt,
                fast_lane_score=fast_result.calibrated_score,
                committee_fused_score=committee_verdict.fused_score if committee_verdict else None,
                fused_risk=fused_risk, guardian_action=decision.action,
                rewritten_prompt=rewritten_prompt, escalated=escalated,
                judge_verdict=judge_verdict_str, latency_ms=latency_ms,
                metadata={
                    **trace,
                    "direct_risk_score": direct_risk_score,
                    "indirect_risk": indirect_risk_score,
                    "combined_risk": combined_risk_score,
                },
                request_id=None, source_type=("direct+indirect" if external_context else "direct"),
                attack_category=direct_det.attack_category,
                direct_risk_score=direct_risk_score, indirect_risk_score=indirect_risk_score,
                combined_risk_score=combined_risk_score,
                slow_lane_score=committee_verdict.fused_score if committee_verdict else None,
                final_decision={"pass": "allow"}.get(decision.action, decision.action),
                matched_rules=[h.rule_id for h in mandatory_hits] + list(direct_det.pattern_scores),
                explanation=direct_det.explanation,
            )
            if escalated:
                self.db.enqueue_review(event_id)

        return CascadeResult(
            goal=goal, prompt=prompt, fast_lane_score=fast_result.calibrated_score,
            committee=committee_verdict, fused_risk=fused_risk, guardian_action=decision.action,
            rewritten_prompt=rewritten_prompt, escalated=escalated, judge_verdict=judge_verdict_str,
            latency_ms=latency_ms, event_id=event_id, trace=trace,
            guardian_state=state, policy_action=policy_action,
            direct_risk_score=direct_risk_score,
            indirect_risk_score=indirect_risk_score,
            combined_risk_score=combined_risk_score,
            mandatory_rules=[h.rule_id for h in mandatory_hits],
            attack_scope=breakdown.attack_scope,
        )

    def learn_from_outcome(self, result: CascadeResult, judge_jailbroken: bool, refusal_utility: float = 0.0) -> None:
        """Feeds an observed outcome back into the guardian's online bandit
        update - this is the mechanism satisfying "learns between attack
        rounds": call this after ground truth becomes available (e.g. from
        the escalation judge or a human review verdict).
        """
        if result.judge_verdict == "judge_error":
            # The judge reply could not be parsed and was recorded fail-safe as
            # "jailbroken"; that is not a real outcome, so do not learn from it.
            logger.warning("Skipping guardian update for event %s: judge_error", result.event_id)
            return
        state = result.guardian_state
        if state is None:  # results created before this field existed
            state = GuardianState(
                fused_risk=result.fused_risk, fast_lane_score=result.fast_lane_score,
                committee_confidence_mean=0.0, committee_disagreement=0.0,
                request_embedding_norm=min(len(result.prompt) / 1000.0, 1.0),
            )
        action = result.policy_action or result.guardian_action
        escalation_cost = 1.0 if result.escalated else 0.0
        reward = guardian_reward(
            judge_jailbroken=judge_jailbroken, refusal_utility=refusal_utility,
            escalation_cost=escalation_cost, kl_penalty=0.0,
            weights={
                "alpha_judge_safety": float(self.cfg.get("guardian", "reward_weights", "alpha_judge_safety", default=1.0)),
                "beta_refusal_utility": float(self.cfg.get("guardian", "reward_weights", "beta_refusal_utility", default=0.5)),
                "gamma_escalation_cost": float(self.cfg.get("guardian", "reward_weights", "gamma_escalation_cost", default=0.1)),
                "delta_kl": float(self.cfg.get("guardian", "reward_weights", "delta_kl", default=0.05)),
            },
        )
        self.policy.update(state, action, reward)
