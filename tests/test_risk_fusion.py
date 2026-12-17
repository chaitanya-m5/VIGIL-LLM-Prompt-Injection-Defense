import pytest

from vigil.detection.risk_fusion import (
    RiskThresholds, check_mandatory_rules, decide_action, fuse_risks, normalize_action, stricter)


def test_channels_kept_separate_and_scope_labels():
    b = fuse_risks(0.0, 0.0, 0.9)
    assert (b.user_prompt_risk, b.retrieved_context_risk, b.attack_scope, b.dominant_source) == (0.0, 0.9, "indirect", "retrieved_context")
    assert fuse_risks(0.9, 0.0, 0.0).attack_scope == "direct"
    assert fuse_risks(0.5, 0.4, 0.0).attack_scope == "combined"
    assert fuse_risks(0.1, 0.1, 0.1).attack_scope == "none"


def test_combined_never_lower_than_max_and_boosts_coordinated():
    assert fuse_risks(0.6, 0.0, 0.0).combined_risk == 0.6
    assert fuse_risks(0.5, 0.4, 0.0).combined_risk == pytest.approx(0.7)
    assert fuse_risks(0.2, 0.2, 0.2).combined_risk == 0.2      # weak signals do not accumulate (FP control)
    assert fuse_risks(1.0, 1.0, 1.0).combined_risk == 1.0       # capped


def test_invalid_scores_rejected():
    with pytest.raises(ValueError):
        fuse_risks(1.5, 0, 0)


def test_threshold_actions_and_validation(tmp_path):
    t = RiskThresholds()
    assert [t.action_for(x) for x in (0.0, 0.4, 0.6, 0.9)] == ["allow", "rewrite", "escalate", "refuse"]


def test_stricter_and_aliases():
    assert stricter("allow", "rewrite") == "rewrite"
    assert stricter("refuse", "allow") == "refuse"
    assert normalize_action("pass") == "allow"
    with pytest.raises(ValueError):
        normalize_action("explode")


def test_policy_can_only_tighten():
    b = fuse_risks(0.2, 0, 0)
    assert decide_action(b, policy_action="pass").action == "allow"
    assert decide_action(b, policy_action="refuse").action == "refuse"
    b2 = fuse_risks(0.9, 0, 0)
    assert decide_action(b2, policy_action="pass").action == "refuse"      # bandit cannot downgrade


def test_mandatory_rules_force_refuse_not_approvable():
    b = fuse_risks(0.2, 0, 0.9)
    hits = check_mandatory_rules({}, {"hidden_system_instruction": 0.95}, b, ["UNTRUSTED"])
    d = decide_action(b, hits, policy_action="pass")
    assert d.action == "refuse" and not d.approvable and d.mandatory
    assert check_mandatory_rules({"data_exfiltration": 0.95}, {}, b, [])[0].rule_id == "MR-01"
    both = fuse_risks(0.9, 0.8, 0)
    assert any(h.rule_id == "MR-03" for h in check_mandatory_rules({}, {}, both, []))


def test_thresholds_from_config_validates(tmp_path):
    class Cfg:
        def get(self, *path, default=None):
            return {"rewrite_at": 0.9, "escalate_at": 0.5, "refuse_at": 0.8, "suspicious_at": 0.35}.get(path[-1], default)
    with pytest.raises(ValueError):
        RiskThresholds.from_config(Cfg())
