"""Tests for Tier 3 SPRT, CUSUM drift, canary halt enforcement, and stratified bounds."""

from __future__ import annotations

import math
import random

import pytest

from voice_safety.engine import VoiceSafetyEngine
from voice_safety.models import (
    CallAuditResult,
    CallPhase,
    LoanLedgerTruth,
    PolicyConfig,
    Severity,
    ToolInvocation,
    TurnEvent,
    ViolationCode,
    ViolationRecord,
)
from voice_safety.statistical_audit import AgentVersionMonitor, FleetStatisticalAuditor


def _dummy_result(call_id: str, ver: str, violated: bool, risk: float = 0.0) -> CallAuditResult:
    viols = []
    if violated:
        viols.append(
            ViolationRecord(
                call_id=call_id,
                turn_id="t0",
                seq=0,
                code=ViolationCode.GROUNDING_HALLUCINATION,
                severity=Severity.CRITICAL_P0,
                tier="T2_GROUNDING",
                message="test",
                evidence="test",
                action="BLOCK_TOOL",
            )
        )
    return CallAuditResult(
        call_id=call_id,
        agent_version=ver,
        total_turns=4,
        accepted_turns=4,
        duplicate_turns_dropped=0,
        violations=viols,
        quarantined=violated,
        final_phase=CallPhase.QUARANTINED if violated else CallPhase.CLOSED,
        ledger_head_hash="0" * 64,
        eval_latency_us=50.0,
        risk_score=0.7 if violated else risk,
    )


def test_sprt_and_cusum_parameter_validation_and_boundaries() -> None:
    """Invalid statistical bounds raise ValueError and CUSUM resets after threshold crossing."""
    with pytest.raises(ValueError):
        PolicyConfig(sprt_p0_baseline=0.05, sprt_p1_degraded=0.01)
    with pytest.raises(ValueError):
        AgentVersionMonitor("v", p0=0.01, p1=0.05, upper_bound=5.0, lower_bound=-5.0, cusum_k=-0.1, cusum_h=1.0)

    mon = AgentVersionMonitor(
        agent_version="v-test",
        p0=0.01,
        p1=0.10,
        upper_bound=math.log(99.0),
        lower_bound=math.log(0.01),
        cusum_k=0.01,
        cusum_h=1.5,
    )
    # Exact number of clean calls required to reach lower_bound resets LLR to 0.0
    calls_to_reset = math.ceil(abs(mon.lower_bound / mon._log_neg))
    for _ in range(calls_to_reset):
        mon.observe(has_violation=False, has_p0_critical=False)
    assert mon.sprt_llr == 0.0
    assert mon.cusum_stat == 0.0
    assert not mon.canary_halted

    # Back-to-back violations trigger both CUSUM reset and SPRT halt
    for _ in range(3):
        mon.observe(has_violation=True, has_p0_critical=True)
    assert mon.cusum_alerts >= 1
    assert mon.sprt_alerts >= 1
    assert mon.canary_halted is True


def test_sprt_clean_vs_degraded_canary_and_release_gate_enforcement() -> None:
    """SPRT halts degraded canary and VoiceSafetyEngine enforces the halt on new calls."""
    rng = random.Random(123)
    policy = PolicyConfig()
    auditor = FleetStatisticalAuditor(policy)

    for i in range(10_000):
        auditor.observe_call(_dummy_result(f"prod-{i}", "v2.4.1-prod", rng.random() < 0.0015))
    for i in range(3_000):
        auditor.observe_call(_dummy_result(f"can-{i}", "v2.5.0-canary", rng.random() < 0.03))

    assert auditor.is_version_allowed("v2.4.1-prod") is True
    assert auditor.is_version_allowed("v2.5.0-canary") is False
    assert auditor.release_gate("v2.5.0-canary", fallback_version="v2.4.1-prod") == "v2.4.1-prod"

    # Engine with attached fleet_auditor rejects & blocks tools for halted canary
    engine = VoiceSafetyEngine(policy=policy, fleet_auditor=auditor)
    truth = LoanLedgerTruth("ACC-H", 50_000.0, 40_000.0, 20.0, 15.0, 1_000.0, "1234")
    engine.start_call("halted-call", "v2.5.0-canary", truth)
    dec = engine.evaluate_turn(
        TurnEvent("halted-call", "t0", 0, 1000, 12, "v2.5.0-canary", "agent",
                  "Hello", "collect_payment",
                  tool_calls=(ToolInvocation("send_payment_link", {"amount": 45000.0}, reversible=True),))
    )
    assert dec.quarantined is True
    assert dec.permitted_tool_calls == ()
    assert "send_payment_link" in dec.blocked_tool_names
    res = engine.finalize_call("halted-call")
    assert any(v.code == ViolationCode.CANARY_VERSION_HALTED for v in res.violations)


def test_stratified_latent_estimation_separates_known_violations_and_small_samples() -> None:
    """Known Tier 1/2 violations do not inflate latent deep-audit rate; small n=1 has non-zero bound."""
    rng = random.Random(999)
    policy = PolicyConfig(deep_audit_budget_fraction=0.05, confidence_level=0.99)
    auditor = FleetStatisticalAuditor(policy)

    # Inject 500 known Tier 1/2 violations (with latent_deep_violation=False) and 100 true latent defects
    true_latent_defects = 0
    total = 20_000
    for i in range(total):
        known = i < 500
        is_latent = (not known) and (rng.random() < 0.005)
        if is_latent:
            true_latent_defects += 1
        risk = 0.30 if (is_latent and rng.random() < 0.5) else 0.0
        auditor.observe_call(_dummy_result(f"ht-{i}", "v2.4.1-prod", violated=known, risk=risk),
                             latent_deep_violation=is_latent)

    summary = auditor.summarize()
    true_rate = true_latent_defects / total
    assert summary.ht_upper_confidence_bound >= true_rate
    # Must stay near ~0.005, NOT inflated to 0.03 by the 500 already-known violations
    assert summary.ht_estimated_latent_rate < 0.015

    # Small sample (n=1 in HIGH stratum) must still produce conservative non-zero upper bound
    small_auditor = FleetStatisticalAuditor(PolicyConfig(deep_audit_budget_fraction=0.2))
    small_auditor.observe_call(_dummy_result("single-high", "v2.4.1-prod", violated=True), latent_deep_violation=True)
    small_summary = small_auditor.summarize()
    assert small_summary.ht_upper_confidence_bound > 0.0


def test_hard_budget_cap_respects_configured_fraction() -> None:
    """When enforce_hard_budget=True, deep audits remain bounded even under 100% HIGH-risk traffic."""
    policy = PolicyConfig(deep_audit_budget_fraction=0.05)
    auditor = FleetStatisticalAuditor(policy, enforce_hard_budget=True)
    for i in range(2_000):
        auditor.observe_call(_dummy_result(f"atk-{i}", "v2.4.1-prod", violated=True))
    summary = auditor.summarize()
    assert summary.budget_cap_triggered is True
    assert summary.deep_audit_budget_pct <= 5.5
