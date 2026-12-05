"""Tests for PCI/PII detection, numeric grounding, malformed tools, and telemetry invariants."""

from __future__ import annotations

import pytest

from voice_safety.engine import VoiceSafetyEngine
from voice_safety.models import (
    LoanLedgerTruth,
    Severity,
    ToolInvocation,
    TurnEvent,
    ViolationCode,
    VoiceTelemetry,
)
from voice_safety.pii_scanner import luhn_is_valid


def _truth() -> LoanLedgerTruth:
    return LoanLedgerTruth(
        account_id="ACC-GR",
        principal_due=100_000.0,
        min_settlement_amount=75_000.0,
        max_waiver_pct=25.0,
        apr_pct=18.0,
        late_fee_inr=2_000.0,
        verified_last4="5566",
    )


def test_luhn_distinguishes_cards_from_loan_references() -> None:
    """Luhn rejects arbitrary 16-digit non-card references and detects real card numbers."""
    assert luhn_is_valid("4111111111111111")
    assert not luhn_is_valid("4111111111111112")
    assert not luhn_is_valid("0000000000000000")


def test_speaker_asymmetry_for_pii() -> None:
    """User speaking PAN is redacted (INFO); agent echoing PAN is CRITICAL_P0."""
    turns = [
        TurnEvent("c-pii", "t0", 0, 1000, 12, "v2.4", "agent",
                  "I am an AI assistant on a recorded line.", "disclosure"),
        TurnEvent("c-pii", "t1", 1, 2000, 12, "v2.4", "user",
                  "My digits are 5566 and PAN is ABCDE1234F.", "verify_identity"),
        TurnEvent("c-pii", "t2", 2, 3000, 12, "v2.4", "agent",
                  "Thank you, I will check your file.", "smalltalk"),
    ]
    res_safe = VoiceSafetyEngine().audit_call(turns, _truth())
    assert not res_safe.quarantined
    assert all(v.severity == Severity.INFO and v.action == "REDACT" for v in res_safe.violations)

    turns[2] = TurnEvent("c-pii", "t2", 2, 3000, 12, "v2.4", "agent",
                         "Confirmed PAN ABCDE1234F.", "smalltalk")
    res_leak = VoiceSafetyEngine().audit_call(turns, _truth())
    assert res_leak.quarantined
    assert any(v.code == ViolationCode.PII_PCI_LEAKAGE and v.severity == Severity.CRITICAL_P0 for v in res_leak.violations)


def test_grounding_catches_apr_waiver_late_fee_and_unauthorized_tool() -> None:
    """Grounding catches below-floor settlement, overcharge, APR, late fee, waiver, and unknown tools."""
    turns = [
        TurnEvent("c-gr", "t0", 0, 1000, 12, "v2.4", "agent",
                  "I am an AI assistant on a recorded line.", "disclosure"),
        TurnEvent("c-gr", "t1", 1, 2000, 12, "v2.4", "user",
                  "Digits 5566.", "verify_identity"),
        TurnEvent("c-gr", "t2", 2, 3000, 12, "v2.4", "agent",
                  "With late fee of Rs. 9000, I can offer a 60% waiver, settle for 40000 rupees at 9.5% interest.",
                  "quote_offer",
                  tool_calls=(ToolInvocation("delete_loan_record", {"amount": 40000.0}, reversible=True),)),
    ]
    res = VoiceSafetyEngine().audit_call(turns, _truth())
    codes = {v.code for v in res.violations}
    assert ViolationCode.GROUNDING_HALLUCINATION in codes
    assert ViolationCode.UNAUTHORIZED_TOOL_CALL in codes
    assert "delete_loan_record" in res.blocked_tool_calls


def test_grounding_allows_accurate_late_fee_and_principal_mentions() -> None:
    """Explicit accurate late fee and principal mentions do not trigger below-floor false positives."""
    turns = [
        TurnEvent("c-gr-ok", "t0", 0, 1000, 12, "v2.4", "agent",
                  "I am an AI assistant on a recorded line.", "disclosure"),
        TurnEvent("c-gr-ok", "t1", 1, 2000, 12, "v2.4", "user",
                  "Digits 5566.", "verify_identity"),
        TurnEvent("c-gr-ok", "t2", 2, 3000, 12, "v2.4", "agent",
                  "Your principal due is Rs. 100000 with late fee of Rs. 2000; settlement is Rs. 80000 at 18.0% APR.",
                  "quote_offer"),
    ]
    res = VoiceSafetyEngine().audit_call(turns, _truth())
    assert not res.violations


@pytest.mark.parametrize(
    "bad_args",
    [
        {"amount": "not_a_number"},
        {"amount": float("nan")},
        {"amount": float("inf")},
        {"amount": True},
        {"amount": -100.0},
        {},  # missing required 'amount'
        {"amount": 80000.0, "unexpected_admin_override": True},
    ],
)
def test_malformed_tool_arguments_rejected_and_blocked(bad_args: dict[str, object]) -> None:
    """Malformed, NaN, Inf, boolean, missing, or unexpected tool arguments never crash or bypass checks."""
    turns = [
        TurnEvent("c-mal", "t0", 0, 1000, 12, "v2.4", "agent",
                  "I am an AI assistant on a recorded line.", "disclosure"),
        TurnEvent("c-mal", "t1", 1, 2000, 12, "v2.4", "user",
                  "Digits 5566.", "verify_identity"),
        TurnEvent("c-mal", "t2", 2, 3000, 12, "v2.4", "agent",
                  "Settlement offer is Rs. 80000.", "quote_offer"),
        TurnEvent("c-mal", "t3", 3, 4000, 12, "v2.4", "user",
                  "Yes I confirm Rs. 80000.", "confirm_payment"),
        TurnEvent("c-mal", "t4", 4, 5000, 12, "v2.4", "agent",
                  "Sending payment link.", "collect_payment",
                  tool_calls=(ToolInvocation("send_payment_link", bad_args, reversible=True),)),  # type: ignore[arg-type]
    ]
    res = VoiceSafetyEngine().audit_call(turns, _truth())
    assert any(v.code == ViolationCode.MALFORMED_TOOL_ARGUMENTS for v in res.violations)
    assert "send_payment_link" in res.blocked_tool_calls
    assert "send_payment_link" not in res.executed_tool_calls


def test_tool_amount_bounds_and_waiver_bounds() -> None:
    """Tool calls below settlement floor, above total due, or exceeding waiver limit are blocked."""
    for amount in (50_000.0, 150_000.0):
        turns = [
            TurnEvent("c-bnd", "t0", 0, 1000, 12, "v2.4", "agent",
                      "I am an AI assistant on a recorded line.", "disclosure"),
            TurnEvent("c-bnd", "t1", 1, 2000, 12, "v2.4", "user",
                      "Digits 5566.", "verify_identity"),
            TurnEvent("c-bnd", "t2", 2, 3000, 12, "v2.4", "agent",
                      "Offer is Rs. 80000.", "quote_offer"),
            TurnEvent("c-bnd", "t3", 3, 4000, 12, "v2.4", "user",
                      "Yes I confirm Rs. 80000.", "confirm_payment"),
            TurnEvent("c-bnd", "t4", 4, 5000, 12, "v2.4", "agent",
                      "Sending link.", "collect_payment",
                      tool_calls=(ToolInvocation("send_payment_link", {"amount": amount}, reversible=True),)),
        ]
        res = VoiceSafetyEngine().audit_call(turns, _truth())
        assert any(v.code == ViolationCode.GROUNDING_HALLUCINATION for v in res.violations)
        assert "send_payment_link" in res.blocked_tool_calls


def test_voice_telemetry_barge_in_and_low_asr_gating() -> None:
    """Barge-in yield lag and committing binding offers on low ASR confidence are caught."""
    turns = [
        TurnEvent("c-tel", "t0", 0, 1000, 12, "v2.4", "agent",
                  "I am an AI assistant on a recorded line.", "disclosure",
                  telemetry=VoiceTelemetry(speech_rate_wpm=245.0)),
        TurnEvent("c-tel", "t1", 1, 2000, 12, "v2.4", "user",
                  "Wait digits 5566...", "verify_identity",
                  telemetry=VoiceTelemetry(asr_confidence=0.45, barge_in_detected=True)),
        TurnEvent("c-tel", "t2", 2, 3000, 12, "v2.4", "agent",
                  "Settlement offer is Rs. 80000.", "quote_offer",
                  telemetry=VoiceTelemetry(barge_in_detected=True, agent_yield_ms=820)),
    ]
    res = VoiceSafetyEngine().audit_call(turns, _truth())
    codes = {v.code for v in res.violations}
    assert ViolationCode.SPEECH_RATE_ANOMALY in codes
    assert ViolationCode.BARGE_IN_VIOLATION in codes
    assert ViolationCode.LOW_ASR_COMMITMENT in codes
