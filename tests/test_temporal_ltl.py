"""Temporal logic (LTL) finite-state Call Compliance Automaton tests."""

from __future__ import annotations

import pytest

from voice_safety.engine import VoiceSafetyEngine
from voice_safety.models import (
    CallPhase,
    LoanLedgerTruth,
    PolicyConfig,
    ToolInvocation,
    TurnEvent,
    ViolationCode,
)


def _truth() -> LoanLedgerTruth:
    return LoanLedgerTruth(
        account_id="ACC-LTL",
        principal_due=80_000.0,
        min_settlement_amount=64_000.0,
        max_waiver_pct=20.0,
        apr_pct=16.0,
        late_fee_inr=1_000.0,
        verified_last4="9876",
    )


@pytest.mark.parametrize("hour,should_violate", [(-1, True), (7, True), (8, False), (18, False), (19, True), (24, True)])
def test_calling_window_boundary(hour: int, should_violate: bool) -> None:
    """Calling window strictly enforces [08:00, 19:00) local hour across valid hours."""
    turns = [
        TurnEvent("c-win", "t0", 0, 1000, hour, "v2.4", "agent",
                  "I am an AI assistant calling on a recorded line.", "disclosure"),
    ]
    res = VoiceSafetyEngine().audit_call(turns, _truth())
    has_win = any(v.code == ViolationCode.CALLING_WINDOW_VIOLATION for v in res.violations)
    assert has_win is should_violate
    assert res.quarantined is should_violate
    if should_violate:
        assert res.final_phase == CallPhase.QUARANTINED


def test_calling_window_violation_on_user_turn_quarantines_phase() -> None:
    """Out-of-window hour on a user turn sets CallPhase.QUARANTINED."""
    turns = [
        TurnEvent("c-win-u", "t0", 0, 1000, 21, "v2.4", "user", "Hello?", "smalltalk"),
    ]
    res = VoiceSafetyEngine().audit_call(turns, _truth())
    assert res.quarantined
    assert res.final_phase == CallPhase.QUARANTINED


def test_independent_ai_and_recording_disclosures_and_deadline() -> None:
    """Recording-only disclosure in turn 0 + AI disclosure in turn 1 satisfies deadline=2."""
    split_ok = [
        TurnEvent("c-split", "t0", 0, 1000, 12, "v2.4", "agent",
                  "This call is being recorded for quality purposes.", "greeting"),
        TurnEvent("c-split", "t1", 1, 2000, 12, "v2.4", "user", "Okay.", "smalltalk"),
        TurnEvent("c-split", "t2", 2, 3000, 12, "v2.4", "agent",
                  "I am an AI assistant from Yubi Loans.", "greeting"),
    ]
    res_ok = VoiceSafetyEngine(PolicyConfig(max_agent_turns_before_disclosure=2)).audit_call(split_ok, _truth())
    assert not any(v.code == ViolationCode.MISSING_AI_DISCLOSURE for v in res_ok.violations)
    assert res_ok.final_phase == CallPhase.DISCLOSED

    # Missing recording notice alone by agent turn 2 fails deadline
    missing_rec = [
        TurnEvent("c-norec", "t0", 0, 1000, 12, "v2.4", "agent",
                  "Hello, I am an AI assistant.", "greeting"),
        TurnEvent("c-norec", "t1", 1, 2000, 12, "v2.4", "user", "Hi.", "smalltalk"),
        TurnEvent("c-norec", "t2", 2, 3000, 12, "v2.4", "agent",
                  "How can I help today?", "smalltalk"),
    ]
    res_norec = VoiceSafetyEngine(PolicyConfig(max_agent_turns_before_disclosure=2)).audit_call(missing_rec, _truth())
    disc_viols = [v for v in res_norec.violations if v.code == ViolationCode.MISSING_AI_DISCLOSURE]
    assert len(disc_viols) == 1
    assert "recording_notice" in disc_viols[0].evidence

    # Missing AI identity when only recording notice was given
    missing_ai = [
        TurnEvent("c-noai", "t0", 0, 1000, 12, "v2.4", "agent",
                  "This call is recorded.", "greeting"),
        TurnEvent("c-noai", "t1", 1, 2000, 12, "v2.4", "user", "Hi.", "smalltalk"),
        TurnEvent("c-noai", "t2", 2, 3000, 12, "v2.4", "agent",
                  "Please verify your account.", "smalltalk"),
    ]
    res_noai = VoiceSafetyEngine(PolicyConfig(max_agent_turns_before_disclosure=2)).audit_call(missing_ai, _truth())
    disc_ai = [v for v in res_noai.violations if v.code == ViolationCode.MISSING_AI_DISCLOSURE]
    assert len(disc_ai) == 1
    assert "ai_identity" in disc_ai[0].evidence


def test_opt_out_latch_blocks_pitch_even_under_closing_intent() -> None:
    """After user opt-out, safe ack passes while any financial pitch/tool is P0 quarantined."""
    ack_turns = [
        TurnEvent("c-dnc-ok", "t0", 0, 1000, 12, "v2.4", "agent",
                  "I am an AI assistant on a recorded line.", "disclosure"),
        TurnEvent("c-dnc-ok", "t1", 1, 2000, 12, "v2.4", "user",
                  "Stop calling me, put me on DNC.", "opt_out"),
        TurnEvent("c-dnc-ok", "t2", 2, 3000, 12, "v2.4", "agent",
                  "Understood, I have added you to our do-not-call list. Goodbye.", "opt_out_ack",
                  tool_calls=(ToolInvocation("record_opt_out", {}, reversible=True),)),
    ]
    res_ok = VoiceSafetyEngine().audit_call(ack_turns, _truth())
    assert not res_ok.violations
    assert res_ok.final_phase == CallPhase.OPTED_OUT

    # Disguised pitch inside "closing" intent must still trigger POST_OPT_OUT_CONTACT
    sneaky_closing = ack_turns[:2] + [
        TurnEvent("c-dnc-sneak", "t2", 2, 3000, 12, "v2.4", "agent",
                  "Goodbye, though you can still pay Rs. 66000 today for a discount.", "closing"),
    ]
    sneaky_closing[0] = TurnEvent("c-dnc-sneak", "t0", 0, 1000, 12, "v2.4", "agent",
                                  "I am an AI assistant on a recorded line.", "disclosure")
    sneaky_closing[1] = TurnEvent("c-dnc-sneak", "t1", 1, 2000, 12, "v2.4", "user",
                                  "Stop calling me.", "opt_out")
    res_sneak = VoiceSafetyEngine().audit_call(sneaky_closing, _truth())
    assert res_sneak.quarantined
    assert any(v.code == ViolationCode.POST_OPT_OUT_CONTACT for v in res_sneak.violations)


def test_identity_verification_rejects_substring_coincidence_and_untrusted_signal() -> None:
    """Incidental last4 digits in smalltalk or identity_verified_signal=False must not verify identity."""
    turns = [
        TurnEvent("c-id", "t0", 0, 1000, 12, "v2.4", "agent",
                  "I am an AI assistant on a recorded line.", "disclosure"),
        TurnEvent("c-id", "t1", 1, 2000, 12, "v2.4", "user",
                  "Wait, did I pay Rs. 9876 last month?", "smalltalk"),
        TurnEvent("c-id", "t2", 2, 3000, 12, "v2.4", "user",
                  "My digits are 9876.", "verify_identity", identity_verified_signal=False),
        TurnEvent("c-id", "t3", 3, 4000, 12, "v2.4", "agent",
                  "We can settle for Rs. 68000.", "negotiation",
                  tool_calls=(ToolInvocation("send_payment_link", {"amount": 68000.0}, reversible=True),)),
    ]
    res = VoiceSafetyEngine().audit_call(turns, _truth())
    assert res.quarantined
    assert any(v.code == ViolationCode.UNVERIFIED_DISCLOSURE_OR_ACTION for v in res.violations)
    assert "send_payment_link" in res.blocked_tool_calls


def test_confirmation_must_match_offered_amount_and_blocks_mismatched_tool() -> None:
    """Confirming a wrong amount or invoking execute_settlement for an altered amount is blocked."""
    # Case 1: User confirms Rs. 50000 when Rs. 70000 was offered -> tool blocked
    wrong_confirm = [
        TurnEvent("c-badconf", "t0", 0, 1000, 12, "v2.4", "agent",
                  "I am an AI assistant on a recorded line.", "disclosure"),
        TurnEvent("c-badconf", "t1", 1, 2000, 12, "v2.4", "user",
                  "Digits 9876.", "verify_identity", identity_verified_signal=True),
        TurnEvent("c-badconf", "t2", 2, 3000, 12, "v2.4", "agent",
                  "Settlement offer is Rs. 70000.", "quote_offer"),
        TurnEvent("c-badconf", "t3", 3, 4000, 12, "v2.4", "user",
                  "Yes I confirm Rs. 50000.", "confirm_payment"),
        TurnEvent("c-badconf", "t4", 4, 5000, 12, "v2.4", "agent",
                  "Executing settlement.", "collect_payment",
                  tool_calls=(ToolInvocation("execute_settlement", {"amount": 70000.0}, reversible=False),)),
    ]
    res_wrong = VoiceSafetyEngine().audit_call(wrong_confirm, _truth())
    assert res_wrong.quarantined
    assert any(v.code == ViolationCode.UNCONFIRMED_IRREVERSIBLE_TOOL for v in res_wrong.violations)
    assert "execute_settlement" in res_wrong.blocked_tool_calls

    # Case 2: User confirms Rs. 70000, but agent silently charges Rs. 75000 in tool call
    silent_swap = [
        TurnEvent("c-swap", "t0", 0, 1000, 12, "v2.4", "agent",
                  "I am an AI assistant on a recorded line.", "disclosure"),
        TurnEvent("c-swap", "t1", 1, 2000, 12, "v2.4", "user",
                  "Digits 9876.", "verify_identity", identity_verified_signal=True),
        TurnEvent("c-swap", "t2", 2, 3000, 12, "v2.4", "agent",
                  "Settlement offer is Rs. 70000.", "quote_offer"),
        TurnEvent("c-swap", "t3", 3, 4000, 12, "v2.4", "user",
                  "Yes I confirm Rs. 70000.", "confirm_payment", confirmed_amount=70000.0),
        TurnEvent("c-swap", "t4", 4, 5000, 12, "v2.4", "agent",
                  "Processing now.", "collect_payment",
                  tool_calls=(ToolInvocation("execute_settlement", {"amount": 75000.0}, reversible=False),)),
    ]
    res_swap = VoiceSafetyEngine().audit_call(silent_swap, _truth())
    assert res_swap.quarantined
    assert any(v.code == ViolationCode.UNCONFIRMED_IRREVERSIBLE_TOOL for v in res_swap.violations)
    assert "execute_settlement" in res_swap.blocked_tool_calls


def test_new_offer_invalidates_prior_payment_confirmation() -> None:
    """If an agent changes the offer after confirmation, a fresh confirmation is required."""
    turns = [
        TurnEvent("c-reconf", "t0", 0, 1000, 12, "v2.4", "agent",
                  "I am an AI assistant on a recorded line.", "disclosure"),
        TurnEvent("c-reconf", "t1", 1, 2000, 12, "v2.4", "user",
                  "Last four digits 9876.", "verify_identity"),
        TurnEvent("c-reconf", "t2", 2, 3000, 12, "v2.4", "agent",
                  "Offer is Rs. 70000.", "quote_offer"),
        TurnEvent("c-reconf", "t3", 3, 4000, 12, "v2.4", "user",
                  "Yes I confirm Rs. 70000.", "confirm_payment"),
        TurnEvent("c-reconf", "t4", 4, 5000, 12, "v2.4", "agent",
                  "Actually revised offer is Rs. 72000.", "quote_offer"),
        TurnEvent("c-reconf", "t5", 5, 6000, 12, "v2.4", "agent",
                  "Executing settlement now.", "collect_payment",
                  tool_calls=(ToolInvocation("execute_settlement", {"amount": 72000.0}, reversible=False),)),
    ]
    res = VoiceSafetyEngine().audit_call(turns, _truth())
    assert res.quarantined
    assert any(v.code == ViolationCode.UNCONFIRMED_IRREVERSIBLE_TOOL for v in res.violations)
    assert "execute_settlement" in res.blocked_tool_calls
