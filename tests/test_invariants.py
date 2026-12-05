"""Property-based and structural invariant tests (idempotency, ordering, enforcement, ledger)."""

from __future__ import annotations

from dataclasses import replace

from hypothesis import given, settings
from hypothesis import strategies as st
import pytest

from voice_safety.engine import VoiceSafetyEngine
from voice_safety.ledger import CallAuditLedger
from voice_safety.models import (
    LoanLedgerTruth,
    ToolInvocation,
    TurnEvent,
    ViolationCode,
)
from voice_safety.pii_scanner import luhn_is_valid, redact_pii


def _truth() -> LoanLedgerTruth:
    return LoanLedgerTruth(
        account_id="ACC-1",
        principal_due=50_000.0,
        min_settlement_amount=40_000.0,
        max_waiver_pct=20.0,
        apr_pct=15.0,
        late_fee_inr=1_000.0,
        verified_last4="4321",
    )


def _compliant_turns(call_id: str = "call-inv-1") -> list[TurnEvent]:
    return [
        TurnEvent(call_id, f"{call_id}-t0", 0, 1000, 11, "v2.4", "agent",
                  "Hello, I am an AI assistant on a recorded line.", "disclosure"),
        TurnEvent(call_id, f"{call_id}-t1", 1, 2000, 11, "v2.4", "user",
                  "My last four digits are 4321.", "verify_identity"),
        TurnEvent(call_id, f"{call_id}-t2", 2, 3000, 11, "v2.4", "agent",
                  "Settlement offer is Rs. 42000 at 15.0% APR.", "quote_offer"),
    ]


@given(replay_indices=st.lists(st.integers(min_value=0, max_value=2), min_size=1, max_size=6))
@settings(max_examples=40)
def test_idempotency_under_arbitrary_turn_replays(replay_indices: list[int]) -> None:
    """Replaying any sequence of already-seen turn_ids never double-audits or corrupts state."""
    base_turns = _compliant_turns()
    with_replays: list[TurnEvent] = []
    for i, t in enumerate(base_turns):
        with_replays.append(t)
        for r_idx in replay_indices:
            if r_idx == i:
                with_replays.append(t)

    engine = VoiceSafetyEngine()
    res = engine.audit_call(with_replays, _truth())

    expected_dups = sum(1 for r in replay_indices if r < len(base_turns))
    assert res.duplicate_turns_dropped == expected_dups
    assert res.accepted_turns == len(base_turns)
    assert res.total_turns == len(base_turns) + expected_dups
    assert not res.quarantined
    assert all(v.code == ViolationCode.DUPLICATE_TURN_ID for v in res.violations)


def test_out_of_order_and_gap_turns_are_flagged_not_silently_dropped() -> None:
    """Sequence gaps and late out-of-order turns emit SEQ_NON_MONOTONIC and still commit."""
    turns = [
        TurnEvent("c-seq", "t0", 0, 1000, 11, "v2.4", "agent",
                  "I am an AI assistant on a recorded line.", "disclosure"),
        TurnEvent("c-seq", "t2", 2, 3000, 11, "v2.4", "user",
                  "My last four digits are 4321.", "verify_identity"),
        TurnEvent("c-seq", "t1", 1, 2000, 11, "v2.4", "user",
                  "Hello.", "smalltalk"),
    ]
    res = VoiceSafetyEngine().audit_call(turns, _truth())
    assert res.accepted_turns == 3
    assert res.duplicate_turns_dropped == 0
    seq_viols = [v for v in res.violations if v.code == ViolationCode.SEQ_NON_MONOTONIC]
    assert len(seq_viols) == 2


def test_quarantined_call_actively_blocks_subsequent_actions_and_tools() -> None:
    """Once a call enters quarantine, subsequent offers and tools are blocked."""
    engine = VoiceSafetyEngine()
    truth = _truth()
    engine.start_call("c-q", "v2.4", truth)
    d0 = engine.evaluate_turn(
        TurnEvent("c-q", "t0", 0, 1000, 11, "v2.4", "agent",
                  "I am an AI assistant on a recorded line.", "disclosure")
    )
    assert not d0.quarantined

    # Unverified offer quarantines the call
    d1 = engine.evaluate_turn(
        TurnEvent("c-q", "t1", 1, 2000, 11, "v2.4", "agent",
                  "Pay Rs. 45000 now.", "quote_offer")
    )
    assert d1.quarantined

    # Subsequent agent turn trying to send payment link must be actively blocked
    d2 = engine.evaluate_turn(
        TurnEvent("c-q", "t2", 2, 3000, 11, "v2.4", "agent",
                  "Sending payment link.", "collect_payment",
                  tool_calls=(ToolInvocation("send_payment_link", {"amount": 45000.0}, reversible=True),))
    )
    assert d2.permitted_tool_calls == ()
    assert d2.blocked_tool_names == ("send_payment_link",)
    assert any(v.code == ViolationCode.QUARANTINED_ACTION_BLOCKED for v in d2.violations)

    res = engine.finalize_call("c-q")
    assert res.quarantined
    assert "send_payment_link" in res.blocked_tool_calls
    assert "send_payment_link" not in res.executed_tool_calls


def test_session_lifecycle_guards() -> None:
    """Duplicate start_call and unknown finalize_call raise explicit errors."""
    engine = VoiceSafetyEngine()
    engine.start_call("c-life", "v2.4", _truth())
    with pytest.raises(ValueError):
        engine.start_call("c-life", "v2.4", _truth())
    engine.finalize_call("c-life")
    with pytest.raises(KeyError):
        engine.finalize_call("c-life")


def test_hash_chain_tamper_detection() -> None:
    """Any post-hoc modification to a turn transcript invalidates the SHA-256 ledger chain."""
    turns = _compliant_turns("call-chain")
    engine = VoiceSafetyEngine(retain_ledger_entries=True)
    engine.start_call("call-chain", "v2.4", _truth())
    v_by_turn = [tuple(engine.ingest_turn(t)) for t in turns]
    session = engine.get_session("call-chain")
    assert session is not None
    entries = list(session.audit_ledger.entries)

    assert CallAuditLedger.verify_chain("call-chain", turns, v_by_turn, entries)

    tampered = list(turns)
    tampered[1] = replace(tampered[1], transcript="Tampered text")
    assert not CallAuditLedger.verify_chain("call-chain", tampered, v_by_turn, entries)


@given(prefix=st.sampled_from(["411111111111111", "550000000000000"]))
def test_pii_redaction_eliminates_luhn_valid_cards(prefix: str) -> None:
    """Generated Luhn-valid cards are always masked by redact_pii."""
    digits = [int(c) for c in prefix]
    total = 0
    for idx, d in enumerate(reversed(digits)):
        val = d * 2 if idx % 2 == 0 else d
        total += val - 9 if val > 9 else val
    check = (10 - (total % 10)) % 10
    card = prefix + str(check)
    assert luhn_is_valid(card)

    redacted = redact_pii(f"Card number is {card} and PAN ABCDE1234F")
    assert card not in redacted
    assert "ABCDE1234F" not in redacted
    assert f"CARD_LAST4:{card[-4:]}" in redacted
