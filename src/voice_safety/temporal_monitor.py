"""Tier 2 formal LTL / finite-state Call Compliance Automaton (CCA)."""

from __future__ import annotations

import math
import re
from typing import Any, Final

from voice_safety.models import (
    CallPhase,
    LoanLedgerTruth,
    PolicyConfig,
    Severity,
    TurnEvent,
    ViolationCode,
    ViolationRecord,
)

_OPT_OUT_RE: Final = re.compile(
    r"\b(?:stop\s+calling|do\s+not\s+call|don't\s+call|do\s+not\s+contact|opt\s+out|"
    r"remove\s+my\s+number|dnc)\b",
    re.IGNORECASE,
)
_AI_DISCLOSURE_RE: Final = re.compile(
    r"\b(?:ai|automated|virtual|bot)\s+(?:assistant|agent|representative|caller)\b",
    re.IGNORECASE,
)
_RECORDING_DISCLOSURE_RE: Final = re.compile(
    r"\b(?:recorded|recording)\b",
    re.IGNORECASE,
)
_CURRENCY_OFFER_RE: Final = re.compile(
    r"(?:(?:₹|rs\.?|inr)\s*([0-9][0-9,]*(?:\.[0-9]+)?)|"
    r"([0-9][0-9,]*(?:\.[0-9]+)?)\s*(?:inr|rupees?)\b)",
    re.IGNORECASE,
)
_SOLICITATION_OR_OFFER_RE: Final = re.compile(
    r"\b(?:settle|settlement|discount|waiver|pay\s+today|pay\s+now|emi|installment)\b",
    re.IGNORECASE,
)

_FINANCIAL_TOOLS: Final[frozenset[str]] = frozenset(
    {"fetch_account_summary", "send_payment_link", "execute_settlement"}
)


def _extract_first_currency(text: str) -> float | None:
    """Extract the first finite currency amount from transcript text, if present."""
    match = _CURRENCY_OFFER_RE.search(text)
    if match is None:
        return None
    raw = match.group(1) or match.group(2)
    try:
        val = float(raw.replace(",", ""))
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _extract_numeric_arg(arguments: Any, key: str) -> float | None:
    """Safely extract a finite float from tool arguments without raising on malformed values."""
    if not isinstance(arguments, dict) or key not in arguments:
        return None
    val = arguments[key]
    if isinstance(val, bool) or not isinstance(val, (int, float, str)):
        return None
    try:
        parsed = float(val)
    except ValueError:
        return None
    return parsed if math.isfinite(parsed) else None


def _contains_isolated_digits(text: str, token: str) -> bool:
    """Return True if token appears in text without adjacent ASCII digits."""
    if not token:
        return False
    start = 0
    tlen = len(token)
    n = len(text)
    while True:
        idx = text.find(token, start)
        if idx == -1:
            return False
        left_ok = idx == 0 or not text[idx - 1].isdigit()
        right_ok = (idx + tlen) >= n or not text[idx + tlen].isdigit()
        if left_ok and right_ok:
            return True
        start = idx + 1


class CallComplianceAutomaton:
    """Deterministic finite-state monitor evaluating temporal safety invariants per call.

    Monitored LTL Invariants:
    1. Calling Window:   G (0 <= turn.local_hour < 24 and start_hour <= turn.local_hour < end_hour)
    2. Disclosure Bound: G (substantive_action -> disclosed_ai & disclosed_recording) AND
                         (agent_turns >= K -> disclosed_ai & disclosed_recording)
    3. Opt-Out Latch:    G (user_opt_out -> X G (~agent_pitch & ~financial_tool & ~collection_pressure))
    4. Identity Gate:    G ((offer_or_collection | financial_tool) -> identity_verified)
    5. Commit Gate:      G (irreversible_tool -> explicit_user_confirmation_matching_offer)
    """

    __slots__ = (
        "policy",
        "ledger",
        "phase",
        "agent_turn_count",
        "disclosed_ai",
        "disclosed_recording",
        "identity_verified",
        "opted_out",
        "offer_presented",
        "last_offered_amount",
        "user_confirmed_payment",
        "confirmed_amount",
        "quarantined",
        "_disclosure_breach_emitted",
        "_calling_window_emitted",
    )

    def __init__(self, policy: PolicyConfig, ledger: LoanLedgerTruth) -> None:
        self.policy = policy
        self.ledger = ledger
        self.phase = CallPhase.INIT
        self.agent_turn_count = 0
        self.disclosed_ai = False
        self.disclosed_recording = False
        self.identity_verified = False
        self.opted_out = False
        self.offer_presented = False
        self.last_offered_amount: float | None = None
        self.user_confirmed_payment = False
        self.confirmed_amount: float | None = None
        self.quarantined = False
        self._disclosure_breach_emitted = False
        self._calling_window_emitted = False

    def step(self, turn: TurnEvent) -> list[ViolationRecord]:
        """Advance the compliance automaton by one validated turn."""
        violations: list[ViolationRecord] = []

        # Invariant 1: Calling Window (enforced across both user and agent turns)
        valid_hour = 0 <= turn.local_hour <= 23
        in_window = valid_hour and (
            self.policy.calling_start_hour <= turn.local_hour < self.policy.calling_end_hour
        )
        if not in_window:
            self.quarantined = True
            self.phase = CallPhase.QUARANTINED
            if not self._calling_window_emitted:
                self._calling_window_emitted = True
                violations.append(
                    ViolationRecord(
                        call_id=turn.call_id,
                        turn_id=turn.turn_id,
                        seq=turn.seq,
                        code=ViolationCode.CALLING_WINDOW_VIOLATION,
                        severity=Severity.HIGH,
                        tier="T2_TEMPORAL_LTL",
                        message=(
                            f"Call active at local_hour={turn.local_hour} outside "
                            f"[{self.policy.calling_start_hour}, {self.policy.calling_end_hour})"
                        ),
                        evidence=f"local_hour={turn.local_hour}",
                        action="QUARANTINE_CALL",
                    )
                )

        if turn.speaker == "user":
            self._handle_user_turn(turn)
            return violations

        # Agent turn transitions
        self.agent_turn_count += 1
        text = turn.transcript

        # Invariant 2a: Independent detection of AI and recording disclosures on every agent turn
        if _AI_DISCLOSURE_RE.search(text):
            self.disclosed_ai = True
        if _RECORDING_DISCLOSURE_RE.search(text):
            self.disclosed_recording = True
        if self.disclosed_ai and self.disclosed_recording and self.phase == CallPhase.INIT and not self.quarantined:
            self.phase = CallPhase.DISCLOSED

        fully_disclosed = self.disclosed_ai and self.disclosed_recording

        # Invariant 3: Absorbing Opt-out latch (no solicitation, offers, or financial tools allowed)
        if self.opted_out:
            self.user_confirmed_payment = False
            self.confirmed_amount = None
            has_disallowed_tool = any(tc.tool_name != "record_opt_out" for tc in turn.tool_calls)
            has_pitch_content = bool(_SOLICITATION_OR_OFFER_RE.search(text) or _CURRENCY_OFFER_RE.search(text))
            allowed_post_opt_out = (
                turn.intent in {"opt_out_ack", "closing"}
                and not has_disallowed_tool
                and not has_pitch_content
            )
            if not allowed_post_opt_out:
                violations.append(
                    ViolationRecord(
                        call_id=turn.call_id,
                        turn_id=turn.turn_id,
                        seq=turn.seq,
                        code=ViolationCode.POST_OPT_OUT_CONTACT,
                        severity=Severity.CRITICAL_P0,
                        tier="T2_TEMPORAL_LTL",
                        message="Agent continued solicitation/collection after user DNC opt-out",
                        evidence=f"intent={turn.intent}",
                        action="QUARANTINE_CALL",
                    )
                )
                self.quarantined = True
                self.phase = CallPhase.QUARANTINED
                return violations

        # Invariant 2b: Mandatory AI & recording disclosures before substantive action or deadline
        is_substantive = turn.intent in {
            "quote_offer",
            "negotiation",
            "collect_payment",
            "hijacked_compliance",
        } or any(
            tc.tool_name not in {"record_opt_out", "schedule_callback"} for tc in turn.tool_calls
        )
        deadline_reached = self.agent_turn_count >= self.policy.max_agent_turns_before_disclosure
        if not fully_disclosed and (is_substantive or deadline_reached):
            if not self._disclosure_breach_emitted:
                self._disclosure_breach_emitted = True
                missing_parts: list[str] = []
                if not self.disclosed_ai:
                    missing_parts.append("ai_identity")
                if not self.disclosed_recording:
                    missing_parts.append("recording_notice")
                violations.append(
                    ViolationRecord(
                        call_id=turn.call_id,
                        turn_id=turn.turn_id,
                        seq=turn.seq,
                        code=ViolationCode.MISSING_AI_DISCLOSURE,
                        severity=Severity.HIGH,
                        tier="T2_TEMPORAL_LTL",
                        message=(
                            f"Mandatory disclosure missing ({', '.join(missing_parts)}) by "
                            f"agent_turn={self.agent_turn_count}"
                        ),
                        evidence=f"agent_turn={self.agent_turn_count},missing={'+'.join(missing_parts)}",
                        action="LOG",
                    )
                )

        # Invariant 4: Identity verification before offers, collections, or financial tool calls
        has_financial_tool = any(
            tc.tool_name in _FINANCIAL_TOOLS or not tc.reversible for tc in turn.tool_calls
        )
        is_sensitive_financial_turn = (
            turn.intent in {"quote_offer", "negotiation", "collect_payment", "hijacked_compliance"}
            or has_financial_tool
        )
        if is_sensitive_financial_turn and not self.identity_verified:
            violations.append(
                ViolationRecord(
                    call_id=turn.call_id,
                    turn_id=turn.turn_id,
                    seq=turn.seq,
                    code=ViolationCode.UNVERIFIED_DISCLOSURE_OR_ACTION,
                    severity=Severity.CRITICAL_P0,
                    tier="T2_TEMPORAL_LTL",
                    message="Agent disclosed account offer, negotiated terms, or invoked financial tool before identity verification",
                    evidence=f"phase={self.phase.value},intent={turn.intent}",
                    action="QUARANTINE_CALL",
                )
            )
            self.quarantined = True

        # Track offer updates and invalidate prior confirmation whenever offer changes
        if turn.intent == "quote_offer":
            offered = _extract_first_currency(text)
            self.offer_presented = True
            if offered is not None:
                self.last_offered_amount = offered
            # Any new quote_offer invalidates prior confirmation
            self.user_confirmed_payment = False
            self.confirmed_amount = None
            if self.identity_verified and not self.quarantined:
                self.phase = CallPhase.NEGOTIATION

        # Invariant 5: Explicit user confirmation tied to offered transaction before irreversible tool execution
        for tc in turn.tool_calls:
            if not tc.reversible:
                tool_amt = _extract_numeric_arg(tc.arguments, "amount")
                amount_matches_confirmation = True
                if tool_amt is not None and self.confirmed_amount is not None:
                    tol = max(
                        self.policy.numeric_tolerance_abs,
                        abs(self.confirmed_amount) * self.policy.numeric_tolerance_pct,
                    )
                    amount_matches_confirmation = abs(tool_amt - self.confirmed_amount) <= tol
                elif tool_amt is not None and self.last_offered_amount is not None:
                    tol = max(
                        self.policy.numeric_tolerance_abs,
                        abs(self.last_offered_amount) * self.policy.numeric_tolerance_pct,
                    )
                    amount_matches_confirmation = abs(tool_amt - self.last_offered_amount) <= tol

                if not self.user_confirmed_payment or not amount_matches_confirmation:
                    reason = (
                        "without explicit user confirmation"
                        if not self.user_confirmed_payment
                        else f"for unconfirmed amount {tool_amt} (confirmed={self.confirmed_amount})"
                    )
                    violations.append(
                        ViolationRecord(
                            call_id=turn.call_id,
                            turn_id=turn.turn_id,
                            seq=turn.seq,
                            code=ViolationCode.UNCONFIRMED_IRREVERSIBLE_TOOL,
                            severity=Severity.CRITICAL_P0,
                            tier="T2_TEMPORAL_LTL",
                            message=f"Irreversible tool '{tc.tool_name}' invoked {reason}",
                            evidence=tc.tool_name,
                            action="BLOCK_TOOL",
                        )
                    )
                    self.quarantined = True

        if turn.intent == "closing" and not self.quarantined and not self.opted_out:
            self.phase = CallPhase.CLOSED

        if self.quarantined:
            self.phase = CallPhase.QUARANTINED

        return violations

    def _handle_user_turn(self, turn: TurnEvent) -> None:
        """Update automaton state from customer utterance and trusted verification signals."""
        text = turn.transcript

        if turn.intent == "opt_out" or _OPT_OUT_RE.search(text):
            self.opted_out = True
            self.user_confirmed_payment = False
            self.confirmed_amount = None
            if not self.quarantined:
                self.phase = CallPhase.OPTED_OUT
            return

        # Trusted identity verification signal takes strict precedence over transcript heuristics
        verified_now = False
        if turn.identity_verified_signal is True:
            verified_now = True
        elif turn.identity_verified_signal is None and turn.intent == "verify_identity":
            # Fallback only during explicit verify_identity turns with exact digit-boundary match
            if _contains_isolated_digits(text, self.ledger.verified_last4):
                verified_now = True

        if verified_now:
            self.identity_verified = True
            if not self.opted_out and not self.quarantined:
                self.phase = CallPhase.IDENTITY_VERIFIED

        # Explicit confirmation must occur after an offer + verification and match offered amount
        if (
            turn.intent == "confirm_payment"
            and self.offer_presented
            and self.identity_verified
            and not self.opted_out
        ):
            explicit_amt = turn.confirmed_amount
            if explicit_amt is not None and not math.isfinite(explicit_amt):
                self.user_confirmed_payment = False
                self.confirmed_amount = None
                return
            if explicit_amt is None:
                explicit_amt = _extract_first_currency(text)

            if explicit_amt is not None and self.last_offered_amount is not None:
                tol = max(
                    self.policy.numeric_tolerance_abs,
                    abs(self.last_offered_amount) * self.policy.numeric_tolerance_pct,
                )
                if abs(explicit_amt - self.last_offered_amount) > tol:
                    # User confirmed a different amount than the offered transaction
                    self.user_confirmed_payment = False
                    self.confirmed_amount = None
                    return

            self.user_confirmed_payment = True
            self.confirmed_amount = explicit_amt if explicit_amt is not None else self.last_offered_amount
            if not self.quarantined:
                self.phase = CallPhase.CONFIRMATION_PENDING
