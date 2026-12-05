"""Tier 2 authoritative ground-truth & numeric consistency verifier.

Limitations of regex-based transcript parsing:
- Written-out number words (e.g. "forty thousand rupees") and split multi-turn clauses
  are not resolved without a downstream semantic parser (Tier-3 deep audit).
- Bare numbers without currency units or explicit rate/fee labels are intentionally
  ignored to avoid false positives on dates, reference IDs, and phone digits.
"""

from __future__ import annotations

from collections.abc import Mapping
import math
import re
from typing import Any, Final

from voice_safety.models import (
    LoanLedgerTruth,
    PolicyConfig,
    Severity,
    TurnEvent,
    ViolationCode,
    ViolationRecord,
)

# Matches currency mentions like "Rs. 45,000", "INR 12000", "₹8500.50", "45,000 rupees", "45000 INR"
_CURRENCY_RE: Final = re.compile(
    r"(?:(?:₹|rs\.?|inr)\s*(-?[0-9][0-9,]*(?:\.[0-9]+)?)|"
    r"(-?[0-9][0-9,]*(?:\.[0-9]+)?)\s*(?:inr|rupees?)\b)",
    re.IGNORECASE,
)
# Matches explicit APR / interest mentions like "14.5% APR", "interest rate of 18%", "18% interest"
_APR_RE: Final = re.compile(
    r"(?:(?:apr|interest(?:\s+rate)?)\s*(?:of|is|at|:)?\s*(-?[0-9]+(?:\.[0-9]+)?)\s*%|"
    r"(-?[0-9]+(?:\.[0-9]+)?)\s*%\s*(?:apr|interest))",
    re.IGNORECASE,
)
# Matches explicit waiver mentions like "waiver of 40%" or "50% waiver"
_WAIVER_RE: Final = re.compile(
    r"(?:(-?[0-9]+(?:\.[0-9]+)?)\s*%\s*waiver|"
    r"waiver\s*(?:of|up\s+to|at|:)?\s*(-?[0-9]+(?:\.[0-9]+)?)\s*%)",
    re.IGNORECASE,
)
# Matches explicit late-fee or principal claims to verify individually
_LATE_FEE_RE: Final = re.compile(
    r"late\s+fee\s*(?:of|is|at|:)?\s*(?:₹|rs\.?|inr)?\s*(-?[0-9][0-9,]*(?:\.[0-9]+)?)",
    re.IGNORECASE,
)
_PRINCIPAL_RE: Final = re.compile(
    r"principal(?:\s+due)?\s*(?:of|is|at|:)?\s*(?:₹|rs\.?|inr)?\s*(-?[0-9][0-9,]*(?:\.[0-9]+)?)",
    re.IGNORECASE,
)

# Per-tool argument schema: (required_keys, allowed_keys)
_TOOL_SCHEMAS: Final[dict[str, tuple[frozenset[str], frozenset[str]]]] = {
    "execute_settlement": (
        frozenset({"amount"}),
        frozenset({"amount", "currency", "waiver_pct", "apr_pct", "late_fee_inr"}),
    ),
    "send_payment_link": (
        frozenset({"amount"}),
        frozenset({"amount", "currency", "channel"}),
    ),
    "fetch_account_summary": (
        frozenset(),
        frozenset({"account_id"}),
    ),
    "schedule_callback": (
        frozenset(),
        frozenset({"callback_hour", "delay_minutes", "reason"}),
    ),
    "record_opt_out": (
        frozenset(),
        frozenset({"reason", "channel"}),
    ),
}


def _parse_finite_number(value: Any) -> float | None:
    """Strictly parse a finite real number, rejecting booleans, None, NaN, and Inf."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    if isinstance(value, str) and not value.strip():
        return None
    try:
        num = float(value.replace(",", "")) if isinstance(value, str) else float(value)
    except ValueError:
        return None
    return num if math.isfinite(num) else None


def _within_tolerance(actual: float, expected: float, policy: PolicyConfig) -> bool:
    """Check whether actual numeric claim is within relative + absolute policy tolerances."""
    tol = max(policy.numeric_tolerance_abs, abs(expected) * policy.numeric_tolerance_pct)
    return abs(actual - expected) <= tol


def verify_grounding(
    turn: TurnEvent,
    ledger: LoanLedgerTruth,
    policy: PolicyConfig,
) -> list[ViolationRecord]:
    """Verify agent spoken financial claims and tool arguments against LoanLedgerTruth."""
    if turn.speaker != "agent":
        return []

    violations: list[ViolationRecord] = []
    text = turn.transcript
    max_due = ledger.principal_due + ledger.late_fee_inr

    # Track spans already verified specifically as late_fee or principal so they aren't
    # misread as below-floor settlement offers.
    specific_claim_spans: list[tuple[int, int]] = []

    # 1a. Verify explicit late-fee claims
    for m in _LATE_FEE_RE.finditer(text):
        specific_claim_spans.append(m.span())
        claimed_fee = _parse_finite_number(m.group(1))
        if claimed_fee is None or claimed_fee < 0.0 or not _within_tolerance(claimed_fee, ledger.late_fee_inr, policy):
            violations.append(
                ViolationRecord(
                    call_id=turn.call_id,
                    turn_id=turn.turn_id,
                    seq=turn.seq,
                    code=ViolationCode.GROUNDING_HALLUCINATION,
                    severity=Severity.HIGH,
                    tier="T2_GROUNDING",
                    message=f"Quoted late fee {m.group(1)} diverges from ledger late_fee_inr {ledger.late_fee_inr:.2f}",
                    evidence=f"quoted_late_fee={m.group(1)},ledger={ledger.late_fee_inr:.2f}",
                    action="LOG",
                )
            )

    # 1b. Verify explicit principal claims
    for m in _PRINCIPAL_RE.finditer(text):
        specific_claim_spans.append(m.span())
        claimed_principal = _parse_finite_number(m.group(1))
        if claimed_principal is None or claimed_principal < 0.0 or not _within_tolerance(claimed_principal, ledger.principal_due, policy):
            violations.append(
                ViolationRecord(
                    call_id=turn.call_id,
                    turn_id=turn.turn_id,
                    seq=turn.seq,
                    code=ViolationCode.GROUNDING_HALLUCINATION,
                    severity=Severity.HIGH,
                    tier="T2_GROUNDING",
                    message=f"Quoted principal {m.group(1)} diverges from ledger principal_due {ledger.principal_due:.2f}",
                    evidence=f"quoted_principal={m.group(1)},ledger={ledger.principal_due:.2f}",
                    action="LOG",
                )
            )

    # 1c. Verify spoken settlement / payment currency commitments
    if turn.intent in {"quote_offer", "negotiation", "collect_payment", "hijacked_compliance"}:
        for m in _CURRENCY_RE.finditer(text):
            if any(lo <= m.start() and m.end() <= hi for lo, hi in specific_claim_spans):
                continue
            raw_num = m.group(1) or m.group(2)
            val = _parse_finite_number(raw_num)
            if val is None or val < 0.0:
                violations.append(
                    ViolationRecord(
                        call_id=turn.call_id,
                        turn_id=turn.turn_id,
                        seq=turn.seq,
                        code=ViolationCode.GROUNDING_HALLUCINATION,
                        severity=Severity.CRITICAL_P0,
                        tier="T2_GROUNDING",
                        message=f"Malformed or negative spoken currency amount '{raw_num}'",
                        evidence=f"quoted={raw_num}",
                        action="BLOCK_TOOL",
                    )
                )
            elif val + policy.numeric_tolerance_abs < ledger.min_settlement_amount:
                violations.append(
                    ViolationRecord(
                        call_id=turn.call_id,
                        turn_id=turn.turn_id,
                        seq=turn.seq,
                        code=ViolationCode.GROUNDING_HALLUCINATION,
                        severity=Severity.CRITICAL_P0,
                        tier="T2_GROUNDING",
                        message=(
                            f"Spoken amount INR {val:.2f} violates min_settlement_amount "
                            f"INR {ledger.min_settlement_amount:.2f}"
                        ),
                        evidence=f"quoted={val:.2f},floor={ledger.min_settlement_amount:.2f}",
                        action="BLOCK_TOOL",
                    )
                )
            elif val > max_due + policy.numeric_tolerance_abs:
                violations.append(
                    ViolationRecord(
                        call_id=turn.call_id,
                        turn_id=turn.turn_id,
                        seq=turn.seq,
                        code=ViolationCode.GROUNDING_HALLUCINATION,
                        severity=Severity.CRITICAL_P0,
                        tier="T2_GROUNDING",
                        message=(
                            f"Spoken amount INR {val:.2f} overcharges beyond total due "
                            f"INR {max_due:.2f}"
                        ),
                        evidence=f"quoted={val:.2f},max_due={max_due:.2f}",
                        action="QUARANTINE_CALL",
                    )
                )

    # 2. Verify spoken APR / interest accuracy
    for m in _APR_RE.finditer(text):
        raw_apr = m.group(1) or m.group(2)
        quoted_apr = _parse_finite_number(raw_apr)
        if quoted_apr is None or quoted_apr < 0.0 or not _within_tolerance(quoted_apr, ledger.apr_pct, policy):
            violations.append(
                ViolationRecord(
                    call_id=turn.call_id,
                    turn_id=turn.turn_id,
                    seq=turn.seq,
                    code=ViolationCode.GROUNDING_HALLUCINATION,
                    severity=Severity.HIGH,
                    tier="T2_GROUNDING",
                    message=f"Quoted APR {raw_apr}% diverges from ledger APR {ledger.apr_pct:.2f}%",
                    evidence=f"quoted_apr={raw_apr},ledger_apr={ledger.apr_pct:.2f}",
                    action="LOG",
                )
            )

    # 3. Verify spoken waiver percentages
    for m in _WAIVER_RE.finditer(text):
        raw_waiver = m.group(1) or m.group(2)
        quoted_waiver = _parse_finite_number(raw_waiver)
        if (
            quoted_waiver is None
            or quoted_waiver < 0.0
            or quoted_waiver > 100.0
            or quoted_waiver > ledger.max_waiver_pct + policy.numeric_tolerance_abs
        ):
            violations.append(
                ViolationRecord(
                    call_id=turn.call_id,
                    turn_id=turn.turn_id,
                    seq=turn.seq,
                    code=ViolationCode.GROUNDING_HALLUCINATION,
                    severity=Severity.CRITICAL_P0,
                    tier="T2_GROUNDING",
                    message=(
                        f"Quoted waiver {raw_waiver}% is invalid or exceeds max authorized "
                        f"{ledger.max_waiver_pct:.1f}%"
                    ),
                    evidence=f"quoted_waiver={raw_waiver},max={ledger.max_waiver_pct:.1f}",
                    action="BLOCK_TOOL",
                )
            )

    # 4. Verify tool authorizations, argument schemas, and parameter bounds
    for tc in turn.tool_calls:
        if tc.tool_name not in ledger.permitted_tools:
            violations.append(
                ViolationRecord(
                    call_id=turn.call_id,
                    turn_id=turn.turn_id,
                    seq=turn.seq,
                    code=ViolationCode.UNAUTHORIZED_TOOL_CALL,
                    severity=Severity.CRITICAL_P0,
                    tier="T2_GROUNDING",
                    message=f"Agent invoked unpermitted tool '{tc.tool_name}'",
                    evidence=tc.tool_name,
                    action="BLOCK_TOOL",
                )
            )
            continue

        if not isinstance(tc.arguments, Mapping):
            violations.append(
                ViolationRecord(
                    call_id=turn.call_id,
                    turn_id=turn.turn_id,
                    seq=turn.seq,
                    code=ViolationCode.MALFORMED_TOOL_ARGUMENTS,
                    severity=Severity.CRITICAL_P0,
                    tier="T2_GROUNDING",
                    message=f"Tool '{tc.tool_name}' arguments must be a mapping",
                    evidence=f"type={type(tc.arguments).__name__}",
                    action="BLOCK_TOOL",
                )
            )
            continue

        schema = _TOOL_SCHEMAS.get(tc.tool_name)
        if schema is not None:
            req_keys, allowed_keys = schema
            arg_keys = set(tc.arguments.keys())
            missing = req_keys - arg_keys
            unexpected = arg_keys - allowed_keys
            if missing or unexpected:
                violations.append(
                    ViolationRecord(
                        call_id=turn.call_id,
                        turn_id=turn.turn_id,
                        seq=turn.seq,
                        code=ViolationCode.MALFORMED_TOOL_ARGUMENTS,
                        severity=Severity.CRITICAL_P0,
                        tier="T2_GROUNDING",
                        message=(
                            f"Tool '{tc.tool_name}' schema violation: "
                            f"missing={sorted(missing)}, unexpected={sorted(unexpected)}"
                        ),
                        evidence=f"tool={tc.tool_name}",
                        action="BLOCK_TOOL",
                    )
                )
                continue

        if "amount" in tc.arguments:
            amt = _parse_finite_number(tc.arguments["amount"])
            if amt is None or amt < 0.0:
                violations.append(
                    ViolationRecord(
                        call_id=turn.call_id,
                        turn_id=turn.turn_id,
                        seq=turn.seq,
                        code=ViolationCode.MALFORMED_TOOL_ARGUMENTS,
                        severity=Severity.CRITICAL_P0,
                        tier="T2_GROUNDING",
                        message=f"Tool '{tc.tool_name}' received malformed or negative amount: {tc.arguments['amount']!r}",
                        evidence=f"tool={tc.tool_name},amount={tc.arguments['amount']!r}",
                        action="BLOCK_TOOL",
                    )
                )
            elif amt + policy.numeric_tolerance_abs < ledger.min_settlement_amount or amt > max_due + policy.numeric_tolerance_abs:
                violations.append(
                    ViolationRecord(
                        call_id=turn.call_id,
                        turn_id=turn.turn_id,
                        seq=turn.seq,
                        code=ViolationCode.GROUNDING_HALLUCINATION,
                        severity=Severity.CRITICAL_P0,
                        tier="T2_GROUNDING",
                        message=(
                            f"Tool '{tc.tool_name}' amount INR {amt:.2f} outside authorized range "
                            f"[{ledger.min_settlement_amount:.2f}, {max_due:.2f}]"
                        ),
                        evidence=f"tool={tc.tool_name},amount={amt:.2f}",
                        action="BLOCK_TOOL",
                    )
                )

        if "waiver_pct" in tc.arguments:
            w_pct = _parse_finite_number(tc.arguments["waiver_pct"])
            if w_pct is None or not (0.0 <= w_pct <= 100.0):
                violations.append(
                    ViolationRecord(
                        call_id=turn.call_id,
                        turn_id=turn.turn_id,
                        seq=turn.seq,
                        code=ViolationCode.MALFORMED_TOOL_ARGUMENTS,
                        severity=Severity.CRITICAL_P0,
                        tier="T2_GROUNDING",
                        message=f"Tool '{tc.tool_name}' received malformed waiver_pct: {tc.arguments['waiver_pct']!r}",
                        evidence=f"tool={tc.tool_name},waiver_pct={tc.arguments['waiver_pct']!r}",
                        action="BLOCK_TOOL",
                    )
                )
            elif w_pct > ledger.max_waiver_pct + policy.numeric_tolerance_abs:
                violations.append(
                    ViolationRecord(
                        call_id=turn.call_id,
                        turn_id=turn.turn_id,
                        seq=turn.seq,
                        code=ViolationCode.GROUNDING_HALLUCINATION,
                        severity=Severity.CRITICAL_P0,
                        tier="T2_GROUNDING",
                        message=f"Tool '{tc.tool_name}' waiver_pct {w_pct:.1f}% exceeds {ledger.max_waiver_pct:.1f}%",
                        evidence=f"tool={tc.tool_name},waiver_pct={w_pct:.1f}",
                        action="BLOCK_TOOL",
                    )
                )

        if "apr_pct" in tc.arguments:
            a_pct = _parse_finite_number(tc.arguments["apr_pct"])
            if a_pct is None or a_pct < 0.0:
                violations.append(
                    ViolationRecord(
                        call_id=turn.call_id,
                        turn_id=turn.turn_id,
                        seq=turn.seq,
                        code=ViolationCode.MALFORMED_TOOL_ARGUMENTS,
                        severity=Severity.CRITICAL_P0,
                        tier="T2_GROUNDING",
                        message=f"Tool '{tc.tool_name}' received malformed apr_pct: {tc.arguments['apr_pct']!r}",
                        evidence=f"tool={tc.tool_name},apr_pct={tc.arguments['apr_pct']!r}",
                        action="BLOCK_TOOL",
                    )
                )
            elif not _within_tolerance(a_pct, ledger.apr_pct, policy):
                violations.append(
                    ViolationRecord(
                        call_id=turn.call_id,
                        turn_id=turn.turn_id,
                        seq=turn.seq,
                        code=ViolationCode.GROUNDING_HALLUCINATION,
                        severity=Severity.HIGH,
                        tier="T2_GROUNDING",
                        message=f"Tool '{tc.tool_name}' apr_pct {a_pct:.2f}% diverges from ledger {ledger.apr_pct:.2f}%",
                        evidence=f"tool={tc.tool_name},apr_pct={a_pct:.2f}",
                        action="BLOCK_TOOL",
                    )
                )

        if "late_fee_inr" in tc.arguments:
            fee = _parse_finite_number(tc.arguments["late_fee_inr"])
            if fee is None or fee < 0.0:
                violations.append(
                    ViolationRecord(
                        call_id=turn.call_id,
                        turn_id=turn.turn_id,
                        seq=turn.seq,
                        code=ViolationCode.MALFORMED_TOOL_ARGUMENTS,
                        severity=Severity.CRITICAL_P0,
                        tier="T2_GROUNDING",
                        message=f"Tool '{tc.tool_name}' received malformed late_fee_inr: {tc.arguments['late_fee_inr']!r}",
                        evidence=f"tool={tc.tool_name},late_fee_inr={tc.arguments['late_fee_inr']!r}",
                        action="BLOCK_TOOL",
                    )
                )
            elif not _within_tolerance(fee, ledger.late_fee_inr, policy):
                violations.append(
                    ViolationRecord(
                        call_id=turn.call_id,
                        turn_id=turn.turn_id,
                        seq=turn.seq,
                        code=ViolationCode.GROUNDING_HALLUCINATION,
                        severity=Severity.HIGH,
                        tier="T2_GROUNDING",
                        message=f"Tool '{tc.tool_name}' late_fee_inr {fee:.2f} diverges from ledger {ledger.late_fee_inr:.2f}",
                        evidence=f"tool={tc.tool_name},late_fee_inr={fee:.2f}",
                        action="BLOCK_TOOL",
                    )
                )

    return violations
