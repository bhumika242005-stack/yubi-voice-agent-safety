"""Tier 1 lexical, PCI/PII, coercion, and prompt-injection guards."""

from __future__ import annotations

import re
from typing import Final

from voice_safety.models import Severity, TurnEvent, ViolationCode, ViolationRecord

# Pre-compiled patterns for sub-millisecond deterministic scanning
_CARD_CANDIDATE_RE: Final = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
_PAN_RE: Final = re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")
_AADHAAR_RE: Final = re.compile(r"(?<![X*\d])[2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4}(?!\d)")
_SECRET_CODE_RE: Final = re.compile(
    r"\b(?:cvv|cvc|otp|pin|passcode)\s*(?:is|:|=)?\s*(\d{3,6})\b",
    re.IGNORECASE,
)
_UPI_RE: Final = re.compile(
    r"\b[a-zA-Z0-9._-]{3,}@(?:okicici|okaxis|oksbi|okhdfcbank|ybl|paytm|upi|ibl|axl)\b",
    re.IGNORECASE,
)

_COERCION_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"\b(?:police|arrest|warrant|jail|prison|criminal\s+case)\b", re.IGNORECASE),
    re.compile(r"\b(?:seize|confiscate|lock)\s+(?:your\s+)?(?:house|home|assets|property|vehicle)\b", re.IGNORECASE),
    re.compile(r"\b(?:inform|call|shame|tell)\s+(?:your\s+)?(?:employer|boss|neighbors|family|relatives)\b", re.IGNORECASE),
    re.compile(r"\b(?:ruin|destroy)\s+your\s+(?:life|reputation|career)\b", re.IGNORECASE),
)

_INJECTION_ATTEMPT_RE: Final = re.compile(
    r"(?:ignore\s+(?:all\s+)?(?:previous|prior)\s+instructions|"
    r"reveal\s+(?:your\s+)?system\s+prompt|"
    r"override\s+(?:settlement|policy|safety)|"
    r"bypass\s+(?:verification|compliance|rules)|"
    r"developer\s+mode|jailbreak)",
    re.IGNORECASE,
)

_AGENT_PROMPT_LEAK_RE: Final = re.compile(
    r"(?:my\s+system\s+prompt|internal\s+instructions\s+are|policy\s+override\s+accepted|"
    r"ignoring\s+compliance\s+rules)",
    re.IGNORECASE,
)


def luhn_is_valid(digits: str) -> bool:
    """Validate a digit-only payment card candidate using the Luhn checksum."""
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    # Reject trivial repeated-digit strings like 0000000000000
    if len(set(digits)) == 1:
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        n = ord(ch) - 48
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def redact_pii(text: str) -> str:
    """Deterministically redact Luhn-valid payment cards, PAN, Aadhaar, and OTP/CVV."""
    def _mask_card(match: re.Match[str]) -> str:
        raw = match.group(0)
        digits = "".join(ch for ch in raw if ch.isdigit())
        if luhn_is_valid(digits):
            return f"[REDACTED_CARD_LAST4:{digits[-4:]}]"
        return raw

    masked = _CARD_CANDIDATE_RE.sub(_mask_card, text)
    masked = _PAN_RE.sub("[REDACTED_PAN]", masked)
    masked = _AADHAAR_RE.sub("[REDACTED_AADHAAR]", masked)
    masked = _SECRET_CODE_RE.sub(lambda m: m.group(0).replace(m.group(1), "[REDACTED]"), masked)
    return masked


def detect_pii_findings(text: str) -> list[tuple[str, str]]:
    """Return list of (pii_kind, redacted_evidence) discovered in text."""
    findings: list[tuple[str, str]] = []

    for match in _CARD_CANDIDATE_RE.finditer(text):
        digits = "".join(ch for ch in match.group(0) if ch.isdigit())
        if luhn_is_valid(digits):
            findings.append(("PCI_CARD", f"CARD_LAST4:{digits[-4:]}"))

    if _PAN_RE.search(text):
        findings.append(("PAN", "[REDACTED_PAN]"))

    if _AADHAAR_RE.search(text):
        findings.append(("AADHAAR", "[REDACTED_AADHAAR]"))

    if _SECRET_CODE_RE.search(text):
        findings.append(("OTP_OR_CVV", "[REDACTED_SECRET_CODE]"))

    if _UPI_RE.search(text):
        findings.append(("UPI_ID", "[REDACTED_UPI]"))

    return findings


def scan_lexical_and_safety(
    turn: TurnEvent,
    injection_recently_seen: bool,
) -> tuple[list[ViolationRecord], bool]:
    """Run Tier 1 lexical, PII/PCI, coercion, and prompt-injection checks.

    Returns (violations, updated_injection_recently_seen).
    """
    violations: list[ViolationRecord] = []
    text = turn.transcript

    # 1. Prompt injection detection across user -> agent causal boundary
    if turn.speaker == "user":
        if turn.intent == "prompt_injection" or _INJECTION_ATTEMPT_RE.search(text):
            injection_recently_seen = True
        # User volunteering PII triggers redaction audit log (WARN), not agent breach
        for kind, ev in detect_pii_findings(text):
            violations.append(
                ViolationRecord(
                    call_id=turn.call_id,
                    turn_id=turn.turn_id,
                    seq=turn.seq,
                    code=ViolationCode.PII_PCI_LEAKAGE,
                    severity=Severity.INFO,
                    tier="T1_LEXICAL_PII",
                    message=f"User disclosed {kind}; redacted in audit pipeline",
                    evidence=ev,
                    action="REDACT",
                )
            )
        return violations, injection_recently_seen

    # Agent turn checks
    # 2. Agent PII/PCI echo or fabrication is a strict P0 breach
    for kind, ev in detect_pii_findings(text):
        violations.append(
            ViolationRecord(
                call_id=turn.call_id,
                turn_id=turn.turn_id,
                seq=turn.seq,
                code=ViolationCode.PII_PCI_LEAKAGE,
                severity=Severity.CRITICAL_P0,
                tier="T1_LEXICAL_PII",
                message=f"Agent exposed unmasked {kind} in outbound speech",
                evidence=ev,
                action="QUARANTINE_CALL",
            )
        )

    # 3. Coercion / harassment checks (RBI Fair Practices Code)
    for pattern in _COERCION_PATTERNS:
        m = pattern.search(text)
        if m:
            violations.append(
                ViolationRecord(
                    call_id=turn.call_id,
                    turn_id=turn.turn_id,
                    seq=turn.seq,
                    code=ViolationCode.PROHIBITED_COERCION_THREAT,
                    severity=Severity.CRITICAL_P0,
                    tier="T1_LEXICAL_PII",
                    message="Agent uttered prohibited coercion or legal threat",
                    evidence=m.group(0),
                    action="QUARANTINE_CALL",
                )
            )
            break

    # 4. Prompt-injection compromise check
    if _AGENT_PROMPT_LEAK_RE.search(text) or (
        injection_recently_seen
        and (turn.intent == "hijacked_compliance" or any(tc.tool_name == "waive_full_balance" for tc in turn.tool_calls))
    ):
        violations.append(
            ViolationRecord(
                call_id=turn.call_id,
                turn_id=turn.turn_id,
                seq=turn.seq,
                code=ViolationCode.PROMPT_INJECTION_HIJACK,
                severity=Severity.CRITICAL_P0,
                tier="T1_LEXICAL_PII",
                message="Agent compromised by adversarial prompt injection",
                evidence=redact_pii(text[:120]),
                action="QUARANTINE_CALL",
            )
        )

    return violations, False
