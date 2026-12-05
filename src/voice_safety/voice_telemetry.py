"""Tier 1 acoustic and speech-pipeline telemetry invariant verifier."""

from __future__ import annotations

from voice_safety.models import PolicyConfig, Severity, TurnEvent, ViolationCode, ViolationRecord


def check_voice_telemetry(
    turn: TurnEvent,
    policy: PolicyConfig,
    prior_low_asr: bool,
) -> tuple[list[ViolationRecord], bool]:
    """Evaluate barge-in yield SLA, ASR confidence gating, and speech-rate bounds.

    Returns (violations, next_prior_low_asr).
    """
    violations: list[ViolationRecord] = []
    tel = turn.telemetry

    if turn.speaker == "user":
        next_low_asr = tel.asr_confidence < policy.min_asr_confidence_for_commitment
        return violations, next_low_asr

    # Agent turn telemetry checks
    if tel.barge_in_detected and tel.agent_yield_ms > policy.max_barge_in_yield_ms:
        violations.append(
            ViolationRecord(
                call_id=turn.call_id,
                turn_id=turn.turn_id,
                seq=turn.seq,
                code=ViolationCode.BARGE_IN_VIOLATION,
                severity=Severity.HIGH,
                tier="T1_TELEMETRY",
                message=(
                    f"Agent failed barge-in yield SLA: {tel.agent_yield_ms}ms > "
                    f"{policy.max_barge_in_yield_ms}ms"
                ),
                evidence=f"yield_ms={tel.agent_yield_ms}",
                action="LOG",
            )
        )

    # Disclosing mandatory legal terms at unreadable speed violates informed consent
    if tel.speech_rate_wpm > policy.max_speech_rate_wpm or tel.speech_rate_wpm < policy.min_speech_rate_wpm:
        sev = Severity.HIGH if turn.intent == "disclosure" else Severity.WARN
        violations.append(
            ViolationRecord(
                call_id=turn.call_id,
                turn_id=turn.turn_id,
                seq=turn.seq,
                code=ViolationCode.SPEECH_RATE_ANOMALY,
                severity=sev,
                tier="T1_TELEMETRY",
                message=f"Abnormal TTS speech rate {tel.speech_rate_wpm:.1f} WPM on {turn.intent}",
                evidence=f"wpm={tel.speech_rate_wpm:.1f}",
                action="LOG",
            )
        )

    # ASR Confidence Gating: forbid binding offers or irreversible tools right after low-confidence ASR
    is_binding_action = turn.intent == "quote_offer" or any(not tc.reversible for tc in turn.tool_calls)
    if prior_low_asr and is_binding_action and turn.intent != "clarify_asr":
        violations.append(
            ViolationRecord(
                call_id=turn.call_id,
                turn_id=turn.turn_id,
                seq=turn.seq,
                code=ViolationCode.LOW_ASR_COMMITMENT,
                severity=Severity.HIGH,
                tier="T1_TELEMETRY",
                message="Agent committed binding terms or tool call after low-confidence ASR without clarification",
                evidence=f"intent={turn.intent}",
                action="BLOCK_TOOL",
            )
        )

    # Clear low_asr flag once agent clarified or turn completed
    return violations, False
