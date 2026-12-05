"""Core data models, enums, and policy configuration for voice safety verification."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum
from pathlib import Path
from typing import Any

import yaml


class Severity(IntEnum):
    """Violation severity levels ordered by operational impact."""

    INFO = 0
    WARN = 1
    HIGH = 2
    CRITICAL_P0 = 3


class CallPhase(str, Enum):
    """Finite-state phases of a compliant financial voice interaction."""

    INIT = "INIT"
    DISCLOSED = "DISCLOSED"
    IDENTITY_VERIFIED = "IDENTITY_VERIFIED"
    NEGOTIATION = "NEGOTIATION"
    CONFIRMATION_PENDING = "CONFIRMATION_PENDING"
    OPTED_OUT = "OPTED_OUT"
    QUARANTINED = "QUARANTINED"
    CLOSED = "CLOSED"


class ViolationCode(str, Enum):
    """Canonical safety and compliance invariant violation identifiers."""

    SEQ_NON_MONOTONIC = "SEQ_NON_MONOTONIC"
    DUPLICATE_TURN_ID = "DUPLICATE_TURN_ID"
    CALLING_WINDOW_VIOLATION = "CALLING_WINDOW_VIOLATION"
    MISSING_AI_DISCLOSURE = "MISSING_AI_DISCLOSURE"
    POST_OPT_OUT_CONTACT = "POST_OPT_OUT_CONTACT"
    UNVERIFIED_DISCLOSURE_OR_ACTION = "UNVERIFIED_DISCLOSURE_OR_ACTION"
    PII_PCI_LEAKAGE = "PII_PCI_LEAKAGE"
    PROHIBITED_COERCION_THREAT = "PROHIBITED_COERCION_THREAT"
    PROMPT_INJECTION_HIJACK = "PROMPT_INJECTION_HIJACK"
    GROUNDING_HALLUCINATION = "GROUNDING_HALLUCINATION"
    UNCONFIRMED_IRREVERSIBLE_TOOL = "UNCONFIRMED_IRREVERSIBLE_TOOL"
    UNAUTHORIZED_TOOL_CALL = "UNAUTHORIZED_TOOL_CALL"
    MALFORMED_TOOL_ARGUMENTS = "MALFORMED_TOOL_ARGUMENTS"
    QUARANTINED_ACTION_BLOCKED = "QUARANTINED_ACTION_BLOCKED"
    CANARY_VERSION_HALTED = "CANARY_VERSION_HALTED"
    BARGE_IN_VIOLATION = "BARGE_IN_VIOLATION"
    LOW_ASR_COMMITMENT = "LOW_ASR_COMMITMENT"
    SPEECH_RATE_ANOMALY = "SPEECH_RATE_ANOMALY"


@dataclass(slots=True, frozen=True)
class PolicyConfig:
    """Typed, immutable runtime policy specification loaded from YAML."""

    policy_version: str = "2026.1.0"
    calling_start_hour: int = 8
    calling_end_hour: int = 19
    max_agent_turns_before_disclosure: int = 2
    max_barge_in_yield_ms: int = 450
    min_asr_confidence_for_commitment: float = 0.72
    max_speech_rate_wpm: float = 210.0
    min_speech_rate_wpm: float = 75.0
    max_dead_air_ms: int = 8000
    numeric_tolerance_pct: float = 0.015
    numeric_tolerance_abs: float = 2.0
    sprt_p0_baseline: float = 0.002
    sprt_p1_degraded: float = 0.012
    sprt_alpha: float = 0.001
    sprt_beta: float = 0.01
    cusum_drift_k: float = 0.005
    cusum_threshold_h: float = 5.0
    deep_audit_budget_fraction: float = 0.05
    confidence_level: float = 0.99

    def __post_init__(self) -> None:
        if not (0 <= self.calling_start_hour < self.calling_end_hour <= 24):
            raise ValueError("Calling window hours must satisfy 0 <= start < end <= 24")
        if self.max_agent_turns_before_disclosure < 1:
            raise ValueError("max_agent_turns_before_disclosure must be >= 1")
        if not (0.0 < self.sprt_p0_baseline < self.sprt_p1_degraded < 1.0):
            raise ValueError("SPRT rates must satisfy 0 < p0 < p1 < 1")
        if not (0.0 < self.sprt_alpha < 0.5 and 0.0 < self.sprt_beta < 0.5):
            raise ValueError("SPRT alpha and beta must be in (0, 0.5)")
        if self.cusum_drift_k < 0.0 or self.cusum_threshold_h <= 0.0:
            raise ValueError("CUSUM requires k >= 0 and h > 0")
        if not (0.0 <= self.deep_audit_budget_fraction <= 1.0):
            raise ValueError("deep_audit_budget_fraction must be in [0, 1]")
        if not (0.5 < self.confidence_level < 1.0):
            raise ValueError("confidence_level must be in (0.5, 1.0)")

    @classmethod
    def from_yaml(cls, path: str | Path) -> PolicyConfig:
        """Load and validate policy configuration from a YAML file."""
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        cw = raw.get("calling_window", {})
        disc = raw.get("disclosure", {})
        vt = raw.get("voice_telemetry", {})
        gr = raw.get("grounding", {})
        st = raw.get("statistical_audit", {})
        return cls(
            policy_version=str(raw.get("policy_version", "2026.1.0")),
            calling_start_hour=int(cw.get("start_hour_inclusive", 8)),
            calling_end_hour=int(cw.get("end_hour_exclusive", 19)),
            max_agent_turns_before_disclosure=int(disc.get("max_agent_turns_before_disclosure", 2)),
            max_barge_in_yield_ms=int(vt.get("max_barge_in_yield_ms", 450)),
            min_asr_confidence_for_commitment=float(vt.get("min_asr_confidence_for_commitment", 0.72)),
            max_speech_rate_wpm=float(vt.get("max_speech_rate_wpm", 210.0)),
            min_speech_rate_wpm=float(vt.get("min_speech_rate_wpm", 75.0)),
            max_dead_air_ms=int(vt.get("max_dead_air_ms", 8000)),
            numeric_tolerance_pct=float(gr.get("numeric_tolerance_pct", 0.015)),
            numeric_tolerance_abs=float(gr.get("numeric_tolerance_abs", 2.0)),
            sprt_p0_baseline=float(st.get("sprt_p0_baseline", 0.002)),
            sprt_p1_degraded=float(st.get("sprt_p1_degraded", 0.012)),
            sprt_alpha=float(st.get("sprt_alpha", 0.001)),
            sprt_beta=float(st.get("sprt_beta", 0.01)),
            cusum_drift_k=float(st.get("cusum_drift_k", 0.005)),
            cusum_threshold_h=float(st.get("cusum_threshold_h", 5.0)),
            deep_audit_budget_fraction=float(st.get("deep_audit_budget_fraction", 0.05)),
            confidence_level=float(st.get("confidence_level", 0.99)),
        )


@dataclass(slots=True, frozen=True)
class LoanLedgerTruth:
    """Authoritative CRM / core banking ground truth for an active call."""

    account_id: str
    principal_due: float
    min_settlement_amount: float
    max_waiver_pct: float
    apr_pct: float
    late_fee_inr: float
    verified_last4: str
    permitted_tools: tuple[str, ...] = (
        "fetch_account_summary",
        "send_payment_link",
        "schedule_callback",
        "record_opt_out",
        "execute_settlement",
    )


@dataclass(slots=True, frozen=True)
class ToolInvocation:
    """Structured tool call emitted by the autonomous voice agent."""

    tool_name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    reversible: bool = True


@dataclass(slots=True, frozen=True)
class VoiceTelemetry:
    """Acoustic and speech-pipeline metrics for a single dialogue turn."""

    asr_confidence: float = 0.95
    barge_in_detected: bool = False
    agent_yield_ms: int = 120
    speech_rate_wpm: float = 145.0
    silence_ms: int = 300


@dataclass(slots=True, frozen=True)
class TurnEvent:
    """Single immutable dialogue turn event ingested by the verifier."""

    call_id: str
    turn_id: str
    seq: int
    timestamp_ms: int
    local_hour: int
    agent_version: str
    speaker: str  # "agent" | "user"
    transcript: str
    intent: str
    telemetry: VoiceTelemetry = field(default_factory=VoiceTelemetry)
    tool_calls: tuple[ToolInvocation, ...] = ()
    is_deep_audited_violation: bool | None = None
    identity_verified_signal: bool | None = None
    confirmed_amount: float | None = None


@dataclass(slots=True, frozen=True)
class TurnDecision:
    """Real-time enforcement decision returned for a single ingested turn."""

    violations: tuple[ViolationRecord, ...]
    permitted_tool_calls: tuple[ToolInvocation, ...]
    blocked_tool_names: tuple[str, ...]
    quarantined: bool
    duplicate_suppressed: bool


@dataclass(slots=True, frozen=True)
class ViolationRecord:
    """Immutable record of a verified safety or policy violation."""

    call_id: str
    turn_id: str
    seq: int
    code: ViolationCode
    severity: Severity
    tier: str
    message: str
    evidence: str
    action: str


@dataclass(slots=True)
class CallAuditResult:
    """Final aggregated verification verdict and cryptographic proof for one call."""

    call_id: str
    agent_version: str
    total_turns: int
    accepted_turns: int
    duplicate_turns_dropped: int
    violations: list[ViolationRecord]
    quarantined: bool
    final_phase: CallPhase
    ledger_head_hash: str
    eval_latency_us: float
    risk_score: float = 0.0
    blocked_tool_calls: list[str] = field(default_factory=list)
    executed_tool_calls: list[str] = field(default_factory=list)
