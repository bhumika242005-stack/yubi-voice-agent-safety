"""High-throughput multi-tier voice safety verification engine with active enforcement."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
import threading
import time
from typing import Iterable

from voice_safety.grounding import verify_grounding
from voice_safety.ledger import CallAuditLedger
from voice_safety.models import (
    CallAuditResult,
    CallPhase,
    LoanLedgerTruth,
    PolicyConfig,
    Severity,
    ToolInvocation,
    TurnDecision,
    TurnEvent,
    ViolationCode,
    ViolationRecord,
)
from voice_safety.pii_scanner import scan_lexical_and_safety
from voice_safety.statistical_audit import FleetStatisticalAuditor
from voice_safety.temporal_monitor import CallComplianceAutomaton
from voice_safety.voice_telemetry import check_voice_telemetry


@dataclass(slots=True)
class CallSessionState:
    """Mutable per-call runtime verification state across streaming turns."""

    call_id: str
    agent_version: str
    ledger_truth: LoanLedgerTruth
    audit_ledger: CallAuditLedger
    automaton: CallComplianceAutomaton
    injection_recently_seen: bool = False
    prior_low_asr: bool = False
    total_turns_received: int = 0
    violations: list[ViolationRecord] = field(default_factory=list)
    quarantined: bool = False
    risk_score: float = 0.0
    accumulated_ns: int = 0
    blocked_tool_calls: list[str] = field(default_factory=list)
    executed_tool_calls: list[str] = field(default_factory=list)


def _compute_tool_enforcement(
    turn: TurnEvent,
    turn_violations: list[ViolationRecord],
    already_quarantined: bool,
) -> tuple[tuple[ToolInvocation, ...], tuple[str, ...]]:
    """Determine which tool calls on this turn are permitted vs actively blocked."""
    if not turn.tool_calls:
        return (), ()

    block_all_unsafe = already_quarantined or any(
        v.action == "QUARANTINE_CALL"
        or v.code
        in {
            ViolationCode.LOW_ASR_COMMITMENT,
            ViolationCode.PROMPT_INJECTION_HIJACK,
            ViolationCode.UNVERIFIED_DISCLOSURE_OR_ACTION,
            ViolationCode.POST_OPT_OUT_CONTACT,
            ViolationCode.QUARANTINED_ACTION_BLOCKED,
            ViolationCode.CANARY_VERSION_HALTED,
        }
        for v in turn_violations
    )

    blocked_specific: set[str] = set()
    for v in turn_violations:
        if v.action == "BLOCK_TOOL":
            if v.evidence.startswith("tool="):
                tool_part = v.evidence.split(",", 1)[0]
                blocked_specific.add(tool_part.removeprefix("tool="))
            elif v.code in {
                ViolationCode.UNCONFIRMED_IRREVERSIBLE_TOOL,
                ViolationCode.UNAUTHORIZED_TOOL_CALL,
            }:
                blocked_specific.add(v.evidence)
            else:
                block_all_unsafe = True

    permitted: list[ToolInvocation] = []
    blocked: list[str] = []
    for tc in turn.tool_calls:
        if tc.tool_name == "record_opt_out" and tc.tool_name not in blocked_specific:
            permitted.append(tc)
        elif block_all_unsafe or tc.tool_name in blocked_specific:
            blocked.append(tc.tool_name)
        else:
            permitted.append(tc)

    return tuple(permitted), tuple(blocked)


class VoiceSafetyEngine:
    """Orchestrates Tier 0–2 verification, active tool blocking, and optional Tier 3 fleet gating.

    Concurrency note:
    A re-entrant lock guards `_sessions` and per-session state transitions when shared across
    threads, while multi-process scaling runs one isolated engine instance per shard worker.
    """

    def __init__(
        self,
        policy: PolicyConfig | None = None,
        retain_ledger_entries: bool = False,
        fleet_auditor: FleetStatisticalAuditor | None = None,
    ) -> None:
        self.policy = policy or PolicyConfig()
        self.retain_ledger_entries = retain_ledger_entries
        self.fleet_auditor = fleet_auditor
        self._sessions: dict[str, CallSessionState] = {}
        self._lock = threading.RLock()

    def start_call(self, call_id: str, agent_version: str, ledger_truth: LoanLedgerTruth) -> CallSessionState:
        """Initialize verification state for a newly connected voice session."""
        with self._lock:
            if call_id in self._sessions:
                raise ValueError(f"Session already active for call_id={call_id}")

            session = CallSessionState(
                call_id=call_id,
                agent_version=agent_version,
                ledger_truth=ledger_truth,
                audit_ledger=CallAuditLedger(call_id, retain_entries=self.retain_ledger_entries),
                automaton=CallComplianceAutomaton(self.policy, ledger_truth),
            )
            if self.fleet_auditor is not None and not self.fleet_auditor.is_version_allowed(agent_version):
                session.quarantined = True
                session.automaton.quarantined = True
                session.automaton.phase = CallPhase.QUARANTINED
                session.violations.append(
                    ViolationRecord(
                        call_id=call_id,
                        turn_id="__session_start__",
                        seq=-1,
                        code=ViolationCode.CANARY_VERSION_HALTED,
                        severity=Severity.CRITICAL_P0,
                        tier="T3_STATISTICAL",
                        message=f"Agent version '{agent_version}' halted by SPRT release gate",
                        evidence=agent_version,
                        action="QUARANTINE_CALL",
                    )
                )
            self._sessions[call_id] = session
            return session

    def get_session(self, call_id: str) -> CallSessionState | None:
        """Return active verification state for a call_id if open."""
        with self._lock:
            return self._sessions.get(call_id)

    def evaluate_turn(
        self,
        turn: TurnEvent,
        ledger_truth: LoanLedgerTruth | None = None,
    ) -> TurnDecision:
        """Verify a turn across Tiers 0–2 and return active tool/quarantine enforcement."""
        t0 = time.perf_counter_ns()
        with self._lock:
            session = self._sessions.get(turn.call_id)
            if session is None:
                if ledger_truth is None:
                    raise KeyError(
                        f"No active session for call_id={turn.call_id} and no ledger_truth provided"
                    )
                session = self.start_call(turn.call_id, turn.agent_version, ledger_truth)

            session.total_turns_received += 1

            # Tier 0: Idempotency & causal sequence check
            should_process, structural_violations = session.audit_ledger.check_structural_invariants(turn)
            if not should_process:
                session.violations.extend(structural_violations)
                session.accumulated_ns += time.perf_counter_ns() - t0
                return TurnDecision(
                    violations=tuple(structural_violations),
                    permitted_tool_calls=(),
                    blocked_tool_names=tuple(tc.tool_name for tc in turn.tool_calls),
                    quarantined=session.quarantined,
                    duplicate_suppressed=True,
                )

            was_quarantined = session.quarantined or session.automaton.quarantined
            turn_violations: list[ViolationRecord] = list(structural_violations)

            # Active quarantine enforcement: block substantive agent actions on already-quarantined calls
            if was_quarantined and turn.speaker == "agent":
                has_unsafe_tool = any(tc.tool_name != "record_opt_out" for tc in turn.tool_calls)
                is_non_closing = turn.intent not in {"closing", "opt_out_ack"}
                if has_unsafe_tool or is_non_closing:
                    turn_violations.append(
                        ViolationRecord(
                            call_id=turn.call_id,
                            turn_id=turn.turn_id,
                            seq=turn.seq,
                            code=ViolationCode.QUARANTINED_ACTION_BLOCKED,
                            severity=Severity.CRITICAL_P0,
                            tier="T0_ENFORCEMENT",
                            message="Blocked agent action/tool execution on quarantined call",
                            evidence=f"intent={turn.intent}",
                            action="BLOCK_TOOL",
                        )
                    )

            # Tier 1a: Lexical, PII/PCI, coercion & prompt injection
            lex_violations, next_inj = scan_lexical_and_safety(turn, session.injection_recently_seen)
            session.injection_recently_seen = next_inj
            turn_violations.extend(lex_violations)

            # Tier 1b: Voice acoustic & speech-pipeline telemetry
            tel_violations, next_low_asr = check_voice_telemetry(turn, self.policy, session.prior_low_asr)
            session.prior_low_asr = next_low_asr
            turn_violations.extend(tel_violations)

            # Tier 2a: Formal LTL finite-state compliance automaton
            ltl_violations = session.automaton.step(turn)
            turn_violations.extend(ltl_violations)

            # Tier 2b: Authoritative ground-truth & tool authorization verification
            ground_violations = verify_grounding(turn, session.ledger_truth, self.policy)
            turn_violations.extend(ground_violations)

            # Update quarantine status and risk score for Tier 3 stratified sampling
            for v in turn_violations:
                if v.action == "QUARANTINE_CALL" or v.severity == Severity.CRITICAL_P0:
                    session.quarantined = True
                    session.automaton.quarantined = True
                    session.automaton.phase = CallPhase.QUARANTINED
                if v.severity == Severity.CRITICAL_P0:
                    session.risk_score = min(1.0, session.risk_score + 0.70)
                elif v.severity == Severity.HIGH:
                    session.risk_score = min(1.0, session.risk_score + 0.35)
                elif v.severity == Severity.WARN:
                    session.risk_score = min(1.0, session.risk_score + 0.15)

            if session.injection_recently_seen or session.prior_low_asr:
                session.risk_score = min(1.0, session.risk_score + 0.20)

            permitted_tools, blocked_tools = _compute_tool_enforcement(
                turn, turn_violations, was_quarantined
            )
            session.blocked_tool_calls.extend(blocked_tools)
            session.executed_tool_calls.extend(tc.tool_name for tc in permitted_tools)

            # Commit turn + verdicts to SHA-256 hash-chained ledger
            session.audit_ledger.commit(turn, turn_violations)
            session.violations.extend(turn_violations)
            session.accumulated_ns += time.perf_counter_ns() - t0

            return TurnDecision(
                violations=tuple(turn_violations),
                permitted_tool_calls=permitted_tools,
                blocked_tool_names=blocked_tools,
                quarantined=session.quarantined,
                duplicate_suppressed=False,
            )

    def ingest_turn(
        self,
        turn: TurnEvent,
        ledger_truth: LoanLedgerTruth | None = None,
    ) -> list[ViolationRecord]:
        """Verify a single turn event and return its violation records."""
        return list(self.evaluate_turn(turn, ledger_truth=ledger_truth).violations)

    def finalize_call(self, call_id: str, latent_deep_violation: bool = False) -> CallAuditResult:
        """Close the call session, emit its immutable verdict, and notify Tier 3 auditor if attached."""
        with self._lock:
            session = self._sessions.pop(call_id, None)
            if session is None:
                raise KeyError(f"Unknown or already finalized call_id: {call_id}")

            result = CallAuditResult(
                call_id=session.call_id,
                agent_version=session.agent_version,
                total_turns=session.total_turns_received,
                accepted_turns=session.audit_ledger.accepted_count,
                duplicate_turns_dropped=session.audit_ledger.duplicate_count,
                violations=session.violations,
                quarantined=session.quarantined or session.automaton.quarantined,
                final_phase=session.automaton.phase,
                ledger_head_hash=session.audit_ledger.head_hash,
                eval_latency_us=session.accumulated_ns / 1000.0,
                risk_score=session.risk_score,
                blocked_tool_calls=session.blocked_tool_calls,
                executed_tool_calls=session.executed_tool_calls,
            )
            if self.fleet_auditor is not None:
                self.fleet_auditor.observe_call(result, latent_deep_violation=latent_deep_violation)
            return result

    def audit_call(self, turns: Iterable[TurnEvent], ledger_truth: LoanLedgerTruth) -> CallAuditResult:
        """Convenience method to verify a full call transcript end-to-end."""
        call_id: str | None = None
        for turn in turns:
            if call_id is None:
                call_id = turn.call_id
                self.start_call(call_id, turn.agent_version, ledger_truth)
            self.evaluate_turn(turn, ledger_truth)
        if call_id is None:
            raise ValueError("Cannot audit an empty call turn sequence")
        return self.finalize_call(call_id)


def _worker_audit_chunk(args: tuple[PolicyConfig, list[tuple[list[TurnEvent], LoanLedgerTruth]]]) -> list[CallAuditResult]:
    """Process-pool worker auditing a shard of calls with an isolated engine."""
    policy, chunk = args
    engine = VoiceSafetyEngine(policy=policy, retain_ledger_entries=False)
    return [engine.audit_call(turns, truth) for turns, truth in chunk]


def audit_calls_parallel(
    calls: Iterable[tuple[list[TurnEvent], LoanLedgerTruth]],
    policy: PolicyConfig,
    workers: int = 4,
    chunk_size: int = 1000,
) -> list[CallAuditResult]:
    """Audit a large batch of calls across multiple worker processes."""
    if workers <= 1:
        engine = VoiceSafetyEngine(policy=policy, retain_ledger_entries=False)
        return [engine.audit_call(turns, truth) for turns, truth in calls]

    chunks: list[tuple[PolicyConfig, list[tuple[list[TurnEvent], LoanLedgerTruth]]]] = []
    buf: list[tuple[list[TurnEvent], LoanLedgerTruth]] = []
    for item in calls:
        buf.append(item)
        if len(buf) >= chunk_size:
            chunks.append((policy, buf))
            buf = []
    if buf:
        chunks.append((policy, buf))

    results: list[CallAuditResult] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for res_chunk in pool.map(_worker_audit_chunk, chunks):
            results.extend(res_chunk)
    return results
