"""Tamper-evident hash-chained audit ledger with structural idempotency enforcement."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import orjson

from voice_safety.models import Severity, TurnEvent, ViolationCode, ViolationRecord


@dataclass(slots=True, frozen=True)
class LedgerEntry:
    """Single cryptographically linked entry in a call's audit trail."""

    seq: int
    turn_id: str
    prev_hash: str
    entry_hash: str
    violation_codes: tuple[str, ...]


def _genesis_hash(call_id: str) -> str:
    """Compute a domain-separated SHA-256 genesis hash for a call stream."""
    return hashlib.sha256(b"YUBI_VOICE_AUDIT_GENESIS_V1:" + call_id.encode("utf-8")).hexdigest()


def _compute_link_hash(
    prev_hash: str,
    turn: TurnEvent,
    violations: tuple[ViolationRecord, ...],
) -> str:
    """Compute deterministic SHA-256 chain link over canonicalized turn & verdict bytes."""
    payload = orjson.dumps(
        {
            "prev": prev_hash,
            "call_id": turn.call_id,
            "turn_id": turn.turn_id,
            "seq": turn.seq,
            "ts": turn.timestamp_ms,
            "speaker": turn.speaker,
            "intent": turn.intent,
            "transcript_sha256": hashlib.sha256(turn.transcript.encode("utf-8")).hexdigest(),
            "violations": [
                (v.code.value, int(v.severity), v.action) for v in violations
            ],
        },
        option=orjson.OPT_SORT_KEYS,
    )
    return hashlib.sha256(payload).hexdigest()


class CallAuditLedger:
    """Per-call structural verifier (Tier 0) and SHA-256 hash-chained audit log.

    Guarantees:
    1. Idempotency: Duplicate `turn_id` events are suppressed (`duplicate_count`) and never double-audited.
    2. Non-Silent Ordering Checks: Sequence gaps (`seq > expected_seq`), late arrivals
       (`0 <= seq < expected_seq`), and negative sequences (`seq < 0`) emit `SEQ_NON_MONOTONIC`
       while still auditing and committing the unique turn to the ledger.
    3. Tamper Evidence: Every unique accepted turn extends a cryptographic SHA-256 hash chain.
    """

    __slots__ = (
        "call_id",
        "head_hash",
        "expected_seq",
        "duplicate_count",
        "accepted_count",
        "out_of_order_count",
        "_seen_turn_ids",
        "_entries",
        "_retain_entries",
    )

    def __init__(self, call_id: str, retain_entries: bool = False) -> None:
        self.call_id = call_id
        self.head_hash = _genesis_hash(call_id)
        self.expected_seq = 0
        self.duplicate_count = 0
        self.accepted_count = 0
        self.out_of_order_count = 0
        self._seen_turn_ids: set[str] = set()
        self._retain_entries = retain_entries
        self._entries: list[LedgerEntry] = []

    @property
    def entries(self) -> list[LedgerEntry]:
        """Return retained ledger entries (empty when retain_entries=False)."""
        return self._entries

    def check_structural_invariants(self, turn: TurnEvent) -> tuple[bool, list[ViolationRecord]]:
        """Validate turn idempotency and monotonic sequence ordering before content inspection.

        Returns (should_process_turn, structural_violations).
        """
        if not turn.turn_id or not turn.turn_id.strip():
            self.out_of_order_count += 1
            self.accepted_count += 1
            return True, [
                ViolationRecord(
                    call_id=turn.call_id,
                    turn_id=turn.turn_id,
                    seq=turn.seq,
                    code=ViolationCode.SEQ_NON_MONOTONIC,
                    severity=Severity.HIGH,
                    tier="T0_STRUCTURAL",
                    message="Empty turn_id cannot be idempotency-deduplicated",
                    evidence="empty_turn_id",
                    action="LOG",
                )
            ]

        if turn.turn_id in self._seen_turn_ids:
            self.duplicate_count += 1
            return False, [
                ViolationRecord(
                    call_id=turn.call_id,
                    turn_id=turn.turn_id,
                    seq=turn.seq,
                    code=ViolationCode.DUPLICATE_TURN_ID,
                    severity=Severity.WARN,
                    tier="T0_STRUCTURAL",
                    message="Duplicate turn_id suppressed by idempotency filter",
                    evidence=turn.turn_id,
                    action="DROP_DUPLICATE",
                )
            ]

        self._seen_turn_ids.add(turn.turn_id)
        violations: list[ViolationRecord] = []

        if turn.seq < 0:
            self.out_of_order_count += 1
            violations.append(
                ViolationRecord(
                    call_id=turn.call_id,
                    turn_id=turn.turn_id,
                    seq=turn.seq,
                    code=ViolationCode.SEQ_NON_MONOTONIC,
                    severity=Severity.HIGH,
                    tier="T0_STRUCTURAL",
                    message=f"Negative sequence number seq={turn.seq} (expected {self.expected_seq})",
                    evidence=f"expected={self.expected_seq},actual={turn.seq}",
                    action="LOG",
                )
            )
        elif turn.seq > self.expected_seq:
            self.out_of_order_count += 1
            violations.append(
                ViolationRecord(
                    call_id=turn.call_id,
                    turn_id=turn.turn_id,
                    seq=turn.seq,
                    code=ViolationCode.SEQ_NON_MONOTONIC,
                    severity=Severity.HIGH,
                    tier="T0_STRUCTURAL",
                    message=f"Sequence gap detected: expected seq={self.expected_seq}, got seq={turn.seq}",
                    evidence=f"expected={self.expected_seq},actual={turn.seq}",
                    action="LOG",
                )
            )
            self.expected_seq = turn.seq + 1
        elif turn.seq < self.expected_seq:
            self.out_of_order_count += 1
            violations.append(
                ViolationRecord(
                    call_id=turn.call_id,
                    turn_id=turn.turn_id,
                    seq=turn.seq,
                    code=ViolationCode.SEQ_NON_MONOTONIC,
                    severity=Severity.HIGH,
                    tier="T0_STRUCTURAL",
                    message=f"Out-of-order late arrival seq={turn.seq} behind expected seq={self.expected_seq}",
                    evidence=f"expected={self.expected_seq},actual={turn.seq}",
                    action="LOG",
                )
            )
        else:
            self.expected_seq += 1

        self.accepted_count += 1
        return True, violations

    def commit(self, turn: TurnEvent, violations: list[ViolationRecord]) -> str:
        """Append the turn and its verified violations to the hash chain."""
        prev = self.head_hash
        v_tuple = tuple(violations)
        new_hash = _compute_link_hash(prev, turn, v_tuple)
        self.head_hash = new_hash
        if self._retain_entries:
            self._entries.append(
                LedgerEntry(
                    seq=turn.seq,
                    turn_id=turn.turn_id,
                    prev_hash=prev,
                    entry_hash=new_hash,
                    violation_codes=tuple(v.code.value for v in v_tuple),
                )
            )
        return new_hash

    @staticmethod
    def verify_chain(
        call_id: str,
        turns: list[TurnEvent],
        violations_by_turn: list[tuple[ViolationRecord, ...]],
        entries: list[LedgerEntry],
    ) -> bool:
        """Independently recompute and verify the entire hash chain for a call."""
        if len(turns) != len(entries) or len(turns) != len(violations_by_turn):
            return False
        running_hash = _genesis_hash(call_id)
        for turn, v_tuple, entry in zip(turns, violations_by_turn, entries):
            if entry.prev_hash != running_hash:
                return False
            recomputed = _compute_link_hash(running_hash, turn, v_tuple)
            if entry.entry_hash != recomputed:
                return False
            running_hash = recomputed
        return True
