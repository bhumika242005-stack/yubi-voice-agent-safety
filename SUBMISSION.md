# Submission Header: Problem 4 – AI Voice Agent Safety & Invariant Verification

- **Candidate Name:** Bhumika Srivastava
- **Institution & Roll Identifier:** Submitted via campus coordinator portal
- **GitHub Repository Link:** https://github.com/bhumika242005-stack/yubi-voice-agent-safety
- **Target Commit Hash:** a96e8c3b3c65bf29f292c7d94de2d8f117f05af5

---
## 1. Problem Definition

Autonomous AI voice agents handling 100,000 daily financial calls (~600k+ turns/day) pose regulatory, financial, and security risks: omitted AI/recording disclosures, contacting opted-out users, leaking PCI/PII, hallucinating settlement amounts/APRs/fees outside CRM truth, executing unconfirmed irreversible tools, violating barge-in SLAs, and prompt-injection hijacks. A production framework must verify 100% of calls deterministically with active tool blocking while detecting canary regressions statistically.

## 2. Solution Approach with Use Case

1. **Live Ingestion:** Each `TurnEvent` and `LoanLedgerTruth` streams into `VoiceSafetyEngine.evaluate_turn()`.
2. **Inline Enforcement:** Tier 0 checks idempotency and ordering; Tiers 1–2 evaluate PII, coercion, telemetry SLAs, LTL state transitions, and ledger grounding, returning `TurnDecision` with `permitted_tool_calls`, `blocked_tool_names`, and quarantine state.
3. **Cryptographic Proof:** Every accepted turn extends a per-call SHA-256 hash chain (`CallAuditLedger`).
4. **Canary Gate:** Tier 3 runs per-version Wald SPRT and CUSUM (`FleetStatisticalAuditor`), automatically quarantining halted canary versions via `release_gate()`.

**Key Trade-Off:** Deterministic safety checks run inline on 100% of calls, while more costly statistical deep audits use a risk-stratified sample of calls.

## 3. User Interface Design

Headless CLI (`voice-audit evaluate`) reports throughput, `p50/p95/p99/p99.9` call latency, precision/recall/FPR, active quarantine/tool-block counts, Tier-3 stratified latent bounds, SHA-256 ledger verification, and SPRT/CUSUM canary status, with `--json-out` for CI/CD integration.

## 4. System Architecture & Technical Approach

Slotted dataclasses (`@dataclass(slots=True)`) and pre-compiled regexes power four tiers:

- **Tier 0 (`ledger.py`, `engine.py`):** Per-call `turn_id` deduplication, non-silent sequence gap/out-of-order alerts, `RLock`-guarded sessions, active quarantine/tool blocking, and `orjson` + SHA-256 hash chaining.
- **Tier 1 (`pii_scanner.py`, `voice_telemetry.py`):** Luhn-validated card, PAN, Aadhaar, UPI, and OTP/CVV detection with speaker asymmetry (user input redacted `INFO`; agent echo `CRITICAL_P0`), coercion patterns, cross-turn injection state, barge-in SLA (`<=450 ms`), and low-ASR commitment gating (`<0.72`).
- **Tier 2 (`temporal_monitor.py`, `grounding.py`):** Deterministic Call Compliance Automaton enforcing calling window `[08, 19)`, independent AI and recording disclosures by turn 2, absorbing opt-out latch, trusted identity gate (`identity_verified_signal` or `verify_identity` word-boundary check), and amount-bound offer confirmation; plus strict finite-number (`NaN`/`Inf`/`bool`-safe) tool-schema and `LoanLedgerTruth` grounding.
- **Tier 3 (`statistical_audit.py`):** Per-version Wald SPRT (`alpha=0.001`, `beta=0.01`, `p0=0.002`, `p1=0.012`), Bernoulli CUSUM (`k=0.005`, `h=5.0`), canary release gate, and BLAKE2b risk-stratified Wilson+FPC bounds tracking latent defects separately from Tier 1/2 violations.

## 5. Invariants, Concurrency & Edge Conditions

Enforced invariants: idempotent deduplication, non-silent out-of-order auditing, absorbing opt-out latch (blocking disguised `closing` pitches), confirmation invalidation on offer changes or amount mismatches, strict tool argument schema validation, and active tool/quarantine blocking.

**Limitations:** Regex transcript grounding does not parse written-out number words (e.g., `"forty thousand"`), and pure Bernoulli risk-stratified sampling is a soft budget unless `enforce_hard_budget=True` is set.

## 6. Empirical Benchmarks & Performance Metrics

Measured on Windows 11, Python 3.13.7, 4 worker processes, `seed=42`, and `configs/default_policy.yaml`. The simulation used 60,000 `v2.4.1-prod` calls at a 0.18% defect rate and 40,000 `v2.5.0-canary` calls at a 2.2% defect rate. All 36 tests passed in 11.14 seconds.

- **Throughput:** `100,000` calls (`596,199` turns) in `26.26 s` (`3,808.1 calls/s`, `22,703.7 turns/s`).
- **Per-Call Latency:** `p50=845.4 µs`, `p95=1,031.2 µs`, `p99=1,384.0 µs`, `p99.9=4,648.41 µs`.
- **Accuracy & Enforcement:** `Precision=1.0000`, `Recall=1.0000`, `FPR=0.000000` (`TP=979`, `FP=0`, `FN=0`, `TN=99,021`, `Dups=89`), `Quarantined=634`, `Blocked Tools=252`.
- **Tier-3 Control:** `v2.4.1-prod` remained `HEALTHY` (`0` SPRT/CUSUM alerts); `v2.5.0-canary` was halted at call `312` (`154` SPRT alerts, `121` CUSUM alerts). Sampled `3.20%` (`3,196` calls); `HT Latent Rate=0.00033`, `99% UCB=0.00173`.

## 7. Trade-Off Analysis & Scalability Limits

- **Correctness vs. Latency:** Adding active `TurnDecision` enforcement, `RLock` thread safety, and strict tool-schema checks increased 100k-call runtime from the earlier `17.92 s` baseline to `26.26 s`, with measured `p99` latency of approximately `1.38 ms`.
- **10x Scale (`1M+ calls/day`):** Single-node CPython processes and in-memory `_seen_turn_ids` hit CPU/RAM limits; remediate via `call_id`-sharded Kafka consumers backed by Redis/RocksDB state and Rust/Hyperscan FFI for Tier-1 scanning.

## 8. AI Assistance Audit Log (Mandatory)

- **Tools Used:** Antigravity AI coding assistant for implementation, adversarial audit, and test expansion.
- **Bugs Diagnosed & Fixed:**
  1. **Grounding `NaN`/Malformed Crash & Confirmation Bypass:** Unvalidated `float(tc.arguments["amount"])` crashed on malformed strings and allowed `float("nan")` to bypass range checks, while `user_confirmed_payment` ignored amount mismatches. Added finite-number schema validation and amount-bound confirmation checks.
  2. **Tier-3 Mixed Sampling & CUSUM Scale:** Initial `cusum_threshold_h=0.08` triggered `101` false production alerts (`h=5.0` fixed), and `sampled_violations` mixed known Tier 1/2 violations into latent estimates. Separated these into `sampled_latent_violations` with Wilson+FPC bounds.