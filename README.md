# Yubi Voice Agent Safety & Invariant Verification Engine

**Problem Statement 4:** *AI Voice Agent Safety & Invariant Verification* — Continuous runtime safety auditing, active tool/quarantine enforcement, and statistical fleet monitoring for autonomous AI voice agents operating at **100,000+ daily calls**.

## Architecture Overview

To audit 100,000+ daily calls (~600k+ turns/day) with zero silent drops, active downstream tool blocking, and statistical canary control, the engine implements a 4-tier verification pipeline:

```text
TurnEvent Stream ──► [Tier 0: Structural & Ledger] ──► Idempotency (turn_id), gap/out-of-order detection,
                           │                            active quarantine/tool blocking, SHA-256 hash chain
                           ▼
                     [Tier 1: Lexical & Telemetry]  ──► Luhn PCI/PAN/Aadhaar/OTP/UPI redaction, coercion,
                           │                            prompt-injection tracking, barge-in SLA, ASR gating
                           ▼
                     [Tier 2: Formal LTL & Truth]   ──► Call Compliance Automaton (Calling Window, independent
                           │                            AI + Recording Disclosures, DNC Opt-Out Latch, Trusted
                           │                            Identity Gate, Amount-Bound Offer Confirmation)
                           │                            + LoanLedgerTruth Numeric & Tool-Schema Grounding
                           ▼
                     [Tier 3: Fleet Statistical]    ──► Per-Version Wald SPRT + Bernoulli CUSUM Canary Gate
                                                        + Risk-Stratified Wilson+FPC Latent Defect Bounds
```

## Implemented Behavior & Known Limitations

- **Active Enforcement:** `VoiceSafetyEngine.evaluate_turn()` returns a `TurnDecision` separating permitted vs. blocked `ToolInvocation`s and halts subsequent unsafe actions on quarantined calls or SPRT-halted canary versions.
- **Regex Grounding Scope:** Tier-2 transcript grounding deterministically parses numeric currency figures (prefix/suffix INR/Rs/₹), APR/interest rates, waivers, late fees, and principal mentions. Written-out number words (e.g., `"forty thousand"`) and split multi-turn clauses are deferred to Tier-3 deep auditing.
- **Tier-3 Sampling Semantics:** Risk-stratified sampling scales from `deep_audit_budget_fraction`. Under extreme attack spikes where many calls enter `HIGH` risk, pure Bernoulli sampling can exceed nominal budget unless `FleetStatisticalAuditor(..., enforce_hard_budget=True)` is enabled (post-cap calls are excluded from the unbiased stratified estimator). Tier-3 estimates newly discovered latent defects separately from 100%-observed Tier 1/2 violations.

## Repository Layout

```text
yubi-challenge-4/
├── README.md
├── SUBMISSION.md
├── Dockerfile
├── Makefile
├── pyproject.toml
├── uv.lock
├── configs/
│   └── default_policy.yaml
├── src/voice_safety/
│   ├── models.py             # Slotted dataclasses, TurnDecision, validated YAML PolicyConfig
│   ├── ledger.py             # Tier 0 idempotency, monotonic/gap seq checks, SHA-256 hash chain
│   ├── pii_scanner.py        # Tier 1 Luhn PCI/PII scanner, redactor, coercion & injection guards
│   ├── voice_telemetry.py    # Tier 1 barge-in yield SLA, ASR confidence gating, WPM bounds
│   ├── temporal_monitor.py   # Tier 2 LTL finite-state Call Compliance Automaton
│   ├── grounding.py          # Tier 2 strict tool-schema & numeric LoanLedgerTruth grounding
│   ├── statistical_audit.py  # Tier 3 Wald SPRT, CUSUM, canary release gate, Wilson+FPC bounds
│   ├── engine.py             # Thread-safe streaming & parallel verification with enforcement
│   ├── simulator.py          # Adversarial 100k-call financial voice traffic generator
│   └── cli.py                # CLI runner & benchmark report generator (`voice-audit`)
└── tests/
    ├── test_invariants.py
    ├── test_temporal_ltl.py
    ├── test_pii_and_grounding.py
    ├── test_statistical_audit.py
    └── test_scale_and_adversarial.py
```

## One-Command Execution

### Local (`uv` / `make`)
Runs the 36-test pytest suite (unit, Hypothesis property-based, and 10k-call out-of-sample tests) followed by the 100,000-call benchmark (~36 seconds total):

```bash
make run
```

Or directly via `uv`:

```bash
uv sync --frozen --extra dev
uv run --frozen pytest && uv run --frozen voice-audit evaluate --calls 100000 --workers 4
```

### Docker (Optional Containerized Run)

```bash
docker build -t yubi-voice-safety .
docker run --rm yubi-voice-safety
```
