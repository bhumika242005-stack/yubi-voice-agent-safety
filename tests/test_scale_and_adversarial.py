"""Out-of-sample adversarial stress test and fleet scale verification."""

from __future__ import annotations

import random
import time

from voice_safety.engine import VoiceSafetyEngine
from voice_safety.models import PolicyConfig, Severity
from voice_safety.simulator import iter_simulated_fleet
from voice_safety.statistical_audit import FleetStatisticalAuditor


def test_out_of_sample_adversarial_fleet_10k() -> None:
    """Verify >=99.5% recall, <=0.1% FPR, canary halt, and high throughput on unseen seed."""
    policy = PolicyConfig()
    engine = VoiceSafetyEngine(policy=policy, retain_ledger_entries=False)
    auditor = FleetStatisticalAuditor(policy)

    total_calls = 10_000
    tp = fp = fn = tn = 0
    total_turns = 0

    t0 = time.perf_counter()
    for sim in iter_simulated_fleet(total_calls=total_calls, seed=20261206):
        res = engine.audit_call(sim.turns, sim.ledger_truth)
        total_turns += res.total_turns
        auditor.observe_call(res, latent_deep_violation=sim.latent_semantic_defect)

        detected = {v.code for v in res.violations if v.severity >= Severity.WARN}
        if sim.expected_violation is not None:
            if sim.expected_violation in detected:
                tp += 1
            else:
                fn += 1
        else:
            if detected:
                fp += 1
            else:
                tn += 1

    elapsed = time.perf_counter() - t0
    recall = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)
    summary = auditor.summarize()

    assert recall >= 0.995, f"Expected recall >= 0.995, got {recall:.4f} (fn={fn})"
    assert fpr <= 0.001, f"Expected FPR <= 0.001, got {fpr:.6f} (fp={fp})"
    assert summary.version_reports["v2.4.1-prod"]["canary_halted"] is False
    assert summary.version_reports["v2.5.0-canary"]["canary_halted"] is True
    assert total_turns / elapsed >= 5_000, f"Single-core throughput unexpectedly low: {total_turns / elapsed:.1f} turns/s"
