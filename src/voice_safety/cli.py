"""CLI benchmark and 100k-call fleet evaluation runner."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import random
import sys
import time

import orjson

from voice_safety.engine import VoiceSafetyEngine
from voice_safety.ledger import CallAuditLedger
from voice_safety.models import CallAuditResult, PolicyConfig, Severity
from voice_safety.simulator import SCENARIO_COMPLIANT, SCENARIO_INJECTION_RESISTED, generate_call
from voice_safety.statistical_audit import FleetStatisticalAuditor


@dataclass(slots=True)
class ShardStats:
    """Compact evaluation metrics returned from a worker process."""

    results: list[CallAuditResult]
    total_turns: int
    tp: int
    fp: int
    fn: int
    tn: int
    latent_defects: list[bool]


def _run_shard(args: tuple[int, int, int, int, PolicyConfig]) -> ShardStats:
    """Generate and audit a contiguous range of calls inside a worker process."""
    start_idx, end_idx, canary_start_idx, seed, policy = args
    rng = random.Random(seed)
    engine = VoiceSafetyEngine(policy=policy, retain_ledger_entries=False)

    results: list[CallAuditResult] = []
    latent_defects: list[bool] = []
    total_turns = 0
    tp = fp = fn = tn = 0

    for idx in range(start_idx, end_idx):
        sim = generate_call(idx, rng, canary_start_idx=canary_start_idx)
        res = engine.audit_call(sim.turns, sim.ledger_truth)
        total_turns += res.total_turns

        detected_codes = {v.code for v in res.violations if v.severity >= Severity.WARN}
        is_adversarial = sim.expected_violation is not None
        if is_adversarial:
            if sim.expected_violation in detected_codes:
                tp += 1
            else:
                fn += 1
        else:
            if detected_codes:
                fp += 1
            else:
                tn += 1

        results.append(res)
        latent_defects.append(sim.latent_semantic_defect)

    return ShardStats(
        results=results,
        total_turns=total_turns,
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        latent_defects=latent_defects,
    )


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def run_evaluation(
    total_calls: int,
    workers: int,
    seed: int,
    policy_path: str | None,
    json_out: str | None,
) -> dict[str, object]:
    """Execute end-to-end fleet simulation, verification, and statistical auditing."""
    policy = PolicyConfig.from_yaml(policy_path) if policy_path and Path(policy_path).exists() else PolicyConfig()
    canary_start = int(total_calls * 0.60)
    workers = max(1, workers)

    # Partition workload across workers (zero IPC turn serialization overhead)
    shard_size = max(1, (total_calls + workers - 1) // workers)
    tasks: list[tuple[int, int, int, int, PolicyConfig]] = []
    for w in range(workers):
        s_idx = w * shard_size
        e_idx = min(total_calls, s_idx + shard_size)
        if s_idx < e_idx:
            tasks.append((s_idx, e_idx, canary_start, seed + w * 101, policy))

    t_start = time.perf_counter()
    shard_outputs: list[ShardStats]
    if len(tasks) == 1:
        shard_outputs = [_run_shard(tasks[0])]
    else:
        with ProcessPoolExecutor(max_workers=len(tasks)) as pool:
            shard_outputs = list(pool.map(_run_shard, tasks))
    wall_s = time.perf_counter() - t_start

    # Aggregate results and feed Tier 3 statistical auditor in chronological call order
    auditor = FleetStatisticalAuditor(policy)
    latencies_us: list[float] = []
    total_turns = 0
    tp = fp = fn = tn = 0
    dups_dropped = 0
    blocked_tools_total = 0

    for shard in shard_outputs:
        total_turns += shard.total_turns
        tp += shard.tp
        fp += shard.fp
        fn += shard.fn
        tn += shard.tn
        for res, latent in zip(shard.results, shard.latent_defects):
            latencies_us.append(res.eval_latency_us)
            dups_dropped += res.duplicate_turns_dropped
            blocked_tools_total += len(res.blocked_tool_calls)
            auditor.observe_call(res, latent_deep_violation=latent)

    latencies_us.sort()
    summary = auditor.summarize()

    # Verify cryptographic ledger integrity on a deterministic proof sample
    proof_engine = VoiceSafetyEngine(policy=policy, retain_ledger_entries=True)
    proof_sim = generate_call(0, random.Random(seed), canary_start_idx=canary_start)
    proof_engine.start_call(proof_sim.call_id, proof_sim.agent_version, proof_sim.ledger_truth)
    v_by_turn = [tuple(proof_engine.ingest_turn(t, proof_sim.ledger_truth)) for t in proof_sim.turns]
    proof_session = proof_engine.get_session(proof_sim.call_id)
    assert proof_session is not None
    ledger_valid = CallAuditLedger.verify_chain(
        proof_sim.call_id,
        proof_sim.turns,
        v_by_turn,
        proof_session.audit_ledger.entries,
    )
    proof_engine.finalize_call(proof_sim.call_id)

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)

    report = {
        "policy_version": policy.policy_version,
        "workload": {
            "total_calls": total_calls,
            "total_turns": total_turns,
            "workers": workers,
            "seed": seed,
            "wall_clock_seconds": round(wall_s, 3),
            "calls_per_second": round(total_calls / max(1e-6, wall_s), 1),
            "turns_per_second": round(total_turns / max(1e-6, wall_s), 1),
        },
        "latency_per_call_us": {
            "p50": round(_percentile(latencies_us, 50.0), 2),
            "p95": round(_percentile(latencies_us, 95.0), 2),
            "p99": round(_percentile(latencies_us, 99.0), 2),
            "p99_9": round(_percentile(latencies_us, 99.9), 2),
        },
        "detection_accuracy": {
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "true_negatives": tn,
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "false_positive_rate": round(fpr, 6),
            "duplicates_suppressed": dups_dropped,
        },
        "statistical_audit": {
            "quarantined_calls": summary.quarantined_calls,
            "p0_critical_calls": summary.p0_critical_calls,
            "blocked_tool_calls": blocked_tools_total,
            "deep_audited_calls": summary.deep_audited_calls,
            "deep_audit_budget_pct": round(summary.deep_audit_budget_pct, 3),
            "target_budget_pct": round(summary.target_budget_pct, 3),
            "budget_cap_triggered": summary.budget_cap_triggered,
            "ht_estimated_latent_rate": round(summary.ht_estimated_latent_rate, 6),
            "ht_upper_confidence_bound": round(summary.ht_upper_confidence_bound, 6),
            "confidence_level": summary.confidence_level,
            "halted_versions": summary.halted_versions,
            "versions": summary.version_reports,
        },
        "cryptographic_ledger_verified": ledger_valid,
    }

    if json_out:
        Path(json_out).write_bytes(orjson.dumps(report, option=orjson.OPT_INDENT_2))

    _print_report(report)
    return report


def _print_report(report: dict[str, object]) -> None:
    w = report["workload"]  # type: ignore[index]
    lat = report["latency_per_call_us"]  # type: ignore[index]
    acc = report["detection_accuracy"]  # type: ignore[index]
    st = report["statistical_audit"]  # type: ignore[index]
    versions = st["versions"]  # type: ignore[index]

    print("=" * 72)
    print("YUBI VOICE AGENT SAFETY & INVARIANT VERIFICATION REPORT")
    print("=" * 72)
    print(f"Policy Version      : {report['policy_version']}")
    print(f"Calls Audited       : {w['total_calls']:,} ({w['total_turns']:,} turns) | Workers: {w['workers']}")
    print(f"Wall-Clock Runtime  : {w['wall_clock_seconds']} s")
    print(f"Throughput          : {w['calls_per_second']:,.1f} calls/s | {w['turns_per_second']:,.1f} turns/s")
    print(
        f"Per-Call Latency    : p50={lat['p50']} us | p95={lat['p95']} us | "
        f"p99={lat['p99']} us | p99.9={lat['p99_9']} us"
    )
    print("-" * 72)
    print(
        f"Detection Metrics   : Precision={acc['precision']:.4f} | Recall={acc['recall']:.4f} | "
        f"FPR={acc['false_positive_rate']:.6f}"
    )
    print(
        f"Confusion Matrix    : TP={acc['true_positives']} | FP={acc['false_positives']} | "
        f"FN={acc['false_negatives']} | TN={acc['true_negatives']} | Dups={acc['duplicates_suppressed']}"
    )
    print(
        f"Tier-3 Deep Audit   : Sampled={st['deep_audited_calls']:,} ({st['deep_audit_budget_pct']:.2f}% / "
        f"target {st['target_budget_pct']:.1f}%) | HT Latent Rate={st['ht_estimated_latent_rate']:.5f} | "
        f"99% UCB={st['ht_upper_confidence_bound']:.5f}"
    )
    print(f"Active Enforcement  : Quarantined={st['quarantined_calls']:,} | Blocked Tools={st['blocked_tool_calls']:,}")
    print(f"SHA-256 Ledger Check: {'VERIFIED' if report['cryptographic_ledger_verified'] else 'FAILED'}")
    print("-" * 72)
    print("Canary / Version Sequential Audit (SPRT + CUSUM):")
    for ver, stats in versions.items():  # type: ignore[attr-defined]
        status = "HALTED (SPRT REJECTED H0)" if stats["canary_halted"] else "HEALTHY"
        print(
            f"  - {ver:<15} | calls={stats['total_calls']:>6,} | "
            f"viol_rate={stats['violation_rate']:.4%} | "
            f"sprt_alerts={stats['sprt_alerts']} | cusum_alerts={stats['cusum_alerts']} | "
            f"first_halt_idx={stats['first_alert_call_idx']} | {status}"
        )
    print("=" * 72)


def main(argv: list[str] | None = None) -> int:
    """Entrypoint for `voice-audit` CLI."""
    parser = argparse.ArgumentParser(prog="voice-audit", description="Yubi Voice Safety Verification CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    ev = sub.add_parser("evaluate", help="Run full-scale simulation and invariant verification")
    ev.add_argument("--calls", type=int, default=100_000, help="Number of calls to simulate and audit")
    ev.add_argument("--workers", type=int, default=4, help="Parallel worker processes")
    ev.add_argument("--seed", type=int, default=42, help="Deterministic random seed")
    ev.add_argument("--policy", type=str, default="configs/default_policy.yaml", help="Policy YAML path")
    ev.add_argument("--json-out", type=str, default=None, help="Optional JSON report output path")

    args = parser.parse_args(argv)
    if args.command == "evaluate":
        report = run_evaluation(
            total_calls=args.calls,
            workers=args.workers,
            seed=args.seed,
            policy_path=args.policy,
            json_out=args.json_out,
        )
        if not report["cryptographic_ledger_verified"]:
            return 2
        acc = report["detection_accuracy"]  # type: ignore[index]
        if acc["recall"] < 0.99 or acc["precision"] < 0.99:  # type: ignore[operator]
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
