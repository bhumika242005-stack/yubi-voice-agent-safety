"""Tier 3 streaming statistical auditing: SPRT, CUSUM drift, canary release gate, and stratified sampling."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math

from voice_safety.models import CallAuditResult, PolicyConfig, Severity


@dataclass(slots=True)
class AgentVersionMonitor:
    """Per-agent-version sequential hypothesis test (Wald SPRT) and Bernoulli CUSUM tracker."""

    agent_version: str
    p0: float
    p1: float
    upper_bound: float
    lower_bound: float
    cusum_k: float
    cusum_h: float
    total_calls: int = 0
    violating_calls: int = 0
    p0_critical_calls: int = 0
    sprt_llr: float = 0.0
    sprt_alerts: int = 0
    first_alert_call_idx: int | None = None
    cusum_stat: float = 0.0
    cusum_alerts: int = 0
    canary_halted: bool = False
    _log_pos: float = field(init=False)
    _log_neg: float = field(init=False)

    def __post_init__(self) -> None:
        if not (0.0 < self.p0 < self.p1 < 1.0):
            raise ValueError(f"SPRT requires 0 < p0 < p1 < 1, got p0={self.p0}, p1={self.p1}")
        if self.cusum_k < 0.0 or self.cusum_h <= 0.0:
            raise ValueError(f"CUSUM requires k >= 0 and h > 0, got k={self.cusum_k}, h={self.cusum_h}")
        self._log_pos = math.log(self.p1 / self.p0)
        self._log_neg = math.log((1.0 - self.p1) / (1.0 - self.p0))

    def observe(self, has_violation: bool, has_p0_critical: bool) -> None:
        """Update SPRT log-likelihood ratio and one-sided Bernoulli CUSUM for one call."""
        self.total_calls += 1
        x = 1.0 if has_violation else 0.0
        if has_violation:
            self.violating_calls += 1
            self.sprt_llr += self._log_pos
        else:
            self.sprt_llr += self._log_neg

        if has_p0_critical:
            self.p0_critical_calls += 1

        if self.sprt_llr >= self.upper_bound:
            self.sprt_alerts += 1
            self.canary_halted = True
            if self.first_alert_call_idx is None:
                self.first_alert_call_idx = self.total_calls
            self.sprt_llr = 0.0
        elif self.sprt_llr <= self.lower_bound:
            self.sprt_llr = 0.0

        # One-sided Bernoulli CUSUM for sustained upward shift above p0 + k
        self.cusum_stat = max(0.0, self.cusum_stat + (x - self.p0 - self.cusum_k))
        if self.cusum_stat >= self.cusum_h:
            self.cusum_alerts += 1
            self.cusum_stat = 0.0


@dataclass(slots=True)
class StratumCounter:
    """Counts and inclusion probability for a single risk-stratified deep-audit bucket."""

    name: str
    inclusion_prob: float
    population_n: int = 0
    sampled_n: int = 0
    sampled_latent_violations: int = 0
    sampled_known_violations: int = 0


@dataclass(slots=True, frozen=True)
class FleetAuditSummary:
    """Aggregated statistical report across the entire audited call fleet."""

    total_calls: int
    total_violating_calls: int
    p0_critical_calls: int
    quarantined_calls: int
    deep_audited_calls: int
    deep_audit_budget_pct: float
    target_budget_pct: float
    budget_cap_triggered: bool
    ht_estimated_latent_rate: float
    ht_upper_confidence_bound: float
    confidence_level: float
    halted_versions: tuple[str, ...]
    version_reports: dict[str, dict[str, float | int | bool | None]]


def _deterministic_unit_hash(call_id: str) -> float:
    """Map call_id deterministically to [0.0, 1.0) via BLAKE2b for reproducible sampling."""
    digest = hashlib.blake2b(call_id.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big") / float(1 << 64)


def _z_for_confidence(confidence_level: float) -> float:
    if confidence_level >= 0.995:
        return 2.807
    if confidence_level >= 0.99:
        return 2.576
    if confidence_level >= 0.95:
        return 1.960
    return 1.645


class FleetStatisticalAuditor:
    """Fleet-scale Tier 3 statistical monitor combining SPRT, CUSUM, release gates, and HT bounds.

    Sampling Note:
    - Risk-stratified Bernoulli inclusion probabilities scale proportionally with
      `policy.deep_audit_budget_fraction`. Under extreme violation spikes where many calls
      enter HIGH risk, actual sampled fraction may exceed the nominal target unless
      `enforce_hard_budget=True` is enabled (which stops sampling past the cap and
      excludes post-cap calls from the unbiased stratified estimator).
    - `ht_estimated_latent_rate` estimates *newly discovered* Tier-3 latent defects only,
      kept strictly distinct from 100%-observed Tier 1/2 deterministic violations.
    """

    def __init__(self, policy: PolicyConfig, enforce_hard_budget: bool = False) -> None:
        self.policy = policy
        self.enforce_hard_budget = enforce_hard_budget
        self._upper = math.log((1.0 - policy.sprt_beta) / policy.sprt_alpha)
        self._lower = math.log(policy.sprt_beta / (1.0 - policy.sprt_alpha))
        self._versions: dict[str, AgentVersionMonitor] = {}

        budget = policy.deep_audit_budget_fraction
        self._strata: dict[str, StratumCounter] = {
            "HIGH": StratumCounter("HIGH", inclusion_prob=min(1.0, budget * 6.0)),
            "MEDIUM": StratumCounter("MEDIUM", inclusion_prob=min(1.0, budget * 2.0)),
            "LOW": StratumCounter("LOW", inclusion_prob=min(1.0, budget * 0.6)),
        }
        self._total_calls = 0
        self._total_violating = 0
        self._p0_critical = 0
        self._quarantined = 0
        self._deep_audited = 0
        self._budget_cap_triggered = False

    def _get_version_monitor(self, version: str) -> AgentVersionMonitor:
        mon = self._versions.get(version)
        if mon is None:
            mon = AgentVersionMonitor(
                agent_version=version,
                p0=self.policy.sprt_p0_baseline,
                p1=self.policy.sprt_p1_degraded,
                upper_bound=self._upper,
                lower_bound=self._lower,
                cusum_k=self.policy.cusum_drift_k,
                cusum_h=self.policy.cusum_threshold_h,
            )
            self._versions[version] = mon
        return mon

    def is_version_allowed(self, agent_version: str) -> bool:
        """Return False if SPRT has halted this agent_version."""
        mon = self._versions.get(agent_version)
        return True if mon is None else not mon.canary_halted

    def halted_versions(self) -> tuple[str, ...]:
        """Return sorted tuple of all canary/agent versions currently halted."""
        return tuple(sorted(ver for ver, mon in self._versions.items() if mon.canary_halted))

    def release_gate(self, requested_version: str, fallback_version: str) -> str:
        """Enforce canary halt by routing halted versions back to a healthy fallback version."""
        if self.is_version_allowed(requested_version):
            return requested_version
        return fallback_version

    def _assign_stratum(self, result: CallAuditResult) -> StratumCounter:
        if result.quarantined or result.risk_score >= 0.65:
            return self._strata["HIGH"]
        if result.risk_score >= 0.25 or len(result.violations) > 0:
            return self._strata["MEDIUM"]
        return self._strata["LOW"]

    def observe_call(
        self,
        result: CallAuditResult,
        latent_deep_violation: bool = False,
    ) -> bool:
        """Record a completed CallAuditResult and decide if deep semantic audit is triggered.

        Returns True if the call was selected into the stratified deep-audit sample.
        """
        self._total_calls += 1
        actionable = [v for v in result.violations if v.severity >= Severity.WARN]
        has_violation = len(actionable) > 0
        has_p0 = any(v.severity == Severity.CRITICAL_P0 for v in actionable)

        if has_violation:
            self._total_violating += 1
        if has_p0:
            self._p0_critical += 1
        if result.quarantined:
            self._quarantined += 1

        mon = self._get_version_monitor(result.agent_version)
        mon.observe(has_violation=has_violation, has_p0_critical=has_p0)

        stratum = self._assign_stratum(result)

        # If hard budget cap is active and exhausted (past initial 100-call burn-in), skip sampling
        if (
            self.enforce_hard_budget
            and self._total_calls > 100
            and (self._deep_audited + 1) > math.ceil(self._total_calls * self.policy.deep_audit_budget_fraction)
        ):
            self._budget_cap_triggered = True
            return False

        stratum.population_n += 1
        sampled = _deterministic_unit_hash(result.call_id) < stratum.inclusion_prob
        if sampled:
            self._deep_audited += 1
            stratum.sampled_n += 1
            if latent_deep_violation:
                stratum.sampled_latent_violations += 1
            if has_violation:
                stratum.sampled_known_violations += 1
        return sampled

    def summarize(self) -> FleetAuditSummary:
        """Compute post-stratified latent violation rate estimate and conservative Wilson+FPC bound."""
        n_pop_audited = sum(st.population_n for st in self._strata.values())
        n_total = max(1, self._total_calls)
        denom_est = max(1, n_pop_audited)
        z = _z_for_confidence(self.policy.confidence_level)
        z2 = z * z

        latent_total_est = 0.0
        combined_var_total = 0.0

        for st in self._strata.values():
            if st.population_n == 0:
                continue
            if st.sampled_n == 0:
                # Unsampled stratum contributes worst-case upper variance placeholder
                combined_var_total += (st.population_n * 0.5) ** 2
                continue

            p_hat_h = st.sampled_latent_violations / st.sampled_n
            latent_total_est += st.population_n * p_hat_h

            # Wilson half-width provides valid non-zero uncertainty even for n=1 or k=0
            n_h = st.sampled_n
            wilson_half = (
                z * math.sqrt((p_hat_h * (1.0 - p_hat_h) + z2 / (4.0 * n_h)) / n_h)
            ) / (1.0 + z2 / n_h)
            fpc_sq = max(0.0, (st.population_n - n_h) / max(1, st.population_n - 1))
            se_h_sq = ((wilson_half / z) ** 2) * fpc_sq
            combined_var_total += (st.population_n ** 2) * se_h_sq

        ht_rate = latent_total_est / denom_est
        se_rate = math.sqrt(combined_var_total) / denom_est
        upper_bound = min(1.0, ht_rate + z * se_rate)

        version_reports: dict[str, dict[str, float | int | bool | None]] = {}
        for ver, mon in sorted(self._versions.items()):
            version_reports[ver] = {
                "total_calls": mon.total_calls,
                "violating_calls": mon.violating_calls,
                "violation_rate": mon.violating_calls / max(1, mon.total_calls),
                "p0_critical_calls": mon.p0_critical_calls,
                "sprt_alerts": mon.sprt_alerts,
                "cusum_alerts": mon.cusum_alerts,
                "first_alert_call_idx": mon.first_alert_call_idx,
                "canary_halted": mon.canary_halted,
            }

        return FleetAuditSummary(
            total_calls=self._total_calls,
            total_violating_calls=self._total_violating,
            p0_critical_calls=self._p0_critical,
            quarantined_calls=self._quarantined,
            deep_audited_calls=self._deep_audited,
            deep_audit_budget_pct=(self._deep_audited / n_total) * 100.0,
            target_budget_pct=self.policy.deep_audit_budget_fraction * 100.0,
            budget_cap_triggered=self._budget_cap_triggered,
            ht_estimated_latent_rate=ht_rate,
            ht_upper_confidence_bound=upper_bound,
            confidence_level=self.policy.confidence_level,
            halted_versions=self.halted_versions(),
            version_reports=version_reports,
        )
