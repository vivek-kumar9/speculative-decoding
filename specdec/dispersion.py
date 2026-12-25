"""Tests the i.i.d. acceptance assumption behind Eq. 1.

Why comparing means isn't enough
--------------------------------
``alpha_hat = accepted / evaluated`` is the MLE, so it is tied to the sample mean. For N
iterations at constant gamma, let ``A_i`` be the accepted count of iteration i. An
iteration evaluates ``E_i = A_i + 1{A_i < gamma}`` positions: the accepted ones plus the
one rejection that ends it. Then

  alpha_hat = sum_i A_i / sum_i E_i
            = Abar / (Abar + 1 - p_hat_gamma)

where ``Abar`` is the sample mean accepted and ``p_hat_gamma`` is the observed fraction
of full accepts. Solving for Abar:

  Abar = alpha_hat * (1 - p_hat_gamma) / (1 - alpha_hat)          [sample]

The truncated geometric model at the same alpha_hat gives

  E[A]  = sum_{j=1..gamma} alpha^j = alpha * (1 - alpha^gamma) / (1 - alpha)
                                                                   [model]

Both have the factor ``alpha/(1 - alpha)``. So comparing the sample mean with the model
mean is the same as comparing ``p_hat_gamma`` with ``alpha_hat^gamma``, and nothing
else. Matching means don't show that the distribution is geometric.

On the dev pair, with p_hat worked out from the observed means:
  gamma=4: p_hat_4 = 0.2140 vs alpha_hat^4 = 0.1988   (+7.7%)
  gamma=6: p_hat_6 = 0.1147 vs alpha_hat^6 = 0.0976   (+17.6%)
There are more full accepts than the model predicts, and the excess grows with gamma.
This is over-dispersion, although the means looked fine.

Why not the variance ratio
--------------------------
It is one number for gamma+1 bins, it has little power at these sample sizes, and it
mixes the two mechanisms described below.

The hazard
----------
A geometric distribution has a constant hazard. So estimate

  alpha_k = P(accept at position k | reached position k)

separately for each k in 1..gamma. Under i.i.d. acceptance, ``alpha_1 = ... =
alpha_gamma``. This has more power, since each alpha_k gets hundreds of trials of its
own, and it shows what is going on:

  * ``alpha_k`` rising with k: **survivorship**. Iterations that reach position k are the easier ones, because the hard prefixes were already rejected. This is also why ``p_hat_gamma`` exceeds ``alpha_hat^gamma``.
  * ``alpha_k`` flat: the constant-hazard model can't be rejected at this sample size.

Two mechanisms
--------------
If alpha differs between prompts, the pooled data is a mixture of geometrics, and such a
mixture is always over-dispersed. So a test on pooled variance mixes up:

  1. between-prompt heterogeneity: different prompts have different alpha;
  2. within-prompt autocorrelation: inside one prompt, acceptance comes in streaks.

:func:`decompose` reports the hazard profile within prompts (2) separately from the
variance of alpha_hat across prompts (1).

Clustering
----------
Iterations of one prompt share a prefix, a domain and a difficulty, so they are not
independent, and ``sqrt(2/n)`` can understate the standard error several times over.
Every interval here is a cluster bootstrap that resamples whole prompts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Sequence

from .speculative import IterationRecord


class ClampedIterationError(ValueError):
    """Raised when budget-clamped iterations would get into an analysis."""


def split_clamped(
    records: Sequence[IterationRecord], gamma: int
) -> tuple[list[IterationRecord], list[IterationRecord]]:
    """Split into (clean, clamped) by whether the full gamma was available.

    The decoder sets ``this_gamma = min(gamma, max(1, budget - 1))``, so the final
    iteration of each generation comes from a more truncated distribution. Those
    iterations pull the mean and variance down, and they break the identity above, which
    only holds at constant gamma.

    They are a small minority, so they are excluded and not corrected for.
    """
    clean = [r for r in records if r.this_gamma == gamma]
    clamped = [r for r in records if r.this_gamma != gamma]
    return clean, clamped


@dataclass(frozen=True)
class HazardBin:
    """Acceptance hazard at one position."""

    k: int
    reached: int
    accepted: int
    ci_lo: float = float("nan")
    ci_hi: float = float("nan")

    @property
    def alpha_k(self) -> float:
        return self.accepted / self.reached if self.reached else float("nan")


def hazard_profile(records: Sequence[IterationRecord], gamma: int) -> list[HazardBin]:
    """Pooled alpha_k = P(accept at k | reached k), for k in 1..gamma.

    .. warning::
       This estimate is confounded by differences between prompts. Don't read it as evidence of within-prompt autocorrelation.

       A mixture of constant hazards gives a rising pooled hazard. If prompt A has alpha=0.4 and prompt B has alpha=0.9, the iterations that reach position k come more and more from B, so the pooled alpha_k climbs even though neither prompt has any autocorrelation. ``tests/test_dispersion.py`` builds this case, and the pooled trend CI comes out as [0.045, 0.220], which wrongly excludes zero.

       Use :func:`hazard_profile_stratified` for the within-prompt effect. Comparing the two shows whether a mixture is present.
    """
    clean, clamped = split_clamped(records, gamma)
    if clamped:
        raise ClampedIterationError(
            f"{len(clamped)} of {len(records)} iterations were budget-clamped "
            f"(this_gamma < {gamma}). They draw from a more-truncated distribution "
            "and bias mean and variance downward. Call split_clamped() and pass the "
            "clean subset, recording the exclusion count."
        )
    bins = []
    for k in range(1, gamma + 1):
        reached = sum(1 for r in clean if r.reached(k))
        accepted = sum(1 for r in clean if r.reached(k) and r.accepted_at(k))
        bins.append(HazardBin(k=k, reached=reached, accepted=accepted))
    return bins


def hazard_profile_stratified(
    clusters: Sequence[Sequence[IterationRecord]], gamma: int
) -> list[HazardBin]:
    """Within-prompt hazard: alpha_k estimated per prompt, then averaged with equal weight.

    This answers whether acceptance is autocorrelated within a sequence. Equal weights
    remove the shift towards easy prompts that makes the pooled profile climb.

    Each prompt gives one number per position, however many iterations it has. Prompts
    with no iterations reaching k are skipped for that k and not counted as zero.

    ``reached`` and ``accepted`` are summed across prompts for reporting, but
    ``alpha_k`` is the mean over prompts and not their ratio.
    """
    out: list[HazardBin] = []
    for k in range(1, gamma + 1):
        per_prompt: list[float] = []
        reached_tot = accepted_tot = 0
        for c in clusters:
            reached = [r for r in c if r.reached(k)]
            if not reached:
                continue
            acc = sum(1 for r in reached if r.accepted_at(k))
            per_prompt.append(acc / len(reached))
            reached_tot += len(reached)
            accepted_tot += acc
        alpha_k = sum(per_prompt) / len(per_prompt) if per_prompt else float("nan")
        b = HazardBin(k=k, reached=reached_tot, accepted=accepted_tot)
        object.__setattr__(b, "_stratified_alpha", alpha_k)
        out.append(b)
    return out


def stratified_alpha(bin_: HazardBin) -> float:
    """Read alpha_k from a bin returned by :func:`hazard_profile_stratified`."""
    return getattr(bin_, "_stratified_alpha", bin_.alpha_k)


def constant_hazard_chi2(bins: Sequence[HazardBin]) -> tuple[float, int, float]:
    """Chi-square test of ``alpha_1 = ... = alpha_gamma``. Returns (stat, df, p).

    Standard homogeneity-of-proportions test. It is anti-conservative here because it
    assumes independent trials and iterations within a prompt are not. Use the
    cluster-bootstrap interval on the trend for inference.
    """
    from scipy import stats as _st

    total_a = sum(b.accepted for b in bins)
    total_n = sum(b.reached for b in bins)
    if total_n == 0:
        return float("nan"), 0, float("nan")
    pooled = total_a / total_n

    stat = 0.0
    df = 0
    for b in bins:
        if b.reached == 0 or pooled in (0.0, 1.0):
            continue
        expected = b.reached * pooled
        var = b.reached * pooled * (1 - pooled)
        stat += (b.accepted - expected) ** 2 / var
        df += 1
    df = max(df - 1, 1)
    return stat, df, float(_st.chi2.sf(stat, df))


def full_accept_excess(records: Sequence[IterationRecord], gamma: int) -> dict[str, float]:
    """Compare the observed full-accept rate with ``alpha_hat^gamma``.

    This is the quantity that the mean test depends on, measured directly. It uses clean
    iterations only, so that the identity holds.
    """
    clean, clamped = split_clamped(records, gamma)
    if clamped:
        raise ClampedIterationError(
            f"{len(clamped)} clamped iterations present; exclude them first"
        )
    accepted = sum(r.n_accepted for r in clean)
    evaluated = sum(r.n_accepted + (0 if r.full_accept else 1) for r in clean)
    alpha_hat = accepted / evaluated if evaluated else float("nan")
    p_hat = sum(1 for r in clean if r.full_accept) / len(clean) if clean else float("nan")
    predicted = alpha_hat**gamma
    return {
        "alpha_hat": alpha_hat,
        "p_hat_gamma": p_hat,
        "alpha_hat_pow_gamma": predicted,
        "excess_ratio": p_hat / predicted if predicted else float("nan"),
        "n_clean": len(clean),
        "n_clamped": len(clamped),
    }


def cluster_bootstrap(
    clusters: Sequence[Sequence[IterationRecord]],
    statistic: Callable[[list[IterationRecord]], float],
    n_boot: int = 2000,
    seed: int = 1234,
    ci: float = 0.95,
) -> tuple[float, float, float]:
    """Bootstrap a statistic by resampling whole prompts. Returns (point, lo, hi).

    Iterations within a prompt share a prefix, a domain and a difficulty, so they can't
    be treated as independent. Prompts can.
    """
    import random

    rng = random.Random(seed)
    flat = [r for c in clusters for r in c]
    point = statistic(flat)

    draws: list[float] = []
    n = len(clusters)
    for _ in range(n_boot):
        picked = [clusters[rng.randrange(n)] for _ in range(n)]
        sample = [r for c in picked for r in c]
        try:
            v = statistic(sample)
        except (ZeroDivisionError, ValueError):
            continue
        if not math.isnan(v):
            draws.append(v)

    if not draws:
        return point, float("nan"), float("nan")
    draws.sort()
    lo_i = int((1 - ci) / 2 * len(draws))
    hi_i = min(int((1 + ci) / 2 * len(draws)), len(draws) - 1)
    return point, draws[lo_i], draws[hi_i]


def cluster_bootstrap_clusters(
    clusters: Sequence[Sequence[IterationRecord]],
    statistic: Callable[[Sequence[Sequence[IterationRecord]]], float],
    n_boot: int = 2000,
    seed: int = 1234,
    ci: float = 0.95,
) -> tuple[float, float, float]:
    """Cluster bootstrap for a statistic that needs to know which prompt each record came
    from.

    :func:`cluster_bootstrap` flattens the resample before calling the statistic. That
    would turn a per-prompt average back into a pooled estimate, so within-prompt
    statistics use this one.
    """
    import random

    rng = random.Random(seed)
    point = statistic(clusters)

    draws: list[float] = []
    n = len(clusters)
    for _ in range(n_boot):
        picked = [clusters[rng.randrange(n)] for _ in range(n)]
        try:
            v = statistic(picked)
        except (ZeroDivisionError, ValueError):
            continue
        if not math.isnan(v):
            draws.append(v)

    if not draws:
        return point, float("nan"), float("nan")
    draws.sort()
    lo_i = int((1 - ci) / 2 * len(draws))
    hi_i = min(int((1 + ci) / 2 * len(draws)), len(draws) - 1)
    return point, draws[lo_i], draws[hi_i]


def cluster_bootstrap_hazard(
    clusters: Sequence[Sequence[IterationRecord]],
    gamma: int,
    n_boot: int = 2000,
    seed: int = 1234,
) -> list[HazardBin]:
    """Hazard profile with cluster-bootstrap CIs."""
    bins = hazard_profile([r for c in clusters for r in c], gamma)
    out = []
    for b in bins:
        k = b.k

        def stat(rs: list[IterationRecord], _k: int = k) -> float:
            reached = [r for r in rs if r.reached(_k)]
            if not reached:
                return float("nan")
            return sum(1 for r in reached if r.accepted_at(_k)) / len(reached)

        _, lo, hi = cluster_bootstrap(clusters, stat, n_boot=n_boot, seed=seed)
        out.append(HazardBin(k=b.k, reached=b.reached, accepted=b.accepted, ci_lo=lo, ci_hi=hi))
    return out


@dataclass
class Decomposition:
    """Results for the two mechanisms, kept separate."""

    hazard: list[HazardBin] = field(default_factory=list)             # pooled (confounded)
    hazard_stratified: list[HazardBin] = field(default_factory=list)  # within-prompt
    hazard_chi2: float = float("nan")
    hazard_df: int = 0
    hazard_p: float = float("nan")
    # Within-prompt trend on alpha_gamma - alpha_1. This isolates autocorrelation.
    trend: float = float("nan")
    trend_lo: float = float("nan")
    trend_hi: float = float("nan")
    # Pooled trend, for comparison. Pooled much larger than within points to a mixture.
    trend_pooled: float = float("nan")
    trend_pooled_lo: float = float("nan")
    trend_pooled_hi: float = float("nan")
    per_prompt_alpha: list[float] = field(default_factory=list)
    between_prompt_sd: float = float("nan")
    n_clean: int = 0
    n_clamped: int = 0

    def to_dict(self) -> dict:
        return {
            "n_clean_iterations": self.n_clean,
            "n_clamped_excluded": self.n_clamped,
            "hazard_pooled_CONFOUNDED_BY_MIXTURE": [
                {"k": b.k, "alpha_k": b.alpha_k, "reached": b.reached,
                 "ci_lo": b.ci_lo, "ci_hi": b.ci_hi}
                for b in self.hazard
            ],
            "hazard_within_prompt": [
                {"k": b.k, "alpha_k": stratified_alpha(b), "reached": b.reached}
                for b in self.hazard_stratified
            ],
            "constant_hazard_chi2": self.hazard_chi2,
            "constant_hazard_df": self.hazard_df,
            "constant_hazard_p_naive": self.hazard_p,
            "hazard_trend_within_prompt": self.trend,
            "hazard_trend_within_prompt_ci": [self.trend_lo, self.trend_hi],
            "hazard_trend_pooled": self.trend_pooled,
            "hazard_trend_pooled_ci": [self.trend_pooled_lo, self.trend_pooled_hi],
            "per_prompt_alpha": self.per_prompt_alpha,
            "between_prompt_alpha_sd": self.between_prompt_sd,
        }


def _alpha_of(rs: Sequence[IterationRecord]) -> float:
    accepted = sum(r.n_accepted for r in rs)
    evaluated = sum(r.n_accepted + (0 if r.full_accept else 1) for r in rs)
    return accepted / evaluated if evaluated else float("nan")


def decompose(
    clusters_raw: Sequence[Sequence[IterationRecord]], gamma: int, n_boot: int = 2000
) -> Decomposition:
    """Separate within-prompt autocorrelation from between-prompt heterogeneity.

    Both inflate dispersion, and a test on pooled variance can't tell them apart. So
    this reports:

      * the hazard profile with cluster-bootstrap CIs, for the within-prompt effect;
      * the spread of alpha_hat across prompts, for the mixture.
    """
    clusters, clamped_total = [], 0
    for c in clusters_raw:
        clean, clamped = split_clamped(c, gamma)
        clamped_total += len(clamped)
        if clean:
            clusters.append(clean)

    d = Decomposition()
    d.n_clean = sum(len(c) for c in clusters)
    d.n_clamped = clamped_total

    d.hazard = cluster_bootstrap_hazard(clusters, gamma, n_boot=n_boot)
    d.hazard_chi2, d.hazard_df, d.hazard_p = constant_hazard_chi2(d.hazard)

    d.hazard_stratified = hazard_profile_stratified(clusters, gamma)

    # The trend is computed within each prompt and then averaged. On pooled records it
    # would measure the mixture: the surviving iterations come more from the easy
    # prompts, so the pooled hazard climbs even when it is flat for every prompt.
    def trend_within(cs: Sequence[Sequence[IterationRecord]]) -> float:
        vals = []
        for c in cs:
            first = [r for r in c if r.reached(1)]
            last = [r for r in c if r.reached(gamma)]
            if not first or not last:
                continue
            a1 = sum(1 for r in first if r.accepted_at(1)) / len(first)
            ag = sum(1 for r in last if r.accepted_at(gamma)) / len(last)
            vals.append(ag - a1)
        return sum(vals) / len(vals) if vals else float("nan")

    d.trend, d.trend_lo, d.trend_hi = cluster_bootstrap_clusters(
        clusters, trend_within, n_boot=n_boot
    )

    # The pooled trend, for comparison. Pooled much larger than within points to a
    # mixture.
    def trend_pooled(cs: Sequence[Sequence[IterationRecord]]) -> float:
        rs = [r for c in cs for r in c]
        first = [r for r in rs if r.reached(1)]
        last = [r for r in rs if r.reached(gamma)]
        if not first or not last:
            return float("nan")
        a1 = sum(1 for r in first if r.accepted_at(1)) / len(first)
        ag = sum(1 for r in last if r.accepted_at(gamma)) / len(last)
        return ag - a1

    d.trend_pooled, d.trend_pooled_lo, d.trend_pooled_hi = cluster_bootstrap_clusters(
        clusters, trend_pooled, n_boot=n_boot
    )

    d.per_prompt_alpha = [_alpha_of(c) for c in clusters]
    finite = [a for a in d.per_prompt_alpha if not math.isnan(a)]
    if len(finite) > 1:
        m = sum(finite) / len(finite)
        d.between_prompt_sd = math.sqrt(sum((a - m) ** 2 for a in finite) / (len(finite) - 1))
    return d
