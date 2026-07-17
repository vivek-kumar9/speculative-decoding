"""Testing the i.i.d. acceptance assumption underneath Eq. 1.

Read this before using any function here, because the obvious tests are the wrong
ones and this module exists to say why.

Why the MEAN test carries exactly one bit
-----------------------------------------
Because ``alpha_hat = accepted / evaluated`` is the MLE, it is not free to disagree
with the sample mean. Write, for N iterations at *constant* gamma, ``A_i`` for the
accepted count of iteration i. An iteration evaluates ``E_i = A_i + 1{A_i < gamma}``
positions -- the accepted ones plus the single rejection the loop breaks on. Then

    alpha_hat = sum_i A_i / sum_i E_i
              = Abar / (Abar + 1 - p_hat_gamma)

where ``Abar`` is the sample mean accepted and ``p_hat_gamma`` is the observed
fraction of full accepts. Solving for Abar:

    Abar = alpha_hat * (1 - p_hat_gamma) / (1 - alpha_hat)          [sample]

Meanwhile the truncated-geometric model, evaluated at that same alpha_hat, says

    E[A]  = sum_{j=1..gamma} alpha^j = alpha * (1 - alpha^gamma) / (1 - alpha)
                                                                     [model]

**Identical prefactor** ``alpha/(1 - alpha)``. So "sample mean vs model mean" is
algebraically equivalent to comparing ``p_hat_gamma`` against ``alpha_hat^gamma``,
and contains nothing else. The agreement is partly *fit*, not confirmation: the
estimator was chosen to make the means line up, and the only residual freedom is
the full-accept rate. Reporting mean agreement as evidence that the distribution is
geometric is reporting one bit as though it were many.

Worked on the dev pair, backing p_hat out of the observed means:
    gamma=4: p_hat_4 = 0.2140 vs alpha_hat^4 = 0.1988   (+7.7%)
    gamma=6: p_hat_6 = 0.1147 vs alpha_hat^6 = 0.0976   (+17.6%)
Excess full-accepts, growing with gamma -- over-dispersion, visible in the very
numbers whose *means* looked fine.

Why the VARIANCE ratio is also the wrong instrument
---------------------------------------------------
It is a single scalar summarising gamma+1 bins, it has no power at the sample sizes
here, and it silently pools two different mechanisms (below). It answers "is the
shape wrong?" with one noisy number and no diagnosis.

The right instrument: the hazard
--------------------------------
The geometric distribution *is* the constant-hazard model. So estimate

    alpha_k = P(accept at position k | reached position k)

separately for each k in 1..gamma. Under i.i.d., ``alpha_1 = ... = alpha_gamma``.
This is far more powerful (each alpha_k gets its own hundreds of trials rather than
contributing to one scalar) and, unlike a variance ratio, it is *diagnostic*:

  * ``alpha_k`` rising with k  =>  **survivorship**. Iterations that reach position
    k are the selected-easy ones -- the hard prefixes already died. This frailty is
    the same effect that makes ``p_hat_gamma`` exceed ``alpha_hat^gamma``.
  * ``alpha_k`` flat  =>  the constant-hazard model survives at this power.

Two mechanisms, not one
-----------------------
Prompt-level heterogeneity in alpha is itself a mixture, and **mixtures of
geometrics are over-dispersed by construction**. So pooling all iterations and
testing pooled variance conflates:

  1. *between-prompt heterogeneity* -- different prompts have different alpha;
  2. *within-prompt autocorrelation* -- inside one prompt, acceptance runs in
     streaks.

Both inflate dispersion; they are different findings. :func:`decompose` reports the
hazard profile within prompts (mechanism 2) separately from the variance of
alpha_hat across prompts (mechanism 1).

Clustering
----------
Iterations within a prompt share a prefix, a domain and a difficulty, so they are
**not independent**. ``sqrt(2/n)`` on n iterations assumes independence we do not
have and can understate the true standard error several-fold. Every interval here
is a **cluster bootstrap resampling whole prompts**, which is the unit that is
plausibly exchangeable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Sequence

from .speculative import IterationRecord


class ClampedIterationError(ValueError):
    """Raised when budget-clamped iterations would contaminate an analysis."""


def split_clamped(
    records: Sequence[IterationRecord], gamma: int
) -> tuple[list[IterationRecord], list[IterationRecord]]:
    """Partition into (clean, clamped) by whether the full gamma was available.

    The decoder sets ``this_gamma = min(gamma, max(1, budget - 1))``, so each
    generation's final iteration draws from a *different, more truncated*
    distribution. Those iterations bias both the mean and the variance downward --
    precisely the direction of the false negative this module was written to
    correct -- and they break the estimating-equation identity above, which holds
    only at constant gamma.

    They are excluded rather than corrected: they are a tiny minority, and modelling
    a mixture of truncations to save a few percent of the sample would trade a
    clean statement for a fragile one.
    """
    clean = [r for r in records if r.this_gamma == gamma]
    clamped = [r for r in records if r.this_gamma != gamma]
    return clean, clamped


@dataclass(frozen=True)
class HazardBin:
    """One position's acceptance hazard."""

    k: int
    reached: int
    accepted: int
    ci_lo: float = float("nan")
    ci_hi: float = float("nan")

    @property
    def alpha_k(self) -> float:
        return self.accepted / self.reached if self.reached else float("nan")


def hazard_profile(records: Sequence[IterationRecord], gamma: int) -> list[HazardBin]:
    """POOLED alpha_k = P(accept at k | reached k), for k in 1..gamma.

    .. warning::
       **This estimator is confounded by between-prompt heterogeneity and must not
       be read as evidence of within-prompt autocorrelation.**

       A mixture of *constant* hazards produces a *rising pooled* hazard. If prompt
       A has alpha=0.4 and prompt B has alpha=0.9, then the iterations surviving to
       position k are increasingly drawn from B -- so the pooled alpha_k climbs with
       k even though neither prompt has any autocorrelation whatsoever. That is
       survivorship across the mixture, not frailty within a sequence.

       This is not hypothetical: ``tests/test_dispersion.py`` builds exactly that
       case, and the pooled trend CI comes out [0.045, 0.220], confidently
       excluding zero and confidently wrong.

       Use :func:`hazard_profile_stratified` to isolate the within-prompt effect.
       This function remains for the pooled-vs-stratified contrast, which is itself
       the evidence that a mixture is present.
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
    """Within-prompt hazard: alpha_k estimated per prompt, then averaged equally.

    This is the estimator that answers the question we actually care about -- "does
    acceptance autocorrelate *within* a sequence?" -- because averaging per-prompt
    hazards with equal weight removes the composition shift that makes the pooled
    profile climb under a mixture.

    Each prompt contributes one number per position, so a prompt cannot influence
    alpha_k merely by supplying more surviving iterations than the others. Prompts
    with no iterations reaching k are skipped for that k rather than counted as
    zero.

    The ``reached``/``accepted`` fields are summed across prompts for reporting, but
    ``alpha_k`` here is the *stratified mean*, not their ratio -- so read alpha_k,
    not accepted/reached, from these bins.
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
    """Read the stratified alpha_k off a bin from :func:`hazard_profile_stratified`."""
    return getattr(bin_, "_stratified_alpha", bin_.alpha_k)


def constant_hazard_chi2(bins: Sequence[HazardBin]) -> tuple[float, int, float]:
    """Chi-square test of ``alpha_1 = ... = alpha_gamma``. Returns (stat, df, p).

    Standard homogeneity-of-proportions test. **Anti-conservative under
    clustering**: it assumes independent trials, and iterations within a prompt are
    not. Treat its p-value as an upper bound on significance and prefer the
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
    """Compare the observed full-accept rate against ``alpha_hat^gamma``.

    This is the single bit the mean test was carrying, measured *directly* instead
    of backed out of a mean -- and on clean iterations only, so the identity holds.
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
    """Bootstrap a statistic by resampling whole PROMPTS. Returns (point, lo, hi).

    Resampling iterations would assume they are exchangeable, which is exactly the
    assumption under test: iterations within a prompt share a prefix, a domain and a
    difficulty. The prompt is the unit that is plausibly independent, so the prompt
    is what gets resampled.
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
    """Cluster bootstrap for a statistic that needs the cluster STRUCTURE preserved.

    Distinct from :func:`cluster_bootstrap`, which flattens the resample before
    calling the statistic. Anything computed within-prompt-then-averaged must see
    the prompts, not a pooled bag -- flattening would silently turn a stratified
    estimator back into a pooled one, which is the exact confound being controlled.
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
    """Hazard profile with cluster-bootstrap CIs (prompts resampled)."""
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
    """The two mechanisms, held apart."""

    hazard: list[HazardBin] = field(default_factory=list)             # pooled (confounded)
    hazard_stratified: list[HazardBin] = field(default_factory=list)  # within-prompt
    hazard_chi2: float = float("nan")
    hazard_df: int = 0
    hazard_p: float = float("nan")
    # WITHIN-prompt trend on alpha_gamma - alpha_1: isolates autocorrelation.
    trend: float = float("nan")
    trend_lo: float = float("nan")
    trend_hi: float = float("nan")
    # POOLED trend, for contrast. pooled >> within is the signature of a mixture.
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

    Both inflate dispersion, and pooling them and testing pooled variance cannot
    tell them apart. They are different findings with different consequences, so
    they are reported separately:

      * the **hazard profile** (with cluster-bootstrap CIs) speaks to within-prompt
        survivorship;
      * the **spread of alpha_hat across prompts** is the mixture component.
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

    # The trend is computed WITHIN each prompt and then averaged. Computing it on
    # pooled records would measure the mixture instead: under between-prompt
    # heterogeneity the surviving iterations skew toward the easy prompts, so the
    # pooled hazard climbs even when every prompt is individually flat.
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

    # The pooled trend, kept for contrast. pooled >> within is itself the signature
    # of a mixture, and reporting both is what makes the decomposition legible.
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
