"""Closed-form predictions from Leviathan et al. (2023).

  E[tokens per iteration] = (1 - alpha^(gamma+1)) / (1 - alpha)          [Eq. 1]
  speedup                 = (1 - alpha^(gamma+1)) / ((1 - alpha)(gamma*c + 1))
                                                                    [Thm 3.8]

alpha is the acceptance rate. c is the time of one draft forward pass divided by one
target forward pass. It depends on hardware and implementation, so it has to be measured
and not estimated from parameter counts.

What Eq. 1 says
---------------
The number of accepted tokens is modelled as a capped geometric variable with success
probability ``1 - alpha`` and cap ``gamma + 1``.

At ``gamma = 1`` the formula is ``1 + alpha``, which also follows from simple
arithmetic: ``E = 2*alpha + 1*(1 - alpha) = 1 + alpha``. So a match at gamma=1 only
shows that tokens are counted correctly. The geometric form can only be tested at larger
gamma, for example ``E = 1 + alpha + alpha^2 + alpha^3`` at gamma=3.

The i.i.d. assumption
---------------------
Leviathan assumes that acceptance is i.i.d. across positions, with ``alpha = E(beta)``.
Real text breaks this, because easy stretches stay easy for several tokens. So on real
models Eq. 1 is an approximation and some deviation is expected. The structural test
builds the i.i.d. case synthetically for this reason.
"""

from __future__ import annotations

from dataclasses import dataclass


def expected_tokens_per_iteration(alpha: float, gamma: int) -> float:
    """Leviathan Eq. 1: ``(1 - alpha^(gamma+1)) / (1 - alpha)``.

    .. warning::
       A measured mean that matches this doesn't show that the distribution is geometric.

       ``alpha_hat = accepted/evaluated`` is the MLE, so it is tied to the sample mean. For N iterations at constant gamma with ``A_i`` accepted in iteration i, each evaluates ``E_i = A_i + 1{A_i < gamma}`` positions. So

           alpha_hat = sum A_i / sum E_i = Abar / (Abar + 1 - p_hat_gamma)
       =>  Abar      = alpha_hat (1 - p_hat_gamma) / (1 - alpha_hat)     [sample]

       while this function at the same alpha_hat gives

           E[A]      = alpha_hat (1 - alpha_hat^gamma) / (1 - alpha_hat) [model]

       Comparing the two only compares p_hat_gamma with alpha_hat^gamma. Use :mod:`specdec.dispersion` to test the shape: the geometric model says that ``alpha_k = P(accept at k | reached k)`` is constant.

    The same value is ``sum_{i=0..gamma} alpha^i``, which is used at ``alpha == 1``
    where the closed form is 0/0. There every draft token is accepted and an iteration
    emits gamma+1.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    if gamma < 1:
        raise ValueError(f"gamma must be >= 1, got {gamma}")
    if alpha == 1.0:
        return float(gamma + 1)
    return (1.0 - alpha ** (gamma + 1)) / (1.0 - alpha)


def speedup(alpha: float, gamma: int, c: float) -> float:
    """Leviathan Thm 3.8: expected speedup.

    ``(1 - alpha^(gamma+1)) / ((1 - alpha)(gamma*c + 1))``

    Each iteration costs ``T*c*gamma + T`` (gamma draft runs plus one target run) and
    gives Eq. 1 tokens. The baseline costs ``T`` per token.
    """
    if c < 0:
        raise ValueError(f"c must be >= 0, got {c}")
    return expected_tokens_per_iteration(alpha, gamma) / (gamma * c + 1.0)


def optimal_gamma(alpha: float, c: float, max_gamma: int = 32) -> int:
    """The gamma that maximises :func:`speedup`, found numerically.

    There is no closed form, and the paper does the same. Ties go to the smaller gamma,
    which wastes less draft work for the same predicted speedup.
    """
    best_g, best_s = 1, -1.0
    for g in range(1, max_gamma + 1):
        s = speedup(alpha, g, c)
        if s > best_s:
            best_g, best_s = g, s
    return best_g


def improvement_possible(alpha: float, c: float) -> bool:
    """Leviathan Cor. 3.9: some gamma gives an improvement iff ``alpha > c``.

    If the draft's cost ratio is higher than its acceptance rate, no gamma helps.
    """
    return alpha > c


def accepted_length_pmf(alpha: float, gamma: int) -> list[float]:
    """The full distribution whose mean is Eq. 1.

    Returns ``P(iteration emits k tokens)`` for k in 1..gamma+1, so index i holds the
    probability of emitting ``i + 1`` tokens.

    Under the i.i.d. assumption the accepted count is a truncated geometric:

      P(exactly j accepted) = alpha^j * (1 - alpha)   for j < gamma
      P(all gamma accepted) = alpha^gamma             (the cap)

    An iteration emits one more token than it accepted: the correction or the bonus.

    On real text acceptance is autocorrelated, which gives more full accepts and more
    zero accepts than the geometric model (over-dispersion), while the mean can still be
    close. Comparing the histogram shows this and comparing means doesn't.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    if gamma < 1:
        raise ValueError(f"gamma must be >= 1, got {gamma}")

    pmf = [alpha**j * (1.0 - alpha) for j in range(gamma)]
    pmf.append(alpha**gamma)  # the cap takes the whole tail
    return pmf


def accepted_length_dispersion(alpha: float, gamma: int) -> tuple[float, float]:
    """Mean and variance of emitted tokens per iteration under the i.i.d. model.

    A measured variance above this at the same mean points to over-dispersion.
    """
    pmf = accepted_length_pmf(alpha, gamma)
    mean = sum((k + 1) * p for k, p in enumerate(pmf))
    var = sum(((k + 1) - mean) ** 2 * p for k, p in enumerate(pmf))
    return mean, var


@dataclass(frozen=True)
class TheoryPoint:
    """A prediction with the measurements it came from."""

    alpha: float
    gamma: int
    c: float

    @property
    def expected_tokens(self) -> float:
        return expected_tokens_per_iteration(self.alpha, self.gamma)

    @property
    def predicted_speedup(self) -> float:
        return speedup(self.alpha, self.gamma, self.c)

    def to_dict(self) -> dict[str, float | int]:
        return {
            "alpha": self.alpha,
            "gamma": self.gamma,
            "c": self.c,
            "predicted_tokens_per_iteration": self.expected_tokens,
            "predicted_speedup": self.predicted_speedup,
        }
