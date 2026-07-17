"""Closed-form predictions from Leviathan et al. (2023).

    E[tokens per iteration] = (1 - alpha^(gamma+1)) / (1 - alpha)          [Eq. 1]
    speedup                 = (1 - alpha^(gamma+1)) / ((1 - alpha)(gamma*c + 1))
                                                                      [Thm 3.8]

where alpha is the acceptance rate and c the cost coefficient -- the ratio of one
draft forward pass to one target forward pass. c is a *timing* quantity and depends
on hardware and implementation, so it must be measured, never inferred from
parameter counts.

What Eq. 1 does and does not claim
----------------------------------
The derivation models the number of accepted tokens as a capped geometric variable:
success probability ``1 - alpha``, cap ``gamma + 1``. That structure is only a real
prediction for ``gamma >= 2``.

At ``gamma = 1`` the formula degenerates to ``1 + alpha``, which also falls out of
plain two-outcome arithmetic: ``E = 2*alpha + 1*(1 - alpha) = 1 + alpha``. So
agreement at gamma=1 confirms token *accounting* -- that emitted tokens are counted
correctly -- and says nothing about the geometric structure. Only at gamma >= 3,
where ``E = 1 + alpha + alpha^2 + alpha^3``, does matching the formula constitute
evidence about the algorithm's structure. The tests are written accordingly, and
the gamma=1 case is deliberately not treated as evidence.

The i.i.d. caveat
-----------------
Leviathan assumes the per-position acceptance events are i.i.d. and denotes
``alpha = E(beta)``. Real prefixes violate this: acceptance is autocorrelated
because easy stretches of text are easy for several tokens running. So on real
models Eq. 1 is an approximation, and deviation is expected and explainable rather
than a bug. Exact agreement is only expected under genuinely i.i.d. acceptance,
which is why the structural test synthesises that condition rather than reading it
off a language model.
"""

from __future__ import annotations

from dataclasses import dataclass


def expected_tokens_per_iteration(alpha: float, gamma: int) -> float:
    """Leviathan Eq. 1: ``(1 - alpha^(gamma+1)) / (1 - alpha)``.

    Equivalently ``sum_{i=0..gamma} alpha^i``, which is the form used at
    ``alpha == 1`` where the closed form is 0/0. The sum is the honest limit: with
    alpha=1 every draft token is accepted, so an iteration always emits gamma+1.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    if gamma < 1:
        raise ValueError(f"gamma must be >= 1, got {gamma}")
    if alpha == 1.0:
        return float(gamma + 1)
    return (1.0 - alpha ** (gamma + 1)) / (1.0 - alpha)


def speedup(alpha: float, gamma: int, c: float) -> float:
    """Leviathan Thm 3.8: expected walltime improvement factor.

    ``(1 - alpha^(gamma+1)) / ((1 - alpha)(gamma*c + 1))``

    Each iteration costs ``T*c*gamma + T`` (gamma draft runs plus one target run)
    and yields Eq. 1 tokens, against a baseline cost of ``T`` per token.
    """
    if c < 0:
        raise ValueError(f"c must be >= 0, got {c}")
    return expected_tokens_per_iteration(alpha, gamma) / (gamma * c + 1.0)


def optimal_gamma(alpha: float, c: float, max_gamma: int = 32) -> int:
    """The gamma maximising :func:`speedup`, found numerically.

    The paper does the same ("Since gamma is an integer, it can be easily found
    numerically") -- there is no closed form. Ties resolve to the smaller gamma,
    which is the conservative choice: it wastes less draft compute for the same
    predicted speedup.
    """
    best_g, best_s = 1, -1.0
    for g in range(1, max_gamma + 1):
        s = speedup(alpha, g, c)
        if s > best_s:
            best_g, best_s = g, s
    return best_g


def improvement_possible(alpha: float, c: float) -> bool:
    """Leviathan Cor. 3.9: some gamma yields an improvement iff ``alpha > c``.

    A useful sanity check on a measured pair: if the draft's cost ratio exceeds its
    acceptance rate, no choice of gamma can help and the pairing is wrong.
    """
    return alpha > c


@dataclass(frozen=True)
class TheoryPoint:
    """A prediction, paired with the measurements it was derived from."""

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
