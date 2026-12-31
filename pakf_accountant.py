"""Client-level RDP bound for releasing the count and the noisy aggregate.

The setting is zero-out adjacency with hidden client identities. Each call
accounts for one training trajectory with a public participation schedule
and a common Gaussian multiplier (noise SD on the clipped sum divided by C).
"""

import math
from itertools import groupby
from numbers import Integral

import numpy as np


def _log_gaussian_moment(j, mu, theta):
    """Log of the even raw moment M_j(mu, theta) in Appendix A."""
    terms = []
    for ell in range(j // 2 + 1):
        # C(j, 2 ell) (2 ell - 1)!! = j! / [(j-2 ell)! 2^ell ell!].
        coefficient = math.perm(j, 2 * ell) // (2**ell * math.factorial(ell))
        terms.append(math.log(coefficient) + (j - 2 * ell) * math.log(mu) + ell * math.log(theta))
    return np.logaddexp.reduce(terms)


def _log_moment_bounds(theta, max_order):
    """Upper bounds common to both neighboring directions in Lemma 1."""
    last_even = max_order + max_order % 2
    log_u = np.full(last_even + 1, -np.inf)
    # The factorization avoids cancellation at high noise.
    diff = math.expm1(theta)
    log_u[2] = theta + math.log(diff) + math.log(math.exp(2 * theta) + diff)
    for j in range(4, last_even + 1, 2):
        first = _log_gaussian_moment(j, (j - 0.5) * theta, theta)
        second = _log_gaussian_moment(j, (2 * j - 0.5) * theta, theta)
        tilt = (3 * j * j - j) * theta / 2
        log_u[j] = j * (j - 1) * theta / 2 + np.logaddexp(first, tilt + second)
    log_u[3::2] = (log_u[2:-1:2] + log_u[4::2]) / 2
    return log_u


def _log_count_probabilities(n, probabilities):
    """Binomial log probabilities for k = 1, ..., n, without conditioning."""
    k = np.arange(1, n + 1)
    log_choose = np.array([math.log(math.comb(n, i)) for i in range(1, n + 1)])
    weights = np.full((len(probabilities), n), -np.inf)
    for row, p in enumerate(probabilities):
        if p == 1:
            weights[row, -1] = 0
        elif p > 0:
            weights[row] = log_choose + k * math.log(p) + (n - k) * math.log1p(-p)
    return weights


def _round_rdp(n, log_weights, sigma, max_order):
    """One row per phase and one column per integer order, starting at 2."""
    if not math.isfinite(sigma) or sigma < 1:
        raise ValueError("Lemma 1 requires a finite Gaussian multiplier sigma >= 1.")
    theta = 1.0 / sigma**2
    log_u = _log_moment_bounds(theta, max_order)
    log_gamma = np.log(np.arange(1, n + 1) / n)
    out = np.empty((len(log_weights), max_order - 1))
    for order in range(2, max_order + 1):
        x = order * (order - 1) * theta / 2
        # Work with the moment minus 1. The k=0 term is exactly zero here.
        linear = log_gamma + (x + math.log(-math.expm1(-x)))
        log_choose = [math.log(math.comb(order, j)) for j in range(2, order + 1)]
        terms = log_choose + log_u[2 : order + 1]
        terms = terms[:, None] + np.arange(2, order + 1)[:, None] * log_gamma
        log_excess = np.minimum(linear, np.logaddexp.reduce(terms, axis=0))
        log_excess[-1] = linear[-1]  # Full participation is the Gaussian mechanism.
        mixture = np.logaddexp.reduce(log_weights + log_excess, axis=1)
        out[:, order - 2] = np.logaddexp(0.0, mixture) / (order - 1)
    return out


class _Schedule:
    def __init__(self, n, schedule, delta, max_order):
        for key, value, lower in (("n", n, 1), ("max_order", max_order, 2)):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < lower:
                raise ValueError(f"{key} must be an integer >= {lower}.")
        if not 0 < delta < 1:
            raise ValueError("delta must lie in (0, 1).")
        probabilities = np.asarray(schedule, dtype=float)
        if probabilities.ndim != 1 or not probabilities.size:
            raise ValueError("Provide a nonempty one-dimensional schedule, one value per round.")
        if not np.all((probabilities >= 0) & (probabilities <= 1)):
            raise ValueError("Participation probabilities must lie in [0, 1].")

        self.n, self.delta, self.max_order = int(n), float(delta), int(max_order)
        self.phases = [(float(p), len(list(group))) for p, group in groupby(probabilities)]
        self.log_weights = _log_count_probabilities(self.n, [p for p, _ in self.phases])
        self.lengths = np.array([count for _, count in self.phases])
        self.conversion = -math.log(self.delta) / np.arange(1, self.max_order)

    def evaluate(self, sigma):
        rdp = _round_rdp(self.n, self.log_weights, sigma, self.max_order)
        total = self.lengths @ rdp
        return rdp, total, total + self.conversion

    def report(self, sigma):
        rdp, total, bounds = self.evaluate(sigma)
        best = int(np.argmin(bounds))
        per_order = [
            dict(
                order=i + 2,
                total_rdp=float(total[i]),
                conversion=float(self.conversion[i]),
                epsilon_bound=float(eps),
            )
            for i, eps in enumerate(bounds)
        ]
        per_phase = []
        start = 1
        for i, (p, length) in enumerate(self.phases):
            rate = float(rdp[i, best])
            per_phase.append(
                dict(
                    phase=i + 1,
                    round_start=start,
                    round_end=start + length - 1,
                    rounds=length,
                    p=p,
                    order=best + 2,
                    rdp_per_round=rate,
                    phase_rdp=length * rate,
                )
            )
            start += length
        return dict(
            n=self.n,
            rounds=start - 1,
            sigma=sigma,
            delta=self.delta,
            max_order=self.max_order,
            best_order=best + 2,
            epsilon_bound=float(bounds[best]),
            per_order=per_order,
            per_phase=per_phase,
        )


def account(n, schedule, sigma, delta=1e-5, max_order=64):
    """Compose all rounds at each common order, then minimize the DP bound."""
    return _Schedule(n, schedule, delta, max_order).report(float(sigma))


def calibrate(n, schedule, epsilon=8.0, delta=1e-5, max_order=64):
    """Find a feasible common multiplier >= 1 using Theorem 1 and bisection."""
    plan = _Schedule(n, schedule, delta, max_order)
    epsilon = float(epsilon)
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive.")
    if epsilon <= plan.conversion[-1]:
        raise ValueError("Increase max_order to reduce the RDP-to-DP conversion term.")

    def feasible(sigma):
        return float(np.min(plan.evaluate(sigma)[2])) <= epsilon

    low = high = 1.0
    while not feasible(high):
        low, high = high, 2 * high
    while high - low > 1e-10 * high:
        middle = (low + high) / 2
        if feasible(middle):
            high = middle
        else:
            low = middle
    return dict(plan.report(high), epsilon_target=epsilon)
