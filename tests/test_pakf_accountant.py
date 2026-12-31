"""Checks for the count-revealed accountant. No training or data required."""

import json
import math
import unittest
from decimal import Decimal, localcontext

import numpy as np

from pakf_accountant import account, calibrate


def direct_rdp(n, p, sigma, order):
    """Independent small-order check in ordinary, high-precision arithmetic."""
    with localcontext() as ctx:
        ctx.prec = 60
        p = Decimal(str(p))
        theta = Decimal(1) / Decimal(str(sigma)) ** 2

        def moment(j, mu):
            prev, current = Decimal(1), mu
            for power in range(2, j + 1):
                prev, current = current, mu * current + (power - 1) * theta * prev
            return current

        u = {2: (4 * theta).exp() - 2 * (2 * theta).exp() + theta.exp()}
        for j in range(4, order + 2, 2):
            u[j] = (j * (j - 1) * theta / 2).exp() * (
                moment(j, (2 * j - 1) * theta / 2)
                + ((3 * j * j - j) * theta / 2).exp() * moment(j, (4 * j - 1) * theta / 2)
            )
            u[j - 1] = (u[j - 2] * u[j]).sqrt()

        full = (order * (order - 1) * theta / 2).exp()
        mixture = Decimal(0)
        for k in range(n + 1):
            probability = math.comb(n, k) * p**k * (1 - p) ** (n - k)
            if k == 0:
                term = Decimal(1)
            elif k == n:
                term = full
            else:
                gamma = Decimal(k) / n
                linear = 1 - gamma + gamma * full
                polynomial = 1 + sum(
                    math.comb(order, j) * gamma**j * u[j] for j in range(2, order + 1)
                )
                term = min(linear, polynomial)
            mixture += probability * term
        return float(mixture.ln() / (order - 1))


class AccountantTests(unittest.TestCase):
    def test_direct_mixture_and_odd_orders(self):
        for sigma in [1.0, 3.5, 12.0, 50.0]:
            result = account(7, [0.2, 0.2, 0.7], sigma, max_order=7)
            for row in result["per_order"]:
                order = row["order"]
                expected = 2 * direct_rdp(7, 0.2, sigma, order) + direct_rdp(7, 0.7, sigma, order)
                self.assertTrue(math.isclose(row["total_rdp"], expected, rel_tol=1e-12))

    def test_empty_and_full_counts(self):
        result = account(10, [0.0, 1.0, 1.0], 1.0)
        self.assertEqual(result["per_phase"][0]["rdp_per_round"], 0.0)
        for row in result["per_order"]:
            self.assertAlmostEqual(row["total_rdp"], row["order"])
        # A one-client system has only the two endpoints.
        result = account(1, [0.25], 2.0, max_order=2)
        expected = math.log(0.75 + 0.25 * math.exp(0.25))
        self.assertAlmostEqual(result["per_order"][0]["total_rdp"], expected)

    def test_high_noise_preserves_the_leading_term(self):
        n, p, sigma = 100, 0.1, 1e9
        rdp = account(n, [p], sigma, max_order=2)["per_order"][0]["total_rdp"]
        self.assertAlmostEqual(rdp * sigma**2, p * p + p * (1 - p) / n, places=14)

    def test_mnist_calibration(self):
        schedule = np.repeat([0.5, 0.1, 0.4, 0.2], 15)
        result = calibrate(100, schedule)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["best_order"], 4)
        self.assertEqual(result["rounds"], 60)
        self.assertEqual([r["round_end"] for r in result["per_phase"]], [15, 30, 45, 60])
        self.assertLessEqual(result["epsilon_bound"], 8.0)
        smaller = account(100, schedule, result["sigma"] - 1e-7)
        self.assertGreater(smaller["epsilon_bound"], 8.0)
        # Recheck the actual five-decimal multiplier using the independent formula.
        sigma = math.ceil(result["sigma"] * 1e5) / 1e5
        self.assertEqual(sigma, 3.04838)
        rounded = account(100, schedule, sigma)
        converted = math.log(1e5) / 3
        expected = converted + sum(15 * direct_rdp(100, p, sigma, 4) for p in schedule[::15])
        self.assertAlmostEqual(rounded["epsilon_bound"], expected, places=11)
        self.assertAlmostEqual(rounded["epsilon_bound"], 7.999984431976, places=10)
        self.assertLessEqual(expected, 8.0)
        phase_sum = sum(row["phase_rdp"] for row in rounded["per_phase"])
        self.assertAlmostEqual(phase_sum + converted, expected, places=11)

    def test_sigma_floor_and_invalid_inputs(self):
        self.assertEqual(calibrate(100, [0.1], epsilon=100)["sigma"], 1.0)
        for schedule in [[], [-0.1], [1.1], [np.nan], [[0.1]]]:
            with self.assertRaises(ValueError):
                account(10, schedule, 2)
        for sigma in (0.5, np.inf, np.nan):
            with self.assertRaises(ValueError):
                account(10, [0.1], sigma)
        with self.assertRaises(ValueError):
            calibrate(100, [0.1], max_order=2, epsilon=8.0, delta=1e-5)


if __name__ == "__main__":
    unittest.main()
