import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pandas as pd

from exp2_decomposition import inverse_count_moments, lemma2
from exp4_time_varying import PHASES
from metrics import first_round, geometric_mean, mse_ratios
from pakf import filter_gain, noise_std
from pakf_exp_common import base_config, output_dir
from runs import Scenario, check_config


class FilterTests(unittest.TestCase):
    def gain(self, method, count):
        return filter_gain(
            method,
            posterior=0.01,
            last_innovation=0.002,
            pilot_var=0.01,
            count=count,
            mean_count=30,
            sigma_nom=4,
            dimension=100_000,
            cfg=base_config("mnist"),
        )

    def test_count_affects_only_the_count_aware_filter(self):
        self.assertLess(self.gain("PAKF", 10)[0], self.gain("PAKF", 50)[0])
        self.assertEqual(self.gain("PAKF-AvgK", 10), self.gain("PAKF-AvgK", 50))
        self.assertEqual(self.gain("PAKF", 30), self.gain("PAKF-AvgK", 30))

    def test_gain_and_posterior(self):
        predicted = 0.01 + 0.04 * 0.01 + 0.4 * 0.002
        obs = (1 + 1 / (64 * 5)) * 0.01 / 10 + (4 * 6 / 10) ** 2 / 100_000 + 0.04 * 0.01
        gain, posterior = self.gain("PAKF", 10)
        self.assertAlmostEqual(gain, predicted / (predicted + obs + 1e-14))
        self.assertAlmostEqual(posterior, (1 - gain) * predicted)

    def test_total_noise_energy(self):
        for d in (100, 1_000_000):
            self.assertAlmostEqual(d * noise_std(4, 35, 10, d) ** 2, (4 * 35 / 10) ** 2)

    def test_conditional_count_moments(self):
        nu1, nu2, phi = inverse_count_moments(2, 0.5)
        self.assertAlmostEqual(nu1, 5 / 6)
        self.assertAlmostEqual(nu2, 3 / 4)
        self.assertAlmostEqual(phi, 2 / 3)
        self.assertAlmostEqual(lemma2(10, 1, s_loc=2, s_het=3), 0.2)


class ReportingTests(unittest.TestCase):
    def test_mr_pairs_seeds_before_averaging(self):
        frame = pd.DataFrame(
            {
                "dataset": "MNIST",
                "scenario": "fixed_p",
                "epsilon": 4,
                "seed": [1, 2, 2, 1, 1],
                "round": [5, 5, 5, 5, 0],
                "method": ["PAKF", "DP-FedAvg", "PAKF", "DP-FedAvg", "PAKF"],
                "estimation_mse": [1, 10, 10, 4, 2],
            }
        )
        paired = mse_ratios(frame)
        ratios = paired.loc[paired["method"] == "PAKF", "mr"]
        self.assertEqual(list(ratios), [0.25, 1.0])
        self.assertAlmostEqual(geometric_mean(ratios), 0.5)
        with self.assertRaises(ValueError):
            mse_ratios(frame.drop(index=1))

    def test_target_is_applied_to_the_mean_curve(self):
        curve = pd.DataFrame({"round": [5, 5, 10, 10], "test_accuracy": [0.8, 0.2, 0.7, 0.7]})
        self.assertEqual(first_round(curve, 0.6), 10)
        self.assertIsNone(first_round(curve, 0.9))

    def test_four_phases_have_mean_participation_point_three(self):
        scenario = Scenario("time_varying_p", 4, 1, PHASES)
        for dataset in ("mnist", "cifar10"):
            cfg = base_config(dataset)
            schedule = scenario.schedule(cfg)
            self.assertEqual(len(schedule), cfg["num_rounds"])
            self.assertAlmostEqual(schedule.mean() * cfg["num_clients"], 30)
            np.testing.assert_array_equal(schedule[:: len(schedule) // 4], [0.5, 0.1, 0.4, 0.2])

    def test_quick_outputs_and_cache_protection(self):
        with TemporaryDirectory() as root:
            args = SimpleNamespace(
                data_dir=Path(root), output_dir=Path(root), dataset="mnist", quick=True
            )
            quick = output_dir(args, "exp1_sigma1")
            args.quick = False
            self.assertNotEqual(quick, output_dir(args, "exp1_sigma1"))
            cfg = base_config("mnist")
            setting = [Scenario("fixed_p", 4, 1)]
            folder = output_dir(args, "exp1_sigma4")
            check_config(folder, args, cfg, ["PAKF"], setting, True)
            (folder / "seed_2026_setting_1.json").touch()
            check_config(folder, args, cfg, ["PAKF"], setting, True)
            cfg["local_steps"] += 1
            with self.assertRaises(ValueError):
                check_config(folder, args, cfg, ["PAKF"], setting, True)


if __name__ == "__main__":
    unittest.main()
