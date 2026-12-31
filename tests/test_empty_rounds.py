"""Exercise round scheduling with scripted observations and no local training."""

import contextlib
import copy
import io
import unittest
from unittest.mock import patch

import numpy as np
import torch

import pakf_exp_common as common
from pakf import filter_gain, noise_std

METHODS = ("DP-FedAvg", "DP-FedProx", "DP-FedAdam", "DP-FedAvg-EMA", "DiSK-FL", "PAKF-AvgK", "PAKF")


class EmptyRoundTests(unittest.TestCase):
    def simulate(self, schedule, observation=1.0, methods=METHODS, clipping=6.0):
        cfg = common.base_config("mnist")
        cfg.update(
            num_clients=2,
            clipping_threshold=clipping,
            num_rounds=len(schedule),
            test_interval=1,
            reference_interval=1,
            warmup_rounds=0,
            min_learning_rate_factor=1.0,
        )
        model = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            model.weight.zero_()

        # Read out the parameter after each round so even a small update is visible.
        def readout(dataset, model, data, cfg):
            return model.weight.item()

        with (
            patch.object(common, "DEVICE", torch.device("cpu")),
            patch.object(common.np.random, "default_rng") as rng,
            patch.object(
                common,
                "init_models",
                return_value=(model, {m: copy.deepcopy(model) for m in methods}),
            ),
            patch.object(common, "evaluate_accuracy", side_effect=readout),
            patch.object(
                common, "random_like_params", return_value={"weight": torch.zeros(1, 1)}
            ) as noise,
            patch.object(common, "reference_gradient", return_value={"weight": torch.zeros(1, 1)}),
            patch.object(
                common,
                "aggregate_directions",
                return_value=({"weight": torch.full((1, 1), observation)}, 0.0, abs(observation)),
            ) as observe,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            rng.return_value.random.return_value = np.array([0.25, 0.5])
            result = common.run_federated_once(
                "mnist", cfg, {}, [], methods, 2026, 1, schedule, 1.0, 0.1, "test"
            )
        return result, noise.call_count, observe.call_count

    def test_current_innovation_only_affects_later_gains(self):
        def gains(observation):
            rows, _, _ = self.simulate([0.95, 0.95], observation)
            return [r["gain"] for r in rows["gain"] if r["method"] == "PAKF"]

        small, large = gains(0.1), gains(2.0)
        self.assertEqual(small[0], large[0])
        self.assertLess(small[1], large[1])

    def test_empty_draw_preserves_the_model_and_update_history(self):
        rows, draws, calls = self.simulate([0.95, 0.1, 0.95])
        # Same expected count and two identical observations without the gap.
        control, _, _ = self.simulate([2 / 3, 2 / 3])
        self.assertEqual(draws, 2)
        self.assertEqual(calls, 2 * len(METHODS))
        for row in rows["round"]:
            if row["round"] == 2:
                self.assertEqual(row["active_clients"], 0)
                self.assertEqual(row["server_step_size"], 0)
                for field in (
                    "gain",
                    "innovation_mse",
                    "noise_std_per_coordinate",
                    "clipping_fraction",
                ):
                    self.assertIsNone(row[field])
        self.assertEqual({row["round"] for row in rows["mse"]}, {0, 1, 3})
        for method in METHODS:
            with self.subTest(method=method):
                values = [r["test_accuracy"] for r in rows["accuracy"] if r["method"] == method]
                self.assertEqual(values[1], values[2])
                window = [
                    r["final_window_accuracy"] for r in rows["round"] if r["method"] == method
                ]
                self.assertEqual(window, values[1:])
                expected = [
                    r["test_accuracy"] for r in control["accuracy"] if r["method"] == method
                ]
                self.assertEqual([values[0], values[1], values[3]], expected)

    def test_all_empty_rounds_still_have_scheduled_evaluations(self):
        rows, draws, calls = self.simulate([0.1, 0.1])
        self.assertEqual((draws, calls), (0, 0))
        self.assertEqual(len(rows["accuracy"]), 3 * len(METHODS))
        self.assertEqual(len(rows["mse"]), len(METHODS))
        self.assertTrue(all(r["gain"] is None for r in rows["gain"]))
        self.assertTrue(all(r["final_accuracy_last10_rounds"] == 0 for r in rows["summary"]))

    def test_expk_changes_the_gain_count_only(self):
        methods = ("PAKF", "PAKF-AvgK", "PAKF-ExpK")
        # With two clients and draws 0.25 and 0.5, counts are 2, 0, 1.
        result, draws, calls = self.simulate([0.75, 0.1, 0.4], methods=methods, clipping=0.1)
        self.assertEqual((draws, calls), (2, 6))
        rows = {(r["round"], r["method"]): r for r in result["round"]}
        for m, initial, last in zip(methods, (2, 2.5 / 3, 1.5), (1, 2.5 / 3, 0.8)):
            self.assertAlmostEqual(rows[1, m]["gain_count"], initial)
            self.assertIsNone(rows[2, m]["gain_count"])
            self.assertAlmostEqual(rows[3, m]["gain_count"], last)
            self.assertEqual(rows[1, m]["noise_std_per_coordinate"], 0.05)
            self.assertEqual(rows[3, m]["noise_std_per_coordinate"], 0.1)
        self.assertLess(rows[1, "PAKF-AvgK"]["gain"], rows[1, "PAKF-ExpK"]["gain"])
        self.assertLess(rows[1, "PAKF-ExpK"]["gain"], rows[1, "PAKF"]["gain"])
        control, _, _ = self.simulate([0.75, 0.4], methods=("PAKF-ExpK",), clipping=0.1)
        self.assertEqual(rows[3, "PAKF-ExpK"]["gain"], control["round"][-1]["gain"])

    def test_filter_uses_the_fractional_mean_count(self):
        cfg = common.base_config("mnist")
        gain, _ = filter_gain("PAKF-AvgK", 0.1, 0, 0.1, 1, 1.2, 1, 1000, cfg)
        predicted = 0.104
        observation = 0.1 * (1 + 1 / 320) / 1.2 + (6 / 1.2) ** 2 / 1000 + 0.004
        self.assertAlmostEqual(gain, predicted / (predicted + observation + 1e-14))
        with self.assertRaises(ValueError):
            noise_std(1, 6, 0, 1000)
        with self.assertRaises(ValueError):
            filter_gain("PAKF-AvgK", 0.1, 0, 0.1, 0, 1.2, 1, 1000, cfg)
