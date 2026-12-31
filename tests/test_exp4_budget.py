"""Data-free checks for the fixed-budget MNIST experiment."""

import contextlib
import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

import exp4_budget_mnist as b


class HeadTests(unittest.TestCase):
    def test_one_step_direction_and_client_clipping(self):
        x = torch.tensor([[[1.0, 1.0], [0.0, 1.0]], [[0.0, 1.0], [0.0, 1.0]]], dtype=torch.double)
        y = torch.tensor([[0, 1], [2, 2]])
        w = x.new_zeros((2, 10))
        g = b.client_gradients(x, y, w)
        expected = x.new_full((2, 2, 10), 0.1)
        expected[0, 0, :] *= 0.5
        expected[0, 0, 0] -= 0.5
        expected[0, 1, :2] -= 0.5
        expected[1, 0, :] = 0
        expected[1, 1, 2] -= 1
        torch.testing.assert_close(g, expected)
        clipped = b.clipped_average(g, 0.8)
        target = (expected[0] + 0.8 * expected[1] / expected[1].norm()) / 2
        torch.testing.assert_close(clipped, target)

    def test_true_noise_scale_and_gain_count(self):
        cfg = b.Settings(0.5, 0.0002, 0.1, 3.04838)
        self.assertAlmostEqual(b.noise_sd(10, cfg), 0.152419)

        def step(name, k):
            return b.gain_step(name, k, 0.1, 0.0002, 0.02, cfg)[0]

        self.assertEqual(step("PAKF-ExpK", 7), step("PAKF-ExpK", 13))
        self.assertEqual(step("PAKF-ExpK", 7), step("PAKF", 10))
        self.assertLess(step("PAKF", 7), step("PAKF", 13))
        with self.assertRaises(ValueError):
            b.noise_sd(0, cfg)

    def test_paired_updates_and_empty_round(self):
        cfg = b.Settings(0.68, 0.00024, 2.0, 3.04838)
        features = torch.eye(b.FEATURES + 1, dtype=torch.double)[:4]
        labels = torch.arange(4)
        parts = [np.array([i]) for i in range(4)]
        stream = np.random.SeedSequence(1234)
        with (
            patch.object(b, "CLIENTS", 4),
            patch.object(b, "SCHEDULE", [1.0, 0.0, 1.0]),
            patch.object(b, "partitions", return_value=parts),
            patch.object(b.np.random, "SeedSequence", return_value=stream),
            patch.object(b, "client_batches", wraps=b.client_batches) as batches,
        ):
            rows = b.train_seed(2026, dict(train=features, test=features), labels, labels, cfg)
            b.verify_rows(rows, 2026, cfg)
        self.assertEqual(batches.call_count, 2)
        for method in b.METHODS:
            first, empty, last = [r for r in rows if r["method"] == method]
            self.assertEqual(first["test_accuracy"], empty["test_accuracy"])
            self.assertIsNone(empty["gain"])
            self.assertIsNone(empty["noise_std"])
            self.assertAlmostEqual(last["learning_rate"], 0.2)
        frame = pd.DataFrame(rows)
        for field in ("gain", "test_accuracy"):
            paired = frame.pivot(index="round", columns="method", values=field)
            np.testing.assert_allclose(paired["PAKF"], paired["PAKF-ExpK"])

    def test_no_client_samples_reach_public_backbone_builder(self):
        data = {"x_train": object(), "y_train": object(), "x_val": object(), "y_val": object()}
        with (
            TemporaryDirectory() as folder,
            patch.object(b.public, "make_checkpoints", return_value={3: "test"}) as make,
        ):
            self.assertEqual(b.get_backbone(data, Path(folder)), "test")
            self.assertEqual(set(make.call_args.args[2]), {"x_val", "y_val"})
            self.assertEqual(make.call_args.args[3], [3])
            self.assertIsNone(make.call_args.args[5])

    def test_account_only_skips_data_loader(self):
        with (
            TemporaryDirectory() as folder,
            patch("sys.argv", ["exp4_budget_mnist.py", "--account-only", "--output-dir", folder]),
            patch.object(b, "load_mnist") as loader,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            b.main()
            loader.assert_not_called()
            path = Path(folder) / "exp4_budget" / "mnist" / "accounting.json"
            report = json.loads(path.read_text())
            self.assertAlmostEqual(report["sigma"], 3.04838)
            self.assertEqual(report["best_order"], 4)
            self.assertAlmostEqual(report["epsilon_bound"], 7.999984431976)

    def test_check_skips_training(self):
        data = dict(y_train=None, y_val=[0])
        with (
            patch("sys.argv", ["exp4_budget_mnist.py", "--check"]),
            patch.object(b, "load_mnist", return_value=(data, 0)),
            patch.object(b, "partitions", return_value=[range(540)] * 100),
            patch.object(b, "run") as run,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            b.main()
            run.assert_not_called()

    def test_budget_export_and_reuse(self):
        report = b.budget()
        self.assertLessEqual(report["epsilon_bound"], 8)
        self.assertEqual(report["rounds"], 60)
        cfg = b.Settings(0.5, 0.0002, 0.1, report["sigma"])

        def checkpoint(dataset, cfg, holdout, epochs, folder, public_limit):
            path = folder / "public_epoch3.pt"
            path.touch()
            return {3: path}

        def records(seed, *args):
            return [
                dict(
                    seed=seed,
                    method=method,
                    round=r,
                    phase=1 + (r - 1) // 15,
                    p=float(p),
                    active_clients=10,
                    gain=1 if method == "DP-FedAvg" else 0.3,
                    noise_std=b.noise_sd(10, cfg),
                    test_accuracy=r / 100 + (seed - 2027) / 100,
                )
                for r, p in enumerate(b.SCHEDULE, 1)
                for method in b.METHODS
            ]

        with (
            TemporaryDirectory() as folder,
            patch.object(b.public, "make_checkpoints", side_effect=checkpoint),
            patch.object(b, "extract", return_value={"pilot": None}) as extract,
            patch.object(b, "public_settings", return_value=cfg),
            patch.object(b, "train_seed", side_effect=records) as fake,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            root = Path(folder)
            data = {key: torch.tensor([0]) for key in ("x_val", "y_val", "y_train", "y_test")}
            for _ in range(2):
                b.run(root, data, 0, report)
            self.assertEqual(fake.call_count, 3)
            self.assertEqual(extract.call_count, 1)
            sheets = pd.read_excel(root / "summary.xlsx", sheet_name=None)
            self.assertEqual(len(sheets["rounds"]), 720)
            self.assertEqual(len(sheets["rdp_by_order"]), 63)
            self.assertEqual(len(sheets["phase_by_seed"]), 48)
            self.assertAlmostEqual(sheets["final_summary"].mean_final_accuracy.iloc[0], 0.555)
            self.assertAlmostEqual(sheets["final_summary"].mean_sparse_accuracy.iloc[0], 0.23)
            self.assertAlmostEqual(sheets["final_summary"].std_final_accuracy.iloc[0], 0.01)
            self.assertAlmostEqual(sheets["final_summary"].std_sparse_accuracy.iloc[0], 0.01)
            other = dict(data, y_train=torch.tensor([1]))
            with self.assertRaises(RuntimeError):
                b.run(root, other, 0, report)
            seed_file = root / "seed_2026.json"
            saved = json.loads(seed_file.read_text())
            saved["value"][0]["test_accuracy"] = 0.11
            seed_file.write_text(json.dumps(saved))
            with self.assertRaisesRegex(ValueError, "Cached result"):
                b.run(root, data, 0, report)


if __name__ == "__main__":
    unittest.main()
