import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from exp4_analysis import analysis_sheets, from_workbook
from metrics import mse_ratios


def example():
    # Two measurements per run in the sparse phase (rounds 3 and 4).
    records = pd.DataFrame(
        {
            "dataset": "CIFAR-10",
            "scenario": "time_varying_p",
            "stream_id": 1,
            "method": "PAKF",
            "seed": [1, 1, 2, 2],
            "round": [3, 4, 3, 4],
            "participation_probability": 0.1,
            "active_clients": [5, 20, 10, 5],
            "gain": [0.2, 0.8, 0.5, 0.5],
            "dp_noise_contribution": [4.0, 0.25, 1.0, 4.0],
            "test_accuracy": [0.4, 0.8, 0.7, 0.9],
            "estimation_mse": [0.25, 4.0, 2.0, 0.5],
        }
    )
    expk = records.assign(method="PAKF-ExpK", gain=0.5, estimation_mse=[1, 1, 2, 2])
    baseline = records.assign(method="DP-FedAvg", gain=1.0, estimation_mse=4.0)
    frame = pd.concat([records, baseline, expk.iloc[::-1]], ignore_index=True)
    summary = frame[["method", "seed"]].drop_duplicates()
    summary["final_accuracy_last10_rounds"] = summary["seed"].map({1: 0.9, 2: 0.8})
    accuracy = pd.concat([frame, frame.assign(round=8, test_accuracy=0.1)])
    tables = {"round": frame, "accuracy": accuracy, "summary": summary}
    return tables, mse_ratios(frame)


class Experiment4AnalysisTests(unittest.TestCase):
    def test_accuracy_uses_run_means_and_the_saved_final_window(self):
        sheets = analysis_sheets(*example(), rounds=8)
        row = sheets["accuracy_comparison"].set_index("method").loc["PAKF"]
        self.assertAlmostEqual(row.mean_sparse_accuracy, 0.7)
        self.assertAlmostEqual(row.std_sparse_accuracy, 0.2 / np.sqrt(2))
        self.assertAlmostEqual(row.mean_final_accuracy, 0.85)
        self.assertAlmostEqual(row.std_final_accuracy, 0.1 / np.sqrt(2))

    def test_matching_pools_energies_after_permuting_within_seed(self):
        sheets = analysis_sheets(*example(), rounds=8)
        runs = sheets["matching_by_seed"].set_index("seed")
        self.assertAlmostEqual(runs.loc[1, "matched_energy"], 0.16)
        self.assertAlmostEqual(runs.loc[1, "permuted_energy"], 0.34 * 2.125)
        self.assertEqual(runs.loc[2, "reduction_pct"], 0.0)
        expected = 100 * (1 - (0.16 + 0.625) / (0.34 * 2.125 + 0.625))
        self.assertAlmostEqual(sheets["gain_matching"].iloc[0].reduction_pct, expected)

    def test_count_comparison_pairs_by_round_and_seed(self):
        sheets = analysis_sheets(*example(), rounds=8)
        comp = sheets["expk_comparison"].set_index("count_group")
        self.assertEqual(comp.loc["all", "n_pairs"], 4)
        self.assertEqual(comp.loc["K < Np", "n_lower"], 2)
        self.assertAlmostEqual(comp.loc["K < Np", "reduction_pct"], 75.0)
        self.assertAlmostEqual(comp.loc["K > Np", "reduction_pct"], -300.0)
        self.assertAlmostEqual(comp.loc["all", "reduction_pct"], 100 * (1 - np.sqrt(0.5)))
        gains = sheets["sparse_count_groups"].set_index(["method", "count_group"])
        self.assertAlmostEqual(gains.loc[("PAKF", "K < Np"), "mean_gain"], 0.35)

    def test_saved_workbook_matches_live_analysis(self):
        tables, _ = example()
        frames = []
        for phase, p in enumerate((0.5, 0.1, 0.4, 0.2)):
            rows = tables["round"]
            frames.append(rows.assign(round=rows["round"] - 2 + 2 * phase, participation_probability=p))
        records = pd.concat(frames, ignore_index=True)
        tables.update(round=records, accuracy=records)
        expected = analysis_sheets(tables, mse_ratios(records), 8)
        config = pd.DataFrame(
            [("all", "num_clients", "100"), ("all", "num_rounds", "8"),
             ("time_varying_p", "sigma_nom", "4.0")],
            columns=["scenario", "parameter", "value"],
        )
        with TemporaryDirectory() as folder:
            path = Path(folder) / "full.xlsx"
            with pd.ExcelWriter(path, engine="openpyxl") as writer:
                config.to_excel(writer, sheet_name="config", index=False)
                tables["summary"].to_excel(writer, sheet_name="summary_by_seed", index=False)
                for sheet in ("round_diagnostics", "mse_by_seed", "accuracy_by_seed"):
                    records.to_excel(writer, sheet_name=sheet, index=False)
            actual = from_workbook(path)
        self.assertEqual(actual.keys(), expected.keys())
        for sheet in expected:
            pd.testing.assert_frame_equal(actual[sheet], expected[sheet], check_dtype=False)

    def test_missing_partner_is_rejected(self):
        tables, ratios = example()
        with self.assertRaises(ValueError):
            analysis_sheets(tables, ratios.iloc[:-1], rounds=8)

    def test_mismatched_counts_are_rejected(self):
        tables, ratios = example()
        rows = tables["round"]
        rows.loc[rows["method"] == "PAKF-ExpK", "active_clients"] += 1
        with self.assertRaises(ValueError):
            analysis_sheets(tables, ratios, rounds=8)

    def test_legacy_run_skips_expk_and_uses_supplied_client_count(self):
        tables, ratios = example()
        tables = {k: v[v["method"] != "PAKF-ExpK"] for k, v in tables.items()}
        ratios = ratios[ratios["method"] != "PAKF-ExpK"]
        sheets = analysis_sheets(tables, ratios, rounds=8, num_clients=40)
        self.assertNotIn("expk_comparison", sheets)
        self.assertEqual(set(sheets["sparse_count_groups"]["count_group"]), {"K > Np"})

    def test_empty_rounds_and_single_run(self):
        tables, ratios = example()
        tables = {name: data[data["seed"] == 1] for name, data in tables.items()}
        tables["round"] = tables["round"].assign(
            active_clients=0, gain=None, dp_noise_contribution=None
        )
        sheets = analysis_sheets(tables, ratios.iloc[:0], rounds=8, num_clients=4)
        self.assertTrue(sheets["sparse_count_groups"].empty)
        self.assertTrue(sheets["expk_comparison"].empty)
        self.assertTrue(sheets["gain_matching"]["reduction_pct"].isna().all())
        self.assertTrue(sheets["accuracy_comparison"]["std_sparse_accuracy"].isna().all())


if __name__ == "__main__":
    unittest.main()
