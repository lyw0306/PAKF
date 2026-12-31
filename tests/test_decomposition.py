import unittest

import numpy as np
import pandas as pd

from exp2_decomposition import paper_numbers, summarize
from exp2_participation import participation_summary
from runs import Scenario


class DecompositionTests(unittest.TestCase):
    def setUp(self):
        self.cfg = {"num_clients": 2, "clipping_threshold": 4.0}
        self.raw = pd.DataFrame(
            {
                "epoch": [1, 1, 2, 2],
                "p": 0.5,
                "V0": [1.0, 3.0, 6.0, 10.0],
                "squared_bias_corrected": [0.5, 1.5, 2.0, 2.0],
                "mean_active_clients": 1.5,
            }
        )
        self.signal = pd.DataFrame(
            {
                "epoch": [1, 2],
                "signal_sq": [1.0, 4.0],
                "s_loc": [2.0, 4.0],
                "s_het": [2.0, 1.0],
            }
        )

    def test_normalize_before_averaging(self):
        _, relative, _, _ = summarize(self.raw, self.signal, self.cfg)
        row = relative.iloc[0]
        # K is 1 with probability 2/3 and 2 with probability 1/3, conditional on K > 0.
        self.assertAlmostEqual(row.V0_rel_mean, (2.0 + 8.0 / 4.0) / 2)
        self.assertAlmostEqual(row.V0_rel_pred, (3.0 + 4.0 / 4.0) / 2)
        self.assertAlmostEqual(row.squared_bias_rel_mean, 0.75)
        self.assertAlmostEqual(row.V_DP_rel_mean, (0.5 / 0.3) ** 2 * 16 * (3 / 4) * (1 + 1 / 4) / 2)
        self.assertAlmostEqual(row.total_rel_mean, row.V0_rel_mean + row.V_DP_rel_mean)
        self.assertAlmostEqual(row.prediction_error_pct, 0)
        self.assertAlmostEqual(row.dp_share_pct, 100 * row.V_DP_rel_mean / row.total_rel_mean)

    def test_prediction_does_not_use_measured_variances(self):
        _, first, _, curve = summarize(self.raw, self.signal, self.cfg)
        self.raw["V0"] *= 2
        _, second, _, changed = summarize(self.raw, self.signal, self.cfg)
        pd.testing.assert_frame_equal(curve, changed)
        self.assertAlmostEqual(first.V0_rel_pred.item(), second.V0_rel_pred.item())
        self.assertAlmostEqual(second.prediction_error_pct.item(), 50)

    def test_nonpositive_signal(self):
        for value in (0, -1, np.nan):
            with self.subTest(value=value):
                self.signal.loc[0, "signal_sq"] = value
                with self.assertRaises(ValueError):
                    summarize(self.raw, self.signal, self.cfg)

    def test_reported_drops_use_signal_normalized_totals(self):
        relative = pd.DataFrame(
            {
                "p": [0.1, 0.3, 0.5],
                "total_rel_mean": [10.0, 6.0, 5.4],
                "prediction_error_pct": [3.0, 4.5, 2.0],
                "dp_share_pct": [35, 55, 60],
            }
        )
        values = paper_numbers(relative).set_index("quantity")["value"]
        self.assertAlmostEqual(values["lemma2_pred_max_rel_error_pct"], 4.5)
        self.assertAlmostEqual(values["total_rel_drop_pct_p0.1_to_p0.3"], 40)
        self.assertAlmostEqual(values["total_rel_drop_pct_p0.3_to_p0.5"], 10)


class ParticipationTests(unittest.TestCase):
    def test_empty_round_counts_toward_participation_only(self):
        setting = Scenario("p=0.30", 1.0, 4, (0.3,))
        tables = {
            "summary": pd.DataFrame(
                {"scenario": [setting.name], "final_accuracy_last10_rounds": [0.6]}
            ),
            "mse": pd.DataFrame(
                {"scenario": setting.name, "seed": 1, "round": [0, 2], "estimation_mse": [3.0, 1.0]}
            ),
            "round": pd.DataFrame(
                {
                    "scenario": setting.name,
                    "seed": 1,
                    "active_clients": [0, 8],
                    "dp_noise_contribution": [None, 2.5],
                    "gain": [None, 0.4],
                }
            ),
        }
        row = participation_summary(tables, [setting]).iloc[0]
        self.assertEqual(row.empty_rounds, 1)
        self.assertAlmostEqual(row.mean_active_clients, 4)
        self.assertAlmostEqual(row.mean_dp_noise_contribution, 2.5)
        self.assertAlmostEqual(row.mean_gain, 0.4)
        self.assertAlmostEqual(row.mean_estimation_mse, 1.0)


if __name__ == "__main__":
    unittest.main()
