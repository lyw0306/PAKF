"""Experiment 2: vary participation while keeping the leading noise energy fixed."""

from statistics import linear_regression

import numpy as np
import pandas as pd

from pakf_exp_common import experiment_parser, output_dir
from runs import Scenario, run_experiment, training_config, write_workbook


def participation_summary(tables, settings, cfg):
    summary, errors, diagnostics = tables["summary"], tables["mse"], tables["round"]
    rows = []
    for setting in settings:
        name = setting.name
        final = summary.loc[summary["scenario"] == name, "final_accuracy_last10_rounds"]
        mse = errors[(errors["scenario"] == name) & (errors["round"] > 0)]
        by_seed = mse.groupby("seed")["estimation_mse"].mean()
        rounds = diagnostics[diagnostics["scenario"] == name]
        noise = rounds.groupby("seed")["dp_noise_contribution"].mean()
        rows.append(
            {
                "participation_probability": setting.probabilities[0],
                "mean_final_accuracy": final.mean(),
                "std_final_accuracy": final.std(ddof=1),
                "mean_estimation_mse": by_seed.mean(),
                "std_estimation_mse": by_seed.std(ddof=1),
                "mean_dp_noise_contribution": noise.mean(),
                "mean_active_clients": rounds["active_clients"].mean(),
            }
        )

    # This fit summarizes training MSE. The independent prediction in Fig. 3
    # uses full-participation measurements in exp2_decomposition.py.
    result = pd.DataFrame(rows)
    p = result["participation_probability"].to_numpy()
    mse = result["mean_estimation_mse"].to_numpy()
    n = cfg["num_clients"]
    reference_p = cfg["participation_probability"]
    slope, intercept = linear_regression(1 / (n * p), mse)
    slope = max(float(slope), 0.0)
    reference_mse = max(mse[np.argmin(abs(p - reference_p))], 1e-16)
    weight = 0.5 * reference_mse / reference_p
    objective = mse + weight * p
    empirical = p[np.argmin(objective)]
    predicted = np.sqrt(slope / (n * weight)) if slope > 0 else empirical
    result["empirical_objective"] = objective
    result["fitted_A"] = slope
    result["fitted_B"] = intercept
    result["omega_c_used"] = weight
    result["empirical_optimum_p"] = empirical
    result["theoretical_optimum_p"] = np.clip(predicted, p.min(), p.max())
    return result


def main():
    args = experiment_parser(__doc__).parse_args()
    cfg = training_config(args)
    output = output_dir(args, "exp2_participation")
    probabilities = (0.2, 0.3) if args.quick else (0.1, 0.2, 0.3, 0.4, 0.5)
    settings = [
        Scenario(f"p={p:.2f}", p / cfg["participation_probability"], 4, (p,)) for p in probabilities
    ]
    tables = run_experiment(args, output, cfg, ("PAKF",), settings)
    sheets = {
        "summary": tables["summary"],
        "accuracy_trajectory": tables["accuracy"],
        "estimation_mse": tables["mse"],
        "pakf_gain": tables["gain"],
        "round_diagnostics": tables["round"],
        "participation_summary": participation_summary(tables, settings, cfg),
    }
    write_workbook(output / f"exp2_{args.dataset}_participation_design.xlsx", sheets)


if __name__ == "__main__":
    main()
