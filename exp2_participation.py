"""Experiment 2: vary participation while keeping the leading noise energy fixed."""

import pandas as pd

import metrics
from pakf_exp_common import experiment_parser, output_dir
from runs import Scenario, run_experiment, training_config, write_workbook


def participation_summary(tables, settings):
    """Count every round for participation. Compute gain and noise only for updates."""
    summary, errors, diagnostics = tables["summary"], tables["mse"], tables["round"]
    rows = []
    for setting in settings:
        name = setting.name
        final = summary.loc[summary["scenario"] == name, "final_accuracy_last10_rounds"]
        mse = errors[(errors["scenario"] == name) & (errors["round"] > 0)]
        by_seed = mse.groupby("seed")["estimation_mse"].mean()
        rounds = diagnostics[diagnostics["scenario"] == name]
        updates = rounds[rounds["active_clients"] > 0]
        noise = updates.groupby("seed")["dp_noise_contribution"].mean()
        rows.append(
            {
                "participation_probability": setting.probabilities[0],
                "sigma_nom": setting.sigma_nom,
                "stream_id": setting.stream_id,
                "mean_final_accuracy": final.mean(),
                "std_final_accuracy": final.std(ddof=1),
                "mean_estimation_mse": by_seed.mean(),
                "std_estimation_mse": by_seed.std(ddof=1),
                "mean_dp_noise_contribution": noise.mean(),
                "mean_active_clients": rounds["active_clients"].mean(),
                "empty_rounds": int((rounds["active_clients"] == 0).sum()),
                "mean_gain": updates["gain"].mean(),
            }
        )

    return pd.DataFrame(rows)


def main():
    args = experiment_parser(__doc__).parse_args()
    cfg = training_config(args)
    output = output_dir(args, "exp2_participation")
    probabilities = (0.2, 0.3) if args.quick else (0.1, 0.2, 0.3, 0.4, 0.5)
    settings = [
        Scenario(f"p={p:.2f}", p / cfg["participation_probability"], 4, (p,)) for p in probabilities
    ]
    tables = run_experiment(args, output, cfg, ("PAKF",), settings)
    sheets = metrics.result_sheets(tables, metrics.accuracy_summary(tables["summary"]))
    sheets.update(
        mse_by_seed=tables["mse"],
        gain_by_round=metrics.mean_std_by_round(tables["gain"], "gain"),
        gain_by_seed=tables["gain"],
        config=metrics.config_table(cfg, settings),
        participation_summary=participation_summary(tables, settings),
    )
    write_workbook(output / f"exp2_{args.dataset}_participation_design.xlsx", sheets)


if __name__ == "__main__":
    main()
