"""Experiment 1: compare temporal filters at a fixed participation probability."""

import pandas as pd

import metrics
from pakf_exp_common import experiment_parser, output_dir
from runs import Scenario, run_experiment, training_config, write_workbook


METHODS = ("DP-FedAvg", "DP-FedAvg-EMA", "DiSK-FL", "PAKF")


def method_summary(tables, ratios, rounds):
    half = rounds / 2
    summary, gain, mse = tables["summary"], tables["gain"], tables["mse"]
    rows = []
    for method in METHODS:
        final = summary.loc[summary["method"] == method, "final_accuracy_last10_rounds"]
        gains = gain[gain["method"] == method]
        errors = mse[(mse["method"] == method) & (mse["round"] > half)]
        curve = errors.groupby("round")["relative_estimation_error"].mean()
        paired = ratios[(ratios["method"] == method) & (ratios["round"] > half)]
        rows.append(
            {
                "method": method,
                "final_accuracy_mean_pct": 100 * final.mean(),
                "final_accuracy_std_pct": 100 * final.std(ddof=1),
                "n_seeds": len(final),
                "rel_error_2nd_half_geomean": metrics.geometric_mean(curve),
                "gain_mean_all_rounds": gains["gain"].mean(),
                "gain_mean_2nd_half": gains.loc[gains["round"] > half, "gain"].mean(),
                "mr_2nd_half": metrics.geometric_mean(paired["mr"]),
            }
        )
    result = pd.DataFrame(rows)
    relative = result["rel_error_2nd_half_geomean"]
    baseline = relative[result["method"] == "DP-FedAvg"].item()
    result["error_reduction_vs_DP_FedAvg_pct"] = 100 * (1 - relative / baseline)
    return result


def export_results(output, dataset, sigma, cfg, tables):
    ratios = metrics.mse_ratios(tables["mse"])
    stats = method_summary(tables, ratios, cfg["num_rounds"])
    if sigma == 1:
        filename = f"exp1_{dataset}_sigma1.xlsx"
        errors = tables["mse"]
        sheets = {
            "final_summary": stats,
            "accuracy_mean_std": metrics.mean_std_by_round(tables["accuracy"], "test_accuracy"),
            "error_mean_std": metrics.mean_std_by_round(
                errors[errors["round"] > 0], "relative_estimation_error"
            ),
            "gain_mean_std": metrics.mean_std_by_round(tables["gain"], "gain"),
            "summary_by_seed": tables["summary"],
            "accuracy_by_seed": tables["accuracy"],
            "error_by_seed": errors,
            "gain_by_seed": tables["gain"],
        }
    else:
        filename = f"exp1_{dataset}_results.xlsx"
        averages = metrics.accuracy_summary(tables["summary"])
        averages["mean_clipping_threshold"] = cfg["clipping_threshold"]
        sheets = {
            "summary": tables["summary"],
            "summary_mean_std": averages,
            "accuracy_trajectory": tables["accuracy"],
            "estimation_mse": tables["mse"],
            "final_summary": stats,
        }
    sheets["round_diagnostics"] = tables["round"]
    sheets["mr_by_seed"] = ratios
    settings = dict(cfg, sigma_nom=sigma)
    sheets["config"] = pd.DataFrame(
        [{"parameter": k, "value": str(v)} for k, v in settings.items()]
    )
    write_workbook(output / filename, sheets)


def main():
    parser = experiment_parser(__doc__)
    parser.add_argument(
        "--sigma", type=int, choices=(1, 4), default=1, help="Nominal noise multiplier (default: 1)"
    )
    args = parser.parse_args()
    cfg = training_config(args)
    output = output_dir(args, f"exp1_sigma{args.sigma}")
    setting = Scenario("sigma_nom=1", 1.0, 4) if args.sigma == 1 else Scenario("fixed_p", 4.0, 1)
    tables = run_experiment(args, output, cfg, METHODS, [setting])
    export_results(output, args.dataset, args.sigma, cfg, tables)


if __name__ == "__main__":
    main()
