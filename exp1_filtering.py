"""Experiment 1: compare temporal filters at a fixed participation probability."""

import metrics
from pakf_exp_common import experiment_parser, output_dir
from runs import Scenario, run_experiment, training_config, write_workbook


METHODS = ("DP-FedAvg", "DP-FedAvg-EMA", "DiSK-FL", "PAKF")


def method_summary(tables, ratios, rounds):
    half = rounds / 2
    result = metrics.accuracy_summary(tables["summary"])
    gains = tables["gain"]
    late_gains = gains.loc[gains["round"] > half]
    late_ratios = ratios.loc[ratios["round"] > half]

    result = result.set_index(metrics.METHOD_KEYS)
    result["gain_mean_all_rounds"] = gains.groupby(metrics.METHOD_KEYS)["gain"].mean()
    result["gain_mean_2nd_half"] = late_gains.groupby(metrics.METHOD_KEYS)["gain"].mean()
    result["mr_2nd_half"] = late_ratios.groupby(metrics.METHOD_KEYS)["mr"].agg(
        metrics.geometric_mean
    )
    return result.reset_index()


def export_results(output, dataset, setting, cfg, tables):
    sigma = setting.sigma_nom
    filename = f"exp1_{dataset}_sigma1.xlsx" if sigma == 1 else f"exp1_{dataset}_results.xlsx"
    ratios = metrics.mse_ratios(tables["mse"])
    stats = method_summary(tables, ratios, cfg["num_rounds"])
    sheets = metrics.result_sheets(tables, stats, ratios)
    sheets["config"] = metrics.config_table(cfg, [setting])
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
    export_results(output, args.dataset, setting, cfg, tables)


if __name__ == "__main__":
    main()
