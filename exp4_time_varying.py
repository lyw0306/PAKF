"""Experiment 4: track the descent direction through four participation phases."""

import pandas as pd

import metrics
from exp4_analysis import analysis_sheets
from pakf_exp_common import experiment_parser, output_dir
from runs import Scenario, run_experiment, training_config, write_workbook


PHASES = (0.5, 0.1, 0.4, 0.2)


def methods_for(dataset):
    methods = ("DP-FedAvg", "DP-FedAvg-EMA", "PAKF-AvgK", "PAKF")
    return methods + ("PAKF-ExpK",) if dataset == "cifar10" else methods


def phase_records(frame, method, start, end):
    return frame[(frame["method"] == method) & frame["round"].between(start, end)]


def phase_summary(tables, ratios, rounds):
    length = rounds // len(PHASES)
    rows = []
    for i, p in enumerate(PHASES):
        start, end = i * length + 1, (i + 1) * length
        for method in tables["round"]["method"].unique():
            errors = phase_records(ratios, method, start, end)
            diagnostics = phase_records(tables["round"], method, start, end)
            accuracy = phase_records(tables["accuracy"], method, start, end)
            rows.append(
                {
                    "phase": i + 1,
                    "round_start": start,
                    "round_end": end,
                    "participation_probability": p,
                    "method": method,
                    "n_accuracy": len(accuracy),
                    "n_mr": len(errors),
                    "mean_estimation_mse": errors["estimation_mse"].mean(),
                    "mean_testing_accuracy": accuracy["test_accuracy"].mean(),
                    "mean_active_clients": diagnostics["active_clients"].mean(),
                    "mean_gain": diagnostics["gain"].mean(),
                    "mr": metrics.geometric_mean(errors["mr"]),
                }
            )
    return pd.DataFrame(rows)


def main():
    args = experiment_parser(__doc__).parse_args()
    output = output_dir(args, "exp4_time_varying")
    cfg = training_config(args)
    if not args.quick:
        cfg["reference_interval"] = 5 if args.dataset == "mnist" else 10

    # Vary the count but keep the nominal multiplier fixed across phases.
    setting = Scenario("time_varying_p", 4.0, 1, PHASES)
    tables = run_experiment(args, output, cfg, methods_for(args.dataset), [setting])
    ratios = metrics.mse_ratios(tables["mse"])
    sheets = metrics.result_sheets(tables, metrics.accuracy_summary(tables["summary"]), ratios)
    sheets["phase_summary"] = phase_summary(tables, ratios, cfg["num_rounds"])
    sheets.update(analysis_sheets(tables, ratios, cfg["num_rounds"], cfg["num_clients"]))
    sheets["config"] = metrics.config_table(cfg, [setting])
    suffix = "_fast" if args.dataset == "cifar10" else ""
    write_workbook(output / f"exp4_{args.dataset}_temporal_filtering{suffix}.xlsx", sheets)


if __name__ == "__main__":
    main()
