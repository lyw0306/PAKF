"""Experiment 3: compare PAKF with three federated optimizers."""

from metrics import accuracy_summary, first_round
from pakf_exp_common import experiment_parser, output_dir
from runs import Scenario, run_experiment, training_config, write_workbook


METHODS = ("DP-FedAvg", "DP-FedProx", "DP-FedAdam", "PAKF")


def optimizer_summary(tables, dataset):
    result = accuracy_summary(tables["summary"])
    targets = {"default": 0.98 if dataset == "mnist" else 0.60, "challenging": 0.45}
    curves = tables["accuracy"].groupby(["scenario", "method"])
    result["target_accuracy"] = result["scenario"].map(targets)
    result["rounds_to_target"] = [
        first_round(curves.get_group((row.scenario, row.method)), row.target_accuracy)
        for row in result.itertuples()
    ]
    return result


def main():
    args = experiment_parser(__doc__).parse_args()
    output = output_dir(args, "exp3_optimizers")
    cfg = training_config(args)
    settings = [Scenario("default", 1.0, 4)]
    if args.dataset == "cifar10":
        settings.append(Scenario("challenging", 4.0, 1, alpha=0.1))

    tables = run_experiment(args, output, cfg, METHODS, settings, compute_mse=False)
    sheets = {
        "summary_by_seed": tables["summary"],
        "summary_mean_std": optimizer_summary(tables, args.dataset),
        "accuracy_trajectory": tables["accuracy"],
        "round_diagnostics": tables["round"],
    }
    write_workbook(output / f"exp3_{args.dataset}_baseline_comparison.xlsx", sheets)


if __name__ == "__main__":
    main()
