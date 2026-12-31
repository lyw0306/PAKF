"""Statistics used in the experimental comparisons."""

import numpy as np
import pandas as pd


def accuracy_summary(summary, by=("dataset", "scenario", "epsilon", "method")):
    return summary.groupby(list(by), as_index=False).agg(
        mean_final_accuracy=("final_accuracy_last10_rounds", "mean"),
        std_final_accuracy=("final_accuracy_last10_rounds", "std"),
        mean_best_accuracy=("best_recorded_accuracy", "mean"),
    )


def first_round(accuracy, target):
    """First recorded crossing of the mean curve, not the mean crossing time."""
    curve = accuracy.groupby("round")["test_accuracy"].mean()
    hits = curve.index[curve >= target]
    return int(hits[0]) if len(hits) else None


def mse_ratios(errors):
    """Pair each pre-update MSE with DP-FedAvg at the same seed and round."""
    keys = ["dataset", "scenario", "epsilon", "seed", "round"]
    rows = errors.loc[errors["round"] > 0, keys + ["method", "estimation_mse"]].copy()
    if rows.duplicated(keys + ["method"]).any():
        raise ValueError("More than one estimate for a method, seed and round.")
    base = rows.loc[rows["method"] == "DP-FedAvg", keys + ["estimation_mse"]]
    base = base.rename(columns={"estimation_mse": "fedavg_mse"})
    paired = rows.merge(base, how="left", on=keys, validate="many_to_one")
    if not paired["fedavg_mse"].gt(0).all():
        raise ValueError("Each comparison needs a positive DP-FedAvg MSE.")
    paired["mr"] = paired["estimation_mse"] / paired["fedavg_mse"]
    return paired


def geometric_mean(ratios):
    values = np.asarray(ratios, dtype=float)
    if not len(values) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Expected a nonempty set of finite, nonnegative ratios.")
    if (values == 0).any():
        return 0.0
    return float(np.exp(np.log(values).mean()))


def mean_std_by_round(frame, value):
    tables = []
    for method, group in frame.groupby("method", sort=False):
        stats = group.groupby("round")[value].agg(["mean", "std"])
        tables.append(stats.add_prefix(method.replace("-", "_") + "_"))
    return pd.concat(tables, axis=1).reset_index()
