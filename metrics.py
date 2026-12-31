"""Paired error ratios and accuracy summaries for the training experiments."""

import numpy as np
import pandas as pd


METHOD_KEYS = ["dataset", "scenario", "stream_id", "method"]


def accuracy_summary(summary):
    return summary.groupby(METHOD_KEYS, as_index=False, sort=False).agg(
        n_seeds=("seed", "nunique"),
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
    keys = ["dataset", "scenario", "stream_id", "seed", "round"]
    rows = errors.loc[errors["round"] > 0, keys + ["method", "estimation_mse"]].copy()
    if rows.duplicated(keys + ["method"]).any():
        raise ValueError("More than one estimate for a method, seed and round.")
    mse = rows["estimation_mse"].to_numpy(dtype=float)
    if not np.isfinite(mse).all() or (mse < 0).any():
        raise ValueError("Recorded MSEs must be finite and nonnegative.")
    base = rows.loc[rows["method"] == "DP-FedAvg", keys + ["estimation_mse"]]
    base = base.rename(columns={"estimation_mse": "fedavg_mse"})
    paired = rows.merge(base, how="left", on=keys, validate="many_to_one")
    if not paired["fedavg_mse"].gt(0).all():
        raise ValueError("Each comparison needs a positive DP-FedAvg MSE.")
    paired["mr"] = paired["estimation_mse"] / paired["fedavg_mse"]
    return paired


def geometric_mean(ratios):
    values = np.asarray(ratios, dtype=float)
    if not len(values):
        return np.nan
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Expected finite, nonnegative ratios.")
    if (values == 0).any():
        return 0.0
    return float(np.exp(np.log(values).mean()))


def log_std(ratios):
    """Sample standard deviation of log(MR) across paired seeds."""
    if len(ratios) < 2 or (ratios <= 0).any():
        return np.nan
    return np.log(ratios).std(ddof=1)


def mr_by_round(ratios):
    return ratios.groupby(METHOD_KEYS + ["round"], as_index=False).agg(
        n_seeds=("mr", "count"),
        mr_geomean=("mr", geometric_mean),
        mr_log_std=("mr", log_std),
    )


def mean_std_by_round(frame, value):
    # Empty check-ins have no gain, but may still have a test accuracy.
    return (
        frame.groupby(METHOD_KEYS + ["round"])[value]
        .agg(n_seeds="count", mean="mean", std="std")
        .rename(columns={"mean": f"mean_{value}", "std": f"std_{value}"})
        .reset_index()
    )


def config_table(cfg, settings):
    """Record shared settings once, then the effective values for each scenario."""
    shared = cfg.keys() - {"dirichlet_alpha", "participation_probability"}
    rows = [("all", key, str(cfg[key])) for key in sorted(shared)]
    for setting in settings:
        probabilities = setting.probabilities or (cfg["participation_probability"],)
        alpha = cfg["dirichlet_alpha"] if setting.alpha is None else setting.alpha
        values = {
            "dirichlet_alpha": alpha,
            "participation_probability": (
                probabilities[0] if len(probabilities) == 1 else list(probabilities)
            ),
            "sigma_nom": setting.sigma_nom,
            "stream_id": setting.stream_id,
        }
        rows.extend((setting.name, key, str(value)) for key, value in values.items())
    return pd.DataFrame(rows, columns=["scenario", "parameter", "value"])


def result_sheets(tables, final_summary, ratios=None):
    sheets = {
        "final_summary": final_summary,
        "summary_by_seed": tables["summary"],
        "accuracy_by_round": mean_std_by_round(tables["accuracy"], "test_accuracy"),
        "accuracy_by_seed": tables["accuracy"],
        "round_diagnostics": tables["round"],
    }
    if ratios is not None:
        sheets.update(
            mr_by_round=mr_by_round(ratios),
            mr_by_seed=ratios,
            mse_by_seed=tables["mse"],
            gain_by_round=mean_std_by_round(tables["gain"], "gain"),
            gain_by_seed=tables["gain"],
        )
    return sheets
