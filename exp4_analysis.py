"""Count, gain and accuracy comparisons for the full models in Experiment 4."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from metrics import geometric_mean, mse_ratios


PHASE = ["phase", "participation_probability"]


def accuracy_comparison(tables, length):
    """Each run contributes one sparse-phase mean and one final ten-round mean."""
    accuracy = tables["accuracy"]
    sparse = accuracy[accuracy["round"].between(length + 1, 2 * length)]
    keys = ["method", "seed"]
    means = sparse.groupby(keys)["test_accuracy"].mean().rename("sparse_accuracy")
    final = tables["summary"][keys + ["final_accuracy_last10_rounds"]]
    runs = final.join(means, on=keys, validate="one_to_one")
    return runs.groupby("method", as_index=False, sort=False).agg(
        n_seeds=("seed", "size"),
        mean_sparse_accuracy=("sparse_accuracy", "mean"),
        std_sparse_accuracy=("sparse_accuracy", "std"),
        mean_final_accuracy=("final_accuracy_last10_rounds", "mean"),
        std_final_accuracy=("final_accuracy_last10_rounds", "std"),
    )


def gain_matching(records):
    """Expected one-step noise energy under a uniform permutation within each run and phase."""
    pakf = records.loc[records["method"] == "PAKF"].copy()
    pakf["gain_squared"] = pakf["gain"] ** 2
    pakf["matched_energy"] = pakf["gain_squared"] * pakf["dp_noise_contribution"]
    runs = pakf.groupby(PHASE + ["seed"], as_index=False).agg(
        n_rounds=("matched_energy", "count"),
        mean_gain_squared=("gain_squared", "mean"),
        mean_noise_energy=("dp_noise_contribution", "mean"),
        matched_energy=("matched_energy", "mean"),
    )
    runs["permuted_energy"] = runs["mean_gain_squared"] * runs["mean_noise_energy"]
    phases = runs.groupby(PHASE, as_index=False).agg(
        n_seeds=("matched_energy", "count"),
        matched_energy=("matched_energy", "mean"),
        permuted_energy=("permuted_energy", "mean"),
    )
    # Average the two energies across runs before taking their ratio.
    for frame in (runs, phases):
        base = frame["permuted_energy"]
        frame["reduction_pct"] = 100 * (1 - frame["matched_energy"] / base.where(base > 0))
    return phases, runs


def expk_comparison(records, ratios):
    """Pair PAKF and ExpK at the recorded MR evaluations only."""
    keys = ["seed", "round"]
    selected = ratios[ratios["method"].isin(["PAKF", "PAKF-ExpK"])]
    paired = selected.pivot(index=keys, columns="method", values="mr")
    paired = paired.reindex(columns=["PAKF", "PAKF-ExpK"])
    counts = records[records["method"] == "PAKF"].set_index(keys)
    expk = records[records["method"] == "PAKF-ExpK"].set_index(keys)
    for field in ("active_clients", "participation_probability"):
        if not counts[field].sort_index().equals(expk[field].sort_index()):
            raise ValueError("PAKF and ExpK used different participation schedules or counts.")
    paired = paired.join(counts[PHASE + ["count_group"]], validate="one_to_one")
    if paired.isna().any().any():
        raise ValueError("PAKF and ExpK need matching MR evaluations on nonempty rounds.")
    paired["lower"] = paired["PAKF"] < paired["PAKF-ExpK"]
    groups = pd.concat([paired.assign(count_group="all"), paired])
    result = groups.groupby(PHASE + ["count_group"], as_index=False).agg(
        n_pairs=("lower", "size"),
        n_lower=("lower", "sum"),
        pakf_mr=("PAKF", geometric_mean),
        expk_mr=("PAKF-ExpK", geometric_mean),
    )
    base = result["expk_mr"]
    result["reduction_pct"] = 100 * (1 - result["pakf_mr"] / base.where(base > 0))
    return result


def analysis_sheets(tables, ratios, rounds, num_clients=100):
    """Summarize one four-phase experiment, using unsmoothed observations."""
    if rounds <= 0 or rounds % 4:
        raise ValueError("Experiment 4 requires four equal phases.")
    length = rounds // 4
    records = tables["round"].copy()
    records["phase"] = 1 + (records["round"] - 1) // length
    for col in ("gain", "dp_noise_contribution"):
        records[col] = records[col].astype(float).where(records["active_clients"] > 0)
    phases, runs = gain_matching(records)

    active = records.loc[records["active_clients"] > 0].copy()
    k = active["active_clients"]
    expected = num_clients * active["participation_probability"]
    active["count_group"] = np.select(
        [k < expected, k > expected], ["K < Np", "K > Np"], default="K = Np"
    )
    sparse = active[active["phase"] == 2]
    groups = sparse.groupby(["method", "count_group"], as_index=False).agg(
        n_rounds=("gain", "size"),
        mean_gain=("gain", "mean"),
        mean_noise_energy=("dp_noise_contribution", "mean"),
    )
    sheets = {
        "accuracy_comparison": accuracy_comparison(tables, length),
        "sparse_count_groups": groups,
        "gain_matching": phases,
        "matching_by_seed": runs,
    }
    if records["method"].eq("PAKF-ExpK").any():
        sheets["expk_comparison"] = expk_comparison(active, ratios)
    return sheets


def from_workbook(path):
    """Recompute the comparisons from an Experiment 4 workbook without training."""
    with pd.ExcelFile(path) as book:
        config = book.parse("config")
        if "time_varying_p" not in config["scenario"].values:
            raise ValueError("Expected a full-model time-varying participation workbook.")
        params = config[config["scenario"] == "all"].set_index("parameter")["value"]
        rounds, clients = int(params["num_rounds"]), int(params["num_clients"])
        records = book.parse("round_diagnostics")
        tables = {
            "round": records,
            "summary": book.parse("summary_by_seed"),
            "accuracy": book.parse("accuracy_by_seed"),
        }
        ratios = mse_ratios(book.parse("mse_by_seed"))

    sizes = records.groupby(["method", "seed"]).size()
    if len(sizes) != len(tables["summary"]) or not sizes.eq(rounds).all():
        raise ValueError("Expected one complete trajectory for each method and run.")
    if records.duplicated(["method", "seed", "round"]).any():
        raise ValueError("Duplicate method, seed and round in round_diagnostics.")
    return analysis_sheets(tables, ratios, rounds, clients)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path, help="Workbook from exp4_time_varying.py")
    path = parser.parse_args().workbook
    sheets = from_workbook(path)
    dest = path.with_name(f"{path.stem}_analysis.xlsx")
    tmp = dest.with_suffix(".tmp.xlsx")
    with pd.ExcelWriter(tmp, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name, index=False)
    tmp.replace(dest)
    print(f"Saved {dest}")


if __name__ == "__main__":
    main()
