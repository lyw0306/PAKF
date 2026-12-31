"""Scalar gain recursion for PAKF and the two adaptive baselines."""

import math


def noise_std(sigma_nom: float, clipping: float, count: float, dimension: int) -> float:
    """Per-coordinate standard deviation of the noise added to the mean."""
    if not math.isfinite(count) or count <= 0:
        raise ValueError("Noise is defined only for a positive participation count.")
    return sigma_nom * clipping / count / math.sqrt(dimension)


def filter_gain(
    method: str,
    posterior: float,
    last_innovation: float,
    pilot_var: float,
    count: int,
    mean_count: float,
    sigma_nom: float,
    dimension: int,
    cfg: dict,
) -> tuple[float, float]:
    """Return the gain and posterior variance, both before the model update.

    All variances are per coordinate. Only the count is known from this round
    when computing the gain. The squared innovation comes from the last nonempty round.
    """
    if method not in {"PAKF", "PAKF-AvgK", "DiSK-FL"}:
        raise ValueError(f"Unknown filter: {method}")

    if count <= 0:
        raise ValueError("Skip the filter update on an empty round.")
    k = count if method == "PAKF" else mean_count
    std = noise_std(sigma_nom, cfg["clipping_threshold"], k, dimension)
    if method == "DiSK-FL":
        predicted = (
            posterior
            + cfg["disk_process_factor"] * pilot_var
            + cfg["disk_innovation_factor"] * last_innovation
        )
        observation = pilot_var / k + std**2 + cfg["R_clipping_factor"] * pilot_var
        lower, upper = cfg["disk_kappa_min"], cfg["disk_kappa_max"]
    else:
        predicted = (
            posterior
            + max(cfg["pakf_process_factor"] * pilot_var, 1e-14)
            + cfg["pakf_innovation_factor"] * last_innovation
        )
        observation = (
            cfg["R_stochastic_factor"] * pilot_var / (cfg["batch_size"] * cfg["local_steps"] * k)
            + cfg["R_heterogeneity_factor"] * pilot_var / k
            + cfg["R_dp_factor"] * std**2
            + cfg["R_clipping_factor"] * pilot_var
        )
        lower, upper = cfg["pakf_kappa_min"], cfg["pakf_kappa_max"]

    gain = predicted / (predicted + observation + cfg["pakf_eps"])
    gain = min(max(gain, lower), upper)
    return gain, max((1.0 - gain) * predicted, 1e-14)
