"""Experiment 2: decompose the observation error at fixed public checkpoints."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from statistics import linear_regression

import numpy as np
import pandas as pd
import torch

import pakf_exp_common as common


SEED = 2026
PARTITION_SEED_OFFSET = 100
PUBLIC_SPLIT_SEED = 39071
PUBLIC_TRAIN_FRACTION = 0.5
SIGMA_NOM = 1.0
P_REF = 0.3


def experiment_settings(dataset, quick):
    base = common.base_config(dataset)
    cfg = {
        key: base[key]
        for key in (
            "num_clients",
            "dirichlet_alpha",
            "min_client_samples",
            "validation_fraction",
            "reference_subset_size",
            "batch_size",
            "local_steps",
            "local_learning_rate",
            "local_momentum",
            "weight_decay",
            "label_smoothing",
            "use_augmentation",
            "crop_padding",
            "clipping_threshold",
            "reference_batch_size",
        )
    }
    epochs = [1, 2, 3] if dataset == "mnist" else [2, 5, 10]
    if quick:
        cfg.update(num_clients=4, min_client_samples=1, batch_size=16, local_steps=1)

    return {
        "dataset": dataset,
        "cfg": cfg,
        "seed": SEED,
        "epochs": [1] if quick else epochs,
        "p_list": [0.3, 0.5] if quick else [0.1, 0.2, 0.3, 0.4, 0.5],
        "batches": 2 if quick else 5,
        "repetitions": 2 if quick else 20,
        "signal_repeats": 2 if quick else 4,
        "sigma_nom": SIGMA_NOM,
        "p_ref": P_REF,
        "quick": quick,
        "noise_mode": "dimension_normalized_utility_proxy",
        "public_split_seed": PUBLIC_SPLIT_SEED,
        "public_train_fraction": PUBLIC_TRAIN_FRACTION,
        "partition_seed_offset": PARTITION_SEED_OFFSET,
        "public_train_limit": 64 if quick else None,
        "protected_train_limit": 256 if quick else None,
        "source_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (Path(__file__), Path(common.__file__))
        },
    }


def check_run(output, settings, data_dir):
    """Reuse batches only with the same data directory, configuration and source."""
    config_path = output / "config.json"
    config = dict(
        settings,
        data_dir=str(data_dir.resolve()),
        device=str(common.DEVICE),
        torch_version=str(torch.__version__),
        numpy_version=np.__version__,
    )
    has_records = any((output / name).is_file() for name in ("batches.csv", "signal.csv"))
    if has_records or any((output / "checkpoints").glob("*.pt")):
        if not config_path.is_file():
            raise ValueError("Missing config.json for saved results. Choose a new --output-dir.")
        if json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise ValueError("Run configuration changed. Choose a new --output-dir.")
        return

    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")


def seed_for(*parts):
    text = ",".join(map(str, (SEED, *parts)))
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "little") % (2**31)


def flatten(state):
    return torch.cat([value.detach().reshape(-1) for value in state.values()]).double()


def make_checkpoints(dataset, cfg, data, epochs, folder, public_limit):
    """Train the checkpoint models on half of the public holdout."""
    paths = {epoch: folder / f"public_epoch{epoch}.pt" for epoch in epochs}
    if all(path.exists() for path in paths.values()):
        return paths
    common.set_seed(SEED)
    model = common.build_model(dataset)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=cfg["local_learning_rate"],
        momentum=cfg["local_momentum"],
        weight_decay=cfg["weight_decay"],
    )
    ids = np.random.default_rng(PUBLIC_SPLIT_SEED).permutation(len(data["y_val"]))
    ids = ids[: int(len(ids) * PUBLIC_TRAIN_FRACTION)]
    ids = ids[:public_limit]
    rng = np.random.default_rng(seed_for(4401))
    for epoch in range(1, max(epochs) + 1):
        model.train()
        order = rng.permutation(ids)
        for start in range(0, len(order), cfg["batch_size"]):
            selected = torch.as_tensor(order[start : start + cfg["batch_size"]], dtype=torch.long)
            x = common.normalize_batch(dataset, data["x_val"][selected])
            if dataset != "mnist" and cfg["use_augmentation"]:
                x = common.augment_cifar(x, rng, cfg["crop_padding"])
            y = data["y_val"][selected].to(common.DEVICE)
            optimizer.zero_grad(set_to_none=True)
            torch.nn.functional.cross_entropy(
                model(x), y, label_smoothing=cfg["label_smoothing"]
            ).backward()
            optimizer.step()
        print(f"Public checkpoint: epoch {epoch}/{max(epochs)}", flush=True)
        if epoch in paths:
            temporary = paths[epoch].with_suffix(".tmp")
            torch.save(
                {name: value.detach().cpu() for name, value in model.named_parameters()}, temporary
            )
            temporary.replace(paths[epoch])
    return paths


def uniform_reference(dataset, cfg, data, partitions, state):
    """Exact uniform-client loss gradient over complete protected client data."""
    model = common.build_model(dataset)
    common.load_params(model, state)
    model.eval()
    result = torch.zeros(common.count_parameters(model), dtype=torch.float64, device=common.DEVICE)
    for ids in partitions:
        for start in range(0, len(ids), cfg["reference_batch_size"]):
            selected = torch.as_tensor(
                ids[start : start + cfg["reference_batch_size"]], dtype=torch.long
            )
            x = common.normalize_batch(dataset, data["x_train"][selected])
            y = data["y_train"][selected].to(common.DEVICE)
            model.zero_grad(set_to_none=True)
            torch.nn.functional.cross_entropy(
                model(x), y, label_smoothing=cfg["label_smoothing"]
            ).backward()
            gradient = {name: value.grad for name, value in model.named_parameters()}
            result.add_(flatten(gradient), alpha=len(selected) / (len(partitions) * len(ids)))
    return result


def evaluate_batch(dataset, cfg, data, partitions, state, reference, epoch, p, batch, repeats):
    """Use Welford's update for the trace of the aggregate covariance."""
    model = common.build_model(dataset)
    p_key = int(round(p * 10**6))
    rng = np.random.default_rng(seed_for(epoch, p_key, batch, 8301))
    mean, m2, total_count = None, 0.0, 0
    # The analysis conditions on a positive count.
    for repeat in range(repeats):
        active = np.flatnonzero(rng.random(cfg["num_clients"]) < p)
        while len(active) == 0:
            active = np.flatnonzero(rng.random(cfg["num_clients"]) < p)
        aggregate = torch.zeros_like(reference)
        for client in active:
            direction = common.local_direction(
                dataset,
                model,
                state,
                data,
                partitions[int(client)],
                seed_for(epoch, p_key, batch, repeat, int(client), 9301),
                cfg["local_learning_rate"],
                cfg,
            )
            clipped, _, _ = common.clip_direction(direction, cfg["clipping_threshold"])
            aggregate.add_(flatten(clipped))
        aggregate.div_(len(active))
        total_count += len(active)
        if mean is None:
            mean = aggregate.clone()
        else:
            delta = aggregate - mean
            mean.add_(delta / (repeat + 1))
            m2 += torch.dot(delta, aggregate - mean).item()
    variance = max(m2 / (repeats - 1), 0.0)
    raw_bias = torch.sum((mean - reference) ** 2).item()
    return {
        "epoch": epoch,
        "p": p,
        "batch": batch,
        "repetitions": repeats,
        "V0": variance,
        "bias_raw": raw_bias,
        "bias_corrected": raw_bias - variance / repeats,
        "mean_active_clients": total_count / repeats,
    }


def load_reference(dataset, cfg, data, partitions, state, folder, epoch):
    ref_path = folder / f"reference_epoch{epoch}.pt"
    if ref_path.exists():
        reference = torch.load(ref_path, map_location=common.DEVICE, weights_only=True)
    else:
        reference = uniform_reference(dataset, cfg, data, partitions, state)
        temporary = ref_path.with_suffix(".tmp")
        torch.save(reference.cpu(), temporary)
        temporary.replace(ref_path)
    return reference.to(common.DEVICE)


def evaluate_signal(dataset, cfg, data, partitions, state, reference, epoch, repeats):
    """Estimate the signal and both variance components under full participation."""
    model = common.build_model(dataset)
    n = len(partitions)
    total = torch.zeros_like(reference)
    var_sum, clipped_count, norm_sum = 0.0, 0, 0.0
    loc_sum, client_mean_sq = 0.0, 0.0
    for client, ids in enumerate(partitions):
        client_sum = torch.zeros_like(reference)
        client_sq = 0.0
        for repeat in range(repeats):
            direction = common.local_direction(
                dataset,
                model,
                state,
                data,
                ids,
                seed_for(epoch, "signal", client, repeat, 6301),
                cfg["local_learning_rate"],
                cfg,
            )
            clipped, was_clipped, norm = common.clip_direction(direction, cfg["clipping_threshold"])
            vector = flatten(clipped)
            client_sum.add_(vector)
            client_sq += torch.dot(vector, vector).item()
            clipped_count += int(was_clipped)
            norm_sum += norm
        local_var = (client_sq - torch.dot(client_sum, client_sum).item() / repeats) / (repeats - 1)
        var_sum += max(local_var, 0.0) / repeats
        loc_sum += max(local_var, 0.0)
        client_mean = client_sum / repeats
        client_mean_sq += torch.dot(client_mean, client_mean).item()
        total.add_(client_sum)
    mean = total / (n * repeats)
    trace_var = var_sum / n**2
    grad_sq = torch.dot(reference, reference).item()
    inner = torch.dot(mean, reference).item()
    signal_sq = torch.dot(mean, mean).item() - trace_var
    # Each client mean still contains the variance of its finite set of local paths.
    s_loc = loc_sum / n
    s_het = max(client_mean_sq / n - torch.dot(mean, mean).item() - (n - 1) / n**2 * var_sum, 0.0)
    return {
        "epoch": epoch,
        "clients": n,
        "repeats": repeats,
        "grad_sq": grad_sq,
        "signal_sq": signal_sq,
        "inner": inner,
        "trace_var_mean": trace_var,
        "scale_c": inner / grad_sq,
        "cos_theta": inner / math.sqrt(max(signal_sq, 1e-300) * grad_sq),
        "bias_raw": torch.sum((mean - reference) ** 2).item() - trace_var,
        "bias_directional": signal_sq - inner**2 / grad_sq,
        "s_loc": s_loc,
        "s_het": s_het,
        "clip_fraction": clipped_count / (n * repeats),
        "mean_direction_norm": norm_sum / (n * repeats),
    }


def read_rows(path):
    return (
        pd.read_csv(path, float_precision="round_trip").to_dict("records") if path.exists() else []
    )


def save_rows(path, rows):
    temporary = path.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(temporary, index=False)
    temporary.replace(path)


def collect_measurements(settings, data_dir, output):
    dataset, cfg = settings["dataset"], settings["cfg"]
    epochs = settings["epochs"]
    folder = output / "checkpoints"
    folder.mkdir(exist_ok=True)
    batch_path = output / "batches.csv"
    signal_path = output / "signal.csv"
    rows = read_rows(batch_path)
    signal = read_rows(signal_path)
    expected = {
        (e, p, b) for e in epochs for p in settings["p_list"] for b in range(settings["batches"])
    }
    done = {(row["epoch"], row["p"], row["batch"]) for row in rows}
    measured = {row["epoch"] for row in signal}
    if (
        len(rows) != len(done)
        or not done <= expected
        or any(row["repetitions"] != settings["repetitions"] for row in rows)
    ):
        raise ValueError(f"Unexpected or duplicate batches in {batch_path}")
    if (
        len(signal) != len(measured)
        or not measured <= set(epochs)
        or any(
            row["repeats"] != settings["signal_repeats"] or row["clients"] != cfg["num_clients"]
            for row in signal
        )
    ):
        raise ValueError(f"Unexpected or duplicate measurements in {signal_path}")
    if done == expected and measured == set(epochs):
        return pd.DataFrame(rows), pd.DataFrame(signal)

    if (done or measured) and any(not (folder / f"public_epoch{e}.pt").is_file() for e in epochs):
        raise ValueError("Missing checkpoint for a partial run. Choose a new --output-dir.")

    data = common.load_data(dataset, cfg, data_dir)
    limit = settings["protected_train_limit"]
    if limit is not None:
        data["x_train"] = data["x_train"][:limit]
        data["y_train"] = data["y_train"][:limit]
    partitions = common.dirichlet_partition(data["y_train"], cfg, SEED + PARTITION_SEED_OFFSET)
    checkpoints = make_checkpoints(
        dataset, cfg, data, epochs, folder, settings["public_train_limit"]
    )

    for epoch, path in checkpoints.items():
        pending = [(p, b) for e, p, b in sorted(expected - done) if e == epoch]
        if not pending:
            continue
        state = torch.load(path, map_location=common.DEVICE, weights_only=True)
        reference = load_reference(dataset, cfg, data, partitions, state, folder, epoch)
        for p, batch in pending:
            row = evaluate_batch(
                dataset,
                cfg,
                data,
                partitions,
                state,
                reference,
                epoch,
                p,
                batch,
                settings["repetitions"],
            )
            rows.append(row)
            save_rows(batch_path, rows)
            print(
                f"epoch={epoch}, p={p:g}, batch={batch + 1}/{settings['batches']}, V0={row['V0']:.6g}",
                flush=True,
            )

    for epoch, path in checkpoints.items():
        if epoch in measured:
            continue
        state = torch.load(path, map_location=common.DEVICE, weights_only=True)
        reference = load_reference(dataset, cfg, data, partitions, state, folder, epoch)
        row = evaluate_signal(
            dataset, cfg, data, partitions, state, reference, epoch, settings["signal_repeats"]
        )
        signal.append(row)
        save_rows(signal_path, signal)
        print(
            f"epoch={epoch}, scale={row['scale_c']:.3f}, clipped={row['clip_fraction']:.2f}",
            flush=True,
        )
    return pd.DataFrame(rows), pd.DataFrame(signal)


def inverse_count_moments(n, p):
    """Conditional on K>=1: nu1=E[1/K], nu2=E[1/K^2], phi=E[(N-K)/(K(N-1))]."""
    weights = [math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(1, n + 1)]
    total = sum(weights)
    nu1 = sum(w / k for k, w in enumerate(weights, 1)) / total
    nu2 = sum(w / k**2 for k, w in enumerate(weights, 1)) / total
    phi = sum(w * (n - k) / (k * (n - 1)) for k, w in enumerate(weights, 1)) / total
    return nu1, nu2, phi


def fit_fluctuation(p, v0, n):
    """Fit V0 as a diagnostic. The prediction uses independent client measurements."""
    v0 = np.asarray(v0, dtype=float)
    if len(v0) < 2 or not np.all(v0 > 0):
        return np.array([np.nan, np.nan])
    x = np.array([[m[0], m[2]] for m in (inverse_count_moments(n, q) for q in p)])
    w = 1.0 / v0
    design = torch.from_numpy(x * w[:, None])
    target = torch.from_numpy(v0 * w)
    coef = torch.linalg.lstsq(design, target, driver="gelsd").solution.numpy()
    if np.any(coef < 0):
        # A constrained optimum on the boundary uses only one term.
        best = None
        for j in range(2):
            single = np.zeros(2)
            single[j] = np.sum(x[:, j] * w**2 * v0) / np.sum((x[:, j] * w) ** 2)
            error = np.sum(((x * single).sum(axis=1) / v0 - 1) ** 2)
            if best is None or error < best[0]:
                best = (error, single)
        coef = best[1]
    return coef


def summarize(raw, cfg):
    """Express the fluctuation and squared bias in units of C^2."""
    n, scale = cfg["num_clients"], cfg["clipping_threshold"] ** 2
    columns = ["V0", "bias_corrected", "mean_active_clients"]
    checkpoints = raw.groupby(["epoch", "p"])[columns].mean().reset_index()
    checkpoints["V0"] /= scale
    checkpoints["bias_corrected"] /= scale
    checkpoints = checkpoints.rename(columns={"V0": "V0_over_C2", "bias_corrected": "bias_over_C2"})
    plateau = (SIGMA_NOM / (P_REF * n)) ** 2  # sigma_nom(p)^2/(Np)^2, independent of p
    rows = []
    for p, group in checkpoints.groupby("p", sort=True):
        nu1, nu2, phi = inverse_count_moments(n, p)
        sigma = SIGMA_NOM * p / P_REF
        rows.append(
            {
                "p": p,
                "checkpoints": len(group),
                "sigma_nom": sigma,
                "mean_active_clients": group["mean_active_clients"].mean(),
                "nu1": nu1,
                "nu2": nu2,
                "phi": phi,
                "V0_mean": group.V0_over_C2.mean(),
                "V0_std": group.V0_over_C2.std(ddof=1),
                "bias_mean": group.bias_over_C2.mean(),
                "bias_std": group.bias_over_C2.std(ddof=1),
                "V_DP": sigma**2 * nu2,
                "V_DP_plateau": plateau,
            }
        )
    summary = pd.DataFrame(rows)
    coef = fit_fluctuation(summary.p, summary.V0_mean, n)
    summary["V0_fit"] = coef[0] * summary.nu1 + coef[1] * summary.phi
    summary["total_fluctuation"] = summary.V0_mean + summary.V_DP
    grid = np.linspace(summary.p.min(), summary.p.max(), 41)
    moments = [inverse_count_moments(n, q) for q in grid]
    curve = pd.DataFrame(
        {
            "p": grid,
            "V0_fit": [coef[0] * m[0] + coef[1] * m[2] for m in moments],
            "V_DP": [(SIGMA_NOM * q / P_REF) ** 2 * m[1] for q, m in zip(grid, moments)],
        }
    )
    return summary, checkpoints, coef, curve


def paper_numbers(summary, coef, signal, rel, scale):
    """Aggregate diagnostics over the participation grid."""
    s = summary.set_index("p")
    p = s.index.to_numpy()
    ref = min(p, key=lambda q: abs(q - P_REF))
    total = s.total_fluctuation
    rows = []

    def add(name, value, note=""):
        rows.append({"quantity": name, "value": float(value), "note": note})

    add(
        "bias_variation_pct",
        100 * (s.bias_mean.max() - s.bias_mean.min()) / s.bias_mean.mean(),
        "(max-min)/mean of the squared bias over p",
    )
    if len(p) >= 2 and np.all(s.V0_mean > 0):
        add(
            "V0_loglog_slope",
            linear_regression(np.log(p), np.log(s.V0_mean)).slope,
            "slope of log V0 versus log p",
        )
    add("fit_s_loc", coef[0], "least-squares fit, units C^2")
    add("fit_s_het", coef[1], "least-squares fit, units C^2")
    add(
        "fit_max_rel_error_pct",
        100 * np.max(np.abs(s.V0_fit / s.V0_mean - 1)),
        "largest |fit/V0 - 1| over p",
    )
    for q in p:
        add(
            f"VDP_premium_pct_p{q:g}",
            100 * (s.V_DP[q] / s.V_DP_plateau[q] - 1),
            "(Np)^2 nu2(p) - 1",
        )
    for q in p:
        add(f"V0_over_VDP_p{q:g}", s.V0_mean[q] / s.V_DP[q])
    add(
        f"bias_over_total_fluct_p{ref:g}",
        s.bias_mean[ref] / total[ref],
        "squared bias / (V0 + V_DP)",
    )
    add(f"total_fluct_drop_pct_p{p[0]:g}_to_p{ref:g}", 100 * (1 - total[ref] / total[p[0]]))
    add(f"total_fluct_drop_pct_p{ref:g}_to_p{p[-1]:g}", 100 * (1 - total[p[-1]] / total[ref]))
    a_hat, c_dp = coef.sum(), s.V_DP_plateau.iloc[0]
    add("A_hat", a_hat, "s_loc + s_het, units C^2")
    add("C_DP", c_dp, "(SIGMA_NOM/(P_REF*N))^2, units C^2")
    add("C_DP_over_A_hat", c_dp / a_hat)
    add(
        "premium_level_ratio",
        (a_hat + 3 * c_dp) / a_hat,
        "(A_hat + 3 C_DP)/A_hat, coefficient 3 of the schedule",
    )
    add(
        "p_star_multiplier",
        np.sqrt((a_hat + 3 * c_dp) / a_hat),
        "first-order p* with / without the premium",
    )
    for _, s in signal.sort_values("epoch").iterrows():
        e = int(s.epoch)
        add(
            f"scale_c_epoch{e}", s.scale_c, "<E z, grad F>/||grad F||^2, from momentum and clipping"
        )
        add(f"cos_theta_epoch{e}", s.cos_theta, "cosine between E z and grad F")
        add(f"clip_fraction_epoch{e}", s.clip_fraction, "fraction of clipped local directions")
    r = rel.set_index("p")
    for q in r.index:
        add(f"NSR_total_p{q:g}", r.total_rel_mean[q], "(V0 + V_DP)/||E z||^2 of a single release")
    add(
        "directional_bias_rel",
        r.bias_dir_rel_mean.iloc[0],
        "||E z - c* grad F||^2/||E z||^2 = sin^2(theta)",
    )
    for _, s in signal.sort_values("epoch").iterrows():
        add(
            f"s_loc_over_C2_epoch{int(s.epoch)}",
            s.s_loc / scale,
            "Lemma 2 constant, measured over all clients",
        )
        add(
            f"s_het_over_C2_epoch{int(s.epoch)}",
            s.s_het / scale,
            "Lemma 2 constant, measured over all clients",
        )
    add(
        "lemma2_pred_max_rel_error_pct",
        100 * (r.V0_rel_pred / r.V0_rel_mean - 1).abs().max(),
        "largest |prediction/measured - 1| over p, no fitting",
    )
    return pd.DataFrame(rows)


def relative_summary(checkpoints, signal, summary, cfg):
    """Normalize by the signal energy at each checkpoint before averaging."""
    scale = cfg["clipping_threshold"] ** 2
    n = cfg["num_clients"]
    cols = ["epoch", "signal_sq", "bias_directional", "s_loc", "s_het"]
    ck = checkpoints.merge(signal[cols], on="epoch")
    ck["V0_rel"] = ck.V0_over_C2 * scale / ck.signal_sq
    ck["V_DP_rel"] = ck.p.map(summary.set_index("p")["V_DP"]) * scale / ck.signal_sq
    ck["total_rel"] = ck.V0_rel + ck.V_DP_rel
    ck["bias_dir_rel"] = ck.bias_directional / ck.signal_sq
    ck["deviation_rel"] = ck.bias_over_C2 * scale / ck.signal_sq
    lemma = [lemma2(n, q, a, b) for q, a, b in zip(ck.p, ck.s_loc, ck.s_het)]
    ck["V0_rel_pred"] = [v / sq for v, sq in zip(lemma, ck.signal_sq)]
    ck["V0_pred_C2"] = [v / scale for v in lemma]
    rows = []
    for p, group in ck.groupby("p", sort=True):
        row = {"p": p, "checkpoints": len(group)}
        for name in ("total_rel", "V0_rel", "V_DP_rel", "bias_dir_rel", "deviation_rel"):
            row[f"{name}_mean"] = group[name].mean()
            row[f"{name}_std"] = group[name].std(ddof=1)
        row["V0_rel_pred"] = group.V0_rel_pred.mean()
        row["V0_pred_C2"] = group.V0_pred_C2.mean()
        rows.append(row)
    rel = pd.DataFrame(rows)
    coef = fit_fluctuation(rel.p, rel.V0_rel_mean, n)
    moments = [inverse_count_moments(n, q) for q in rel.p]
    rel["V0_rel_fit"] = [coef[0] * m[0] + coef[1] * m[2] for m in moments]
    grid = np.linspace(rel.p.min(), rel.p.max(), 41)
    curve = pd.DataFrame(
        {
            "p": grid,
            "V0_rel_fit": [
                coef[0] * m[0] + coef[1] * m[2] for m in (inverse_count_moments(n, q) for q in grid)
            ],
        }
    )
    per_ck = signal.set_index("epoch").loc[sorted(set(ck.epoch))]
    curve["V0_rel_pred"] = [
        np.mean(
            [
                lemma2(n, q, a, b) / sq
                for a, b, sq in zip(per_ck.s_loc, per_ck.s_het, per_ck.signal_sq)
            ]
        )
        for q in grid
    ]
    curve["V0_pred_C2"] = [
        np.mean([lemma2(n, q, a, b) / scale for a, b in zip(per_ck.s_loc, per_ck.s_het)])
        for q in grid
    ]
    return rel, curve


def lemma2(n, p, s_loc, s_het):
    """Lemma 2: V0(p) = s_loc * E[1/K] + s_het * E[(N-K)/(K(N-1))], conditional on K>=1."""
    nu1, _, phi = inverse_count_moments(n, p)
    return s_loc * nu1 + s_het * phi


def export_results(raw, signal, settings, output):
    cfg = settings["cfg"]
    if not np.isfinite(raw[["V0", "bias_corrected"]]).all().all():
        raise ValueError("Non-finite variance or bias in batches.csv.")
    if not np.isfinite(signal[["signal_sq", "s_loc", "s_het"]]).all().all():
        raise ValueError("Non-finite signal estimate in signal.csv.")
    summary, checkpoints, coef, curve = summarize(raw, cfg)
    rel, curve_rel = relative_summary(checkpoints, signal, summary, cfg)
    summary["V0_pred"] = summary.p.map(rel.set_index("p")["V0_pred_C2"])
    curve["V0_pred"] = curve_rel["V0_pred_C2"].to_numpy()
    summary.to_csv(output / "summary.csv", index=False)
    rel.to_csv(output / "summary_rel.csv", index=False)

    config = [{"parameter": k, "value": str(v)} for k, v in settings.items() if k != "cfg"]
    config.extend({"parameter": f"cfg.{k}", "value": str(v)} for k, v in cfg.items())
    sheets = {
        "summary": summary,
        "fit_curve": curve,
        "summary_rel": rel,
        "fit_curve_rel": curve_rel,
        "signal": signal,
        "paper_numbers": paper_numbers(summary, coef, signal, rel, cfg["clipping_threshold"] ** 2),
        "checkpoints": checkpoints,
        "batches": raw,
        "config": pd.DataFrame(config),
    }
    path = output / f"exp2_decomposition_{settings['dataset']}.xlsx"
    temporary = path.with_suffix(".tmp.xlsx")
    with pd.ExcelWriter(temporary, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name, index=False)
    temporary.replace(path)
    print(f"Saved {path}")


def main():
    parser = common.experiment_parser(__doc__)
    args = parser.parse_args()
    if not args.data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory {args.data_dir} not found. Set --data-dir.")
    output = common.output_dir(args, "exp2_decomposition")
    settings = experiment_settings(args.dataset, args.quick)
    check_run(output, settings, args.data_dir)
    raw, signal = collect_measurements(settings, args.data_dir, output)
    export_results(raw, signal, settings, output)


if __name__ == "__main__":
    main()
