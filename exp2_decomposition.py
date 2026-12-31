"""Experiment 2: decompose the observation error at fixed public checkpoints."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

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


def experiment_settings(dataset, quick, deterministic=False):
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
        "deterministic": deterministic,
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
        cuda_version=torch.version.cuda,
        cudnn_version=torch.backends.cudnn.version() if common.DEVICE.type == "cuda" else None,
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
    """Average full-client loss gradients with equal client weights for the bias diagnostic."""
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
    squared_bias = torch.sum((mean - reference) ** 2).item()
    return {
        "epoch": epoch,
        "p": p,
        "batch": batch,
        "repetitions": repeats,
        "V0": variance,
        "squared_bias_uncorrected": squared_bias,
        "squared_bias_corrected": squared_bias - variance / repeats,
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
    if not math.isfinite(signal_sq) or signal_sq <= 0:
        raise ValueError(f"Invalid signal energy at epoch {epoch}: {signal_sq}")
    if not math.isfinite(grad_sq) or grad_sq <= 0:
        raise ValueError(f"Invalid reference gradient energy at epoch {epoch}: {grad_sq}")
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
        "cos_theta": inner / math.sqrt(signal_sq * grad_sq),
        "squared_bias_corrected": torch.sum((mean - reference) ** 2).item() - trace_var,
        # Projecting onto the reference removes any difference in scale.
        "directional_residual_sq": signal_sq - inner**2 / grad_sq,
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
    if n < 2 or not 0 < p <= 1:
        raise ValueError("The decomposition requires at least two clients and 0 < p <= 1.")
    weights = [math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(1, n + 1)]
    total = sum(weights)
    nu1 = sum(w / k for k, w in enumerate(weights, 1)) / total
    nu2 = sum(w / k**2 for k, w in enumerate(weights, 1)) / total
    phi = sum(w * (n - k) / (k * (n - 1)) for k, w in enumerate(weights, 1)) / total
    return nu1, nu2, phi


def lemma2(n, p, s_loc, s_het):
    """Lemma 2: V0(p) = s_loc * E[1/K] + s_het * E[(N-K)/(K(N-1))], conditional on K>=1."""
    nu1, _, phi = inverse_count_moments(n, p)
    return s_loc * nu1 + s_het * phi


def checkpoint_statistics(raw, signal, cfg):
    """Average independent batches at each frozen model before pooling checkpoints."""
    if not np.isfinite(raw[["V0", "squared_bias_corrected"]]).all().all():
        raise ValueError("Non-finite variance or squared bias in batches.csv.")
    if not np.isfinite(signal[["signal_sq", "s_loc", "s_het"]]).all().all():
        raise ValueError("Non-finite signal estimate in signal.csv.")
    if (signal["signal_sq"] <= 0).any():
        raise ValueError("Signal energy must be positive at every checkpoint.")
    if set(raw["epoch"]) != set(signal["epoch"]):
        raise ValueError("Expected full-participation measurements at every checkpoint.")

    measurements = ["V0", "squared_bias_corrected", "mean_active_clients"]
    grouped = raw.groupby(["epoch", "p"], as_index=False)[measurements].mean()
    ck = grouped.merge(
        signal[["epoch", "signal_sq", "s_loc", "s_het"]], on="epoch", validate="many_to_one"
    )
    scale = cfg["clipping_threshold"] ** 2
    ck["V0_over_C2"] = ck["V0"] / scale
    ck["squared_bias_over_C2"] = ck["squared_bias_corrected"] / scale
    ck["V0_rel"] = ck["V0"] / ck["signal_sq"]
    ck["squared_bias_rel"] = ck["squared_bias_corrected"] / ck["signal_sq"]
    return ck


def predict(p, signal, cfg):
    """Compute the noiseless and Gaussian terms from full participation and the count law."""
    n = cfg["num_clients"]
    scale = cfg["clipping_threshold"] ** 2
    nu1, nu2, phi = inverse_count_moments(n, p)
    sigma = SIGMA_NOM * p / P_REF
    predicted = lemma2(n, p, signal["s_loc"], signal["s_het"])
    gaussian = sigma**2 * nu2
    return {
        "p": p,
        "sigma_nom": sigma,
        "nu1": nu1,
        "nu2": nu2,
        "phi": phi,
        "V0_pred": predicted.mean() / scale,
        "V_DP": gaussian,
        "V0_rel_pred": (predicted / signal["signal_sq"]).mean(),
        "V_DP_rel_mean": (gaussian * scale / signal["signal_sq"]).mean(),
    }


def summarize(raw, signal, cfg):
    """Report one table in units of C^2 and one normalized by checkpoint signal energy."""
    ck = checkpoint_statistics(raw, signal, cfg)
    rows, relative_rows = [], []
    for p, group in ck.groupby("p", sort=True):
        prediction = predict(p, signal, cfg)
        dp_rel = prediction["V_DP"] * cfg["clipping_threshold"] ** 2 / group["signal_sq"]
        total_rel = group["V0_rel"] + dp_rel
        measured = group["V0_rel"].mean()
        if measured <= 0:
            raise ValueError(f"Relative prediction error is undefined for zero variance at p={p}.")
        relative_rows.append(
            {
                "p": p,
                "checkpoints": len(group),
                "V0_rel_mean": measured,
                "V0_rel_std": group["V0_rel"].std(),
                "V0_rel_pred": prediction["V0_rel_pred"],
                "V_DP_rel_mean": dp_rel.mean(),
                "V_DP_rel_std": dp_rel.std(),
                "total_rel_mean": total_rel.mean(),
                "total_rel_std": total_rel.std(),
                "squared_bias_rel_mean": group["squared_bias_rel"].mean(),
                "squared_bias_rel_std": group["squared_bias_rel"].std(),
                "prediction_error_pct": 100 * abs(prediction["V0_rel_pred"] / measured - 1),
                "dp_share_pct": 100 * dp_rel.mean() / total_rel.mean(),
            }
        )
        rows.append(
            {
                "p": p,
                "checkpoints": len(group),
                "sigma_nom": prediction["sigma_nom"],
                "mean_active_clients": group["mean_active_clients"].mean(),
                "nu1": prediction["nu1"],
                "nu2": prediction["nu2"],
                "phi": prediction["phi"],
                "V0_mean": group["V0_over_C2"].mean(),
                "V0_std": group["V0_over_C2"].std(),
                "V0_pred": prediction["V0_pred"],
                "V_DP": prediction["V_DP"],
                "total_fluctuation": group["V0_over_C2"].mean() + prediction["V_DP"],
                "squared_bias_mean": group["squared_bias_over_C2"].mean(),
                "squared_bias_std": group["squared_bias_over_C2"].std(),
            }
        )

    grid = np.linspace(ck.p.min(), ck.p.max(), 41)
    curve = pd.DataFrame([predict(p, signal, cfg) for p in grid])
    return pd.DataFrame(rows), pd.DataFrame(relative_rows), ck, curve


def paper_numbers(relative):
    """Statistics in Fig. 3, all based on the same checkpoint normalization."""
    table = relative.set_index("p").sort_index()
    numbers = {
        "lemma2_pred_max_rel_error_pct": table["prediction_error_pct"].max(),
        "dp_share_min_pct": table["dp_share_pct"].min(),
        "dp_share_max_pct": table["dp_share_pct"].max(),
    }
    for p, row in table.iterrows():
        numbers[f"prediction_error_pct_p{p:g}"] = row["prediction_error_pct"]
        numbers[f"dp_share_pct_p{p:g}"] = row["dp_share_pct"]

    total = table["total_rel_mean"]
    for start, end in [(total.index.min(), P_REF), (P_REF, total.index.max())]:
        if start < end and start in total.index and end in total.index:
            key = f"total_rel_drop_pct_p{start:g}_to_p{end:g}"
            numbers[key] = 100 * (1 - total.loc[end] / total.loc[start])
    return pd.DataFrame(numbers.items(), columns=["quantity", "value"])


def export_results(raw, signal, settings, output):
    cfg = settings["cfg"]
    summary, rel, checkpoints, curve = summarize(raw, signal, cfg)
    summary.to_csv(output / "summary.csv", index=False)
    rel.to_csv(output / "summary_rel.csv", index=False)

    shared = {k: v for k, v in settings.items() if k not in {"cfg", "sigma_nom"}}
    shared.update(cfg, sigma_nom_at_p_ref=settings["sigma_nom"])
    config = [("all", key, str(value)) for key, value in sorted(shared.items())]
    for row in summary.itertuples():
        scenario = f"p={row.p:.2f}"
        config.append((scenario, "participation_probability", str(row.p)))
        config.append((scenario, "sigma_nom", str(row.sigma_nom)))
    sheets = {
        "summary": summary,
        "prediction_curve": curve[["p", "V0_pred", "V_DP"]],
        "summary_rel": rel,
        "prediction_curve_rel": curve[["p", "V0_rel_pred", "V_DP_rel_mean"]],
        "signal": signal,
        "paper_numbers": paper_numbers(rel),
        "checkpoints": checkpoints,
        "batches": raw,
        "config": pd.DataFrame(config, columns=["scenario", "parameter", "value"]),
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
    common.configure_determinism(args.deterministic)
    if not args.data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory {args.data_dir} not found. Set --data-dir.")
    output = common.output_dir(args, "exp2_decomposition")
    settings = experiment_settings(args.dataset, args.quick, args.deterministic)
    check_run(output, settings, args.data_dir)
    raw, signal = collect_measurements(settings, args.data_dir, output)
    export_results(raw, signal, settings, output)


if __name__ == "__main__":
    main()
