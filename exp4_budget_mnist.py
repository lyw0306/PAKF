"""Experiment 4: MNIST classification at a fixed client-level privacy budget."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

import exp2_decomposition as public
import pakf_accountant as accountant
import pakf_exp_common as common
from runs import write_workbook


METHODS = ("DP-FedAvg", "DP-FedAvg-EMA", "PAKF-ExpK", "PAKF")
PHASES = (0.5, 0.1, 0.4, 0.2)
ROUNDS_PER_PHASE = 15
SCHEDULE = np.repeat(PHASES, ROUNDS_PER_PHASE)
SEEDS = (2026, 2027, 2028)
CLIENTS, BATCH = 100, 64
ALPHA = 0.5
EPSILON, DELTA, MAX_ORDER = 8.0, 1e-5, 64
FEATURES, CLASSES = 128, 10
DIM = (FEATURES + 1) * CLASSES
PILOT_CLIENTS, CLIP_QUANTILE = 40, 0.90
EMA_GAIN = 0.30
MIN_GAIN, MAX_GAIN = 0.08, 0.92
PROCESS, INNOVATION, FLOOR = 0.04, 0.40, 0.04


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checksum(config_id, value):
    text = json.dumps([config_id, value], sort_keys=True, allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def read_cached(path, config_id):
    obj = read_json(path)
    if obj["checksum"] != checksum(config_id, obj["value"]):
        raise ValueError(f"Cached result or settings changed: {path.name}")
    return obj["value"]


def write_cached(path, config_id, value):
    write_json(path, {"checksum": checksum(config_id, value), "value": value})


def budget():
    target = accountant.calibrate(CLIENTS, SCHEDULE, EPSILON, DELTA, MAX_ORDER)
    sigma = math.ceil(target["sigma"] * 1e5) / 1e5
    result = accountant.account(CLIENTS, SCHEDULE, sigma, DELTA, MAX_ORDER)
    if result["epsilon_bound"] > EPSILON or sigma < 1:
        raise ValueError("The chosen multiplier fails the privacy check.")
    return dict(result, epsilon_target=EPSILON, scope="one method, one run under Theorem 1")


def load_mnist(root):
    cfg = common.base_config("mnist")
    data = common.load_data("mnist", cfg, root)
    for split, size in (("train", 54000), ("val", 6000), ("test", 10000)):
        x, y = data[f"x_{split}"], data[f"y_{split}"]
        if x.shape != (size, 1, 28, 28) or y.shape != (size,) or not (0 <= y.min() and y.max() < 10):
            raise ValueError(f"Unexpected MNIST {split} split.")

    # Experiment 2 trains the backbone on the first half of this same permutation.
    ids = np.random.default_rng(public.PUBLIC_SPLIT_SEED).permutation(len(data["y_val"]))
    calibration = ids[int(len(ids) * public.PUBLIC_TRAIN_FRACTION):]
    if len(calibration) != 3000:
        raise ValueError("Expected 3,000 public examples for calibration.")
    return data, calibration


def get_backbone(data, folder):
    folder.mkdir(parents=True, exist_ok=True)
    holdout = {key: data[key] for key in ("x_val", "y_val")}
    cfg = public.experiment_settings("mnist", quick=False)["cfg"]
    return public.make_checkpoints("mnist", cfg, holdout, [3], folder, None)[3]


@torch.no_grad()
def extract(checkpoint, data, calibration):
    model = common.MNISTResidualCNN()
    model.load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True
    )
    model.fc = torch.nn.Identity()
    model.eval().requires_grad_(False).to(common.DEVICE)

    def features(x):
        batches = [model(common.normalize_batch("mnist", part)) for part in x.split(256)]
        return torch.cat(batches).double()

    pilot = features(data["x_val"][calibration])
    center = pilot.mean(0)

    # The last coordinate is the trainable bias input. Its gradient is clipped too.
    def design(x):
        return F.pad(F.normalize(x - center, dim=1), (0, 1), value=1.0)

    return {
        "pilot": design(pilot),
        "train": design(features(data["x_train"])),
        "test": design(features(data["x_test"])),
    }


def partitions(y, count, min_size, seed):
    settings = dict(num_clients=count, dirichlet_alpha=ALPHA, min_client_samples=min_size)
    return common.dirichlet_partition(y, settings, seed)


def client_batches(parts, ids, rng):
    return np.stack([rng.choice(parts[i], BATCH, replace=True) for i in ids])


def client_gradients(x, y, w):
    """One SGD step gives each client's batch-mean softmax gradient, including the bias."""
    residual = (x @ w).softmax(-1) - F.one_hot(y, CLASSES).to(x.dtype)
    return x.transpose(1, 2).bmm(residual) / x.shape[1]


def clipped_average(gradients, radius):
    flat = gradients.flatten(1)
    norms = torch.linalg.vector_norm(flat, dim=1)
    scales = radius / norms.clamp_min(radius)
    return (gradients * scales[:, None, None]).mean(0)


@dataclass(frozen=True)
class Settings:
    clipping: float
    initial_variance: float
    learning_rate: float
    sigma: float


def public_settings(x, y, sigma):
    parts = partitions(y, PILOT_CLIENTS, 1, 7788)
    idx = client_batches(parts, range(PILOT_CLIENTS), np.random.default_rng(900000))
    zero = x.new_zeros((FEATURES + 1, CLASSES))
    targets = y.to(x.device)
    g = client_gradients(x[idx], targets[idx], zero)
    norms = torch.linalg.vector_norm(g.flatten(1), dim=1).cpu().numpy()
    clipping = float(np.quantile(norms, CLIP_QUANTILE))
    initial = float(np.median(norms**2) / DIM)
    # The softmax loss Hessian is bounded by half the design second moment.
    largest = torch.linalg.eigvalsh((x.T @ x / len(x)).cpu())[-1].item()
    if not all(math.isfinite(v) and v > 0 for v in (clipping, initial, largest)):
        raise ValueError("Invalid public pilot statistics.")
    return Settings(clipping, initial, 2.0 / largest, sigma)


def gain_step(method, count, p, posterior, last_innovation, cfg):
    if count <= 0:
        raise ValueError("Skip empty rounds before calling gain_step.")
    if method == "DP-FedAvg":
        return 1.0, posterior
    if method == "DP-FedAvg-EMA":
        return EMA_GAIN, posterior
    if method not in ("PAKF-ExpK", "PAKF"):
        raise ValueError(method)
    # Only the gain uses the expected count. Both methods add noise scaled by K_t.
    k = CLIENTS * p if method == "PAKF-ExpK" else count
    v = cfg.initial_variance
    predicted = posterior + max(PROCESS * v, 1e-14) + INNOVATION * last_innovation
    observed = (1 + 1 / BATCH) * v / k + (cfg.sigma * cfg.clipping / k) ** 2 + FLOOR * v
    gain = min(MAX_GAIN, max(MIN_GAIN, predicted / (predicted + observed + 1e-14)))
    return gain, max((1 - gain) * predicted, 1e-14)


def noise_sd(count, cfg):
    """The privacy accountant calibrates sigma directly, without dimension scaling."""
    if count <= 0:
        raise ValueError("No release on an empty round.")
    return cfg.sigma * cfg.clipping / count


@torch.no_grad()
def train_seed(seed, features, y_train, y_test, cfg):
    parts = partitions(y_train, CLIENTS, 20, seed + 100)
    x = features["train"]
    labels = y_train.to(x.device)
    targets = y_test.to(x.device)
    # Partition IDs are public. Draw fresh streams for check-ins, batches and noise.
    clients, samples, gaussian = [
        np.random.default_rng(s) for s in np.random.SeedSequence().spawn(3)
    ]
    weights = {m: x.new_zeros((FEATURES + 1, CLASSES)) for m in METHODS}
    states = {m: torch.zeros_like(w) for m, w in weights.items()}
    posterior = dict.fromkeys(METHODS, cfg.initial_variance)
    innovation = dict.fromkeys(METHODS, 0.0)
    rows = []
    for r, p in enumerate(SCHEDULE, start=1):
        phase = 1 + (r - 1) // ROUNDS_PER_PHASE
        active = np.flatnonzero(clients.random(CLIENTS) < p)
        k = len(active)
        lr = cfg.learning_rate * (0.55 + 0.45 * math.cos(math.pi * (r - 1) / (len(SCHEDULE) - 1)))
        if k:
            idx = client_batches(parts, active, samples)
            batch, truth = x[idx], labels[idx]
            sd = noise_sd(k, cfg)
            # Common random numbers for paired utility comparisons. The budget
            # is per trajectory and does not cover a joint release of the runs.
            noise = (
                torch.as_tensor(
                    gaussian.standard_normal((FEATURES + 1, CLASSES)),
                    device=x.device,
                    dtype=x.dtype,
                )
                * sd
            )
        for method in METHODS:
            gain = None
            if k:
                gain, posterior[method] = gain_step(
                    method, k, float(p), posterior[method], innovation[method], cfg
                )
                grads = client_gradients(batch, truth, weights[method])
                observation = clipped_average(grads, cfg.clipping) + noise
                change = observation - states[method]
                innovation[method] = change.square().mean().item()
                if gain == 1.0:
                    states[method] = observation
                else:
                    states[method].add_(change, alpha=gain)
                weights[method].add_(states[method], alpha=-lr)
            scores = features["test"] @ weights[method]
            if not torch.isfinite(scores).all():
                raise FloatingPointError(f"Nonfinite scores at round {r}, seed {seed}, {method}")
            accuracy = (scores.argmax(1) == targets).sum().item() / len(targets)
            rows.append(
                dict(
                    seed=seed,
                    method=method,
                    round=r,
                    phase=phase,
                    p=float(p),
                    active_clients=k,
                    gain=gain,
                    noise_std=sd if k else None,
                    learning_rate=lr,
                    test_accuracy=accuracy,
                )
            )
        if r % ROUNDS_PER_PHASE == 0:
            print(f"  seed {seed}  {r}/{len(SCHEDULE)} rounds", flush=True)
    return rows


def verify_rows(rows, seed, cfg):
    frame = pd.DataFrame(rows)
    expected = {(m, r) for m in METHODS for r in range(1, len(SCHEDULE) + 1)}
    if (
        len(rows) != len(expected)
        or set(zip(frame.method, frame["round"])) != expected
        or not frame.seed.eq(seed).all()
        or not frame.test_accuracy.between(0, 1).all()
        or not frame.groupby("round").active_clients.nunique().eq(1).all()
    ):
        raise ValueError(f"Invalid result rows for {seed}")
    for row in rows:
        r, k = row["round"], row["active_clients"]
        if (
            row["p"] != SCHEDULE[r - 1]
            or row["phase"] != 1 + (r - 1) // ROUNDS_PER_PHASE
            or type(k) is not int
            or not 0 <= k <= CLIENTS
        ):
            raise ValueError(f"Unexpected participation at seed {seed}, round {r}")
        if k:
            if not (0 < row["gain"] <= 1 and math.isclose(row["noise_std"], noise_sd(k, cfg))):
                raise ValueError(f"Unexpected gain or noise at seed {seed}, round {r}")
        elif row["gain"] is not None or row["noise_std"] is not None:
            raise ValueError("Empty round has an observation.")


def summarize(rows):
    frame = pd.DataFrame(rows)
    by_seed, phases = [], []
    for (method, seed), out in frame.groupby(["method", "seed"], sort=False):
        final = out.loc[out["round"] > len(SCHEDULE) - 10, "test_accuracy"].mean()
        sparse = out.loc[out.phase == 2, "test_accuracy"].mean()
        by_seed.append(
            dict(
                method=method,
                seed=seed,
                final_accuracy=final,
                sparse_accuracy=sparse,
                mean_gain=out.gain.mean(),
            )
        )
        for phase, part in out.groupby("phase"):
            phases.append(
                dict(
                    method=method,
                    seed=seed,
                    phase=phase,
                    p=part.p.iloc[0],
                    mean_test_accuracy=part.test_accuracy.mean(),
                    mean_gain=part.gain.mean(),
                    mean_active_clients=part.active_clients.mean(),
                    empty_rounds=int(part.active_clients.eq(0).sum()),
                )
            )
    by_seed = pd.DataFrame(by_seed)
    summary = by_seed.groupby("method", sort=False, as_index=False).agg(
        seeds=("seed", "size"),
        mean_final_accuracy=("final_accuracy", "mean"),
        std_final_accuracy=("final_accuracy", "std"),
        mean_sparse_accuracy=("sparse_accuracy", "mean"),
        std_sparse_accuracy=("sparse_accuracy", "std"),
        mean_gain=("mean_gain", "mean"),
    )
    phase_seeds = pd.DataFrame(phases)
    phases = frame.groupby(["phase", "p", "method"], sort=False, as_index=False).agg(
        mean_test_accuracy=("test_accuracy", "mean"),
        mean_gain=("gain", "mean"),
        mean_active_clients=("active_clients", "mean"),
        updates=("gain", "count"),
    )
    return dict(
        final_summary=summary,
        summary_by_seed=by_seed,
        phase_summary=phases,
        phase_by_seed=phase_seeds,
        rounds=frame,
    )


def export(folder, rows, report, settings):
    sheets = summarize(rows)
    sheets.update(
        accounting=pd.DataFrame([{k: v for k, v in report.items() if not k.startswith("per_")}]),
        rdp_by_order=pd.DataFrame(report["per_order"]),
        rdp_by_phase=pd.DataFrame(report["per_phase"]),
        config=pd.DataFrame(
            [(k, json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in settings.items()],
            columns=["parameter", "value"],
        ),
    )
    print(sheets["final_summary"].to_string(index=False))
    write_workbook(folder / "summary.xlsx", sheets)


def check_config(folder, data, report):
    config = {
        "sources": {
            Path(path).name: digest(path)
            for path in (__file__, common.__file__, public.__file__, accountant.__file__)
        },
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "device": str(common.DEVICE),
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "data": {
            key: hashlib.sha256(tensor.contiguous().numpy()).hexdigest()
            for key, tensor in data.items() if key.startswith(("x_", "y_"))
        },
        "sigma": report["sigma"],
    }
    path = folder / "config.json"
    if path.exists():
        if read_json(path) != config:
            raise RuntimeError("Run settings or source changed. Choose a fresh --output-dir.")
    elif any(p.name != "accounting.json" for p in folder.iterdir()):
        raise RuntimeError("Missing config.json. Choose a fresh --output-dir.")
    else:
        write_json(path, config)


def run(folder, data, calibration, report):
    folder.mkdir(parents=True, exist_ok=True)
    check_config(folder, data, report)
    config_id = digest(folder / "config.json")
    cached = folder / "settings.json"
    if cached.exists() and not (folder / "public" / "public_epoch3.pt").is_file():
        raise RuntimeError("Public checkpoint missing. Choose a fresh --output-dir.")
    if not cached.exists() and any(folder.glob("seed_*.json")):
        raise RuntimeError("Missing calibration settings. Choose a fresh --output-dir.")

    checkpoint = get_backbone(data, folder / "public")
    model_id = digest(checkpoint)
    features = None
    if cached.is_file():
        settings = read_cached(cached, config_id)
        if (
            settings["checkpoint_sha256"] != model_id
            or settings["pilot"]["sigma"] != report["sigma"]
        ):
            raise ValueError("The public checkpoint or multiplier has changed.")
        cfg = Settings(**settings["pilot"])
    else:
        print("Extracting frozen features and calibrating on public data...", flush=True)
        features = extract(checkpoint, data, calibration)
        cfg = public_settings(features["pilot"], data["y_val"][calibration], report["sigma"])
        settings = dict(
            backbone="Experiment 2 public split, epoch 3",
            checkpoint_sha256=model_id,
            public_train=3000,
            public_calibration=3000,
            classifier_parameters=DIM,
            init="zero",
            batch_size=BATCH,
            local_steps=1,
            dirichlet_alpha=ALPHA,
            run_ids=list(SEEDS),
            partition_seeds=[s + 100 for s in SEEDS],
            clients=CLIENTS,
            phases=list(PHASES),
            rounds_per_phase=ROUNDS_PER_PHASE,
            pilot_clients=PILOT_CLIENTS,
            clip_quantile=CLIP_QUANTILE,
            pilot=vars(cfg),
            ema_gain=EMA_GAIN,
            gain_bounds=[MIN_GAIN, MAX_GAIN],
            floor=FLOOR,
            process=PROCESS,
            innovation=INNOVATION,
            schedule="cosine from public learning rate to 10%",
            pairing="shared check-ins, client samples and Gaussian draws across methods",
            budget_scope=report["scope"],
        )
        write_cached(cached, config_id, settings)
    write_json(folder / "accounting.json", report)
    print("Public pilot:", cfg, flush=True)
    settings_id = digest(cached)
    all_rows = []
    for seed in SEEDS:
        path = folder / f"seed_{seed}.json"
        if path.exists():
            rows = read_cached(path, settings_id)
            print("Reusing", path.name)
        else:
            if features is None:
                features = extract(checkpoint, data, calibration)
            rows = train_seed(seed, features, data["y_train"], data["y_test"], cfg)
        verify_rows(rows, seed, cfg)
        if not path.exists():
            write_cached(path, settings_id, rows)
        all_rows.extend(rows)
    export(folder, all_rows, report, settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check", action="store_true", help="Verify MNIST splits and budget without training"
    )
    mode.add_argument(
        "--account-only", action="store_true", help="Save the privacy calculation without MNIST"
    )
    parser.add_argument("--data-dir", type=Path, default=common.DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=common.RESULT_DIR)
    args = parser.parse_args()
    folder = args.output_dir.resolve() / "exp4_budget" / "mnist"
    result = budget()
    print(
        f"One trajectory: sigma={result['sigma']:.5f}, order={result['best_order']}, "
        f"epsilon <= {result['epsilon_bound']:.9f}, delta={DELTA:g}"
    )
    if args.account_only:
        folder.mkdir(parents=True, exist_ok=True)
        dest = folder / "accounting.json"
        if dest.exists() and read_json(dest) != result:
            raise RuntimeError("Different accounting results exist. Choose a fresh --output-dir.")
        write_json(dest, result)
        print("Saved", dest)
        return

    data, calibration = load_mnist(args.data_dir)
    print("MNIST: 3,000 public training / 3,000 calibration / 54,000 client / 10,000 test")
    if args.check:
        for seed in SEEDS:
            parts = partitions(data["y_train"], CLIENTS, 20, seed + 100)
            if len(parts) != CLIENTS or sum(map(len, parts)) != 54000:
                raise ValueError("Incomplete client partition.")
        partitions(data["y_val"][calibration], PILOT_CLIENTS, 1, 7788)
        print("Input and budget checks passed. No training.")
        return
    run(folder, data, calibration, result)


if __name__ == "__main__":
    main()
