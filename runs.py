"""Run paired comparisons and save each completed seed before starting the next."""

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import pakf
import pakf_exp_common as common


@dataclass(frozen=True)
class Scenario:
    name: str
    sigma_nom: float
    stream_id: int  # Fixed across the participation sweep.
    probabilities: tuple[float, ...] = ()
    alpha: float | None = None

    def schedule(self, cfg):
        phases = self.probabilities or (cfg["participation_probability"],)
        rounds = cfg["num_rounds"]
        if rounds % len(phases):
            raise ValueError("Each phase must have the same number of rounds.")
        return np.repeat(phases, rounds // len(phases))


def training_config(args):
    common.configure_determinism(args.deterministic)
    cfg = common.base_config(args.dataset)
    cfg["deterministic"] = args.deterministic
    if args.quick:
        cfg.update(
            quick_mode=True,
            num_clients=4,
            min_client_samples=1,
            num_rounds=4,
            seed_list=[2026],
            local_steps=1,
            batch_size=16,
            pilot_num_clients=4,
            reference_subset_size=64,
            reference_interval=1,
            test_interval=1,
            warmup_rounds=1,
        )
    return cfg


def prepare_data(args, cfg):
    data = common.load_data(args.dataset, cfg, args.data_dir)
    if args.quick:
        for split, size in [("train", 256), ("test", 64)]:
            for field in ("x", "y"):
                key = f"{field}_{split}"
                data[key] = data[key][:size]
        data["ref_idx"] = torch.arange(cfg["reference_subset_size"])
    return data


def pilot(dataset, cfg, data, output):
    partitions = {
        seed: common.dirichlet_partition(data["y_train"], cfg, seed + 100)
        for seed in cfg["seed_list"]
    }
    path = output / f"pilot_alpha_{cfg['dirichlet_alpha']}.json"
    if path.exists():
        return partitions, json.loads(path.read_text(encoding="utf-8"))["pilot_var"]
    first = cfg["seed_list"][0]
    common.set_seed(first)
    variance = common.estimate_signal(
        dataset, common.build_model(dataset), data, partitions[first], cfg
    )
    path.write_text(json.dumps({"seed": first, "pilot_var": variance}), encoding="utf-8")
    return partitions, variance


def check_config(output, args, cfg, methods, scenarios, compute_mse):
    sources = [Path(file) for file in (__file__, common.__file__, pakf.__file__)]
    settings = {
        "cfg": cfg,
        "dataset": args.dataset,
        "device": str(common.DEVICE),
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if common.DEVICE.type == "cuda" else None,
        "numpy_version": np.__version__,
        "data_dir": str(args.data_dir.resolve()),
        "methods": methods,
        "noise_mode": "dimension_normalized_utility_proxy",
        "scenarios": [asdict(s) for s in scenarios],
        "compute_mse": compute_mse,
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
    }
    path = output / "config.json"
    content = json.dumps(settings, indent=2)
    if any(output.glob("seed_*.json")) or any(output.glob("pilot_*.json")):
        if not path.is_file():
            raise ValueError(f"Missing {path}. Choose a new --output-dir.")
        if json.loads(path.read_text(encoding="utf-8")) != json.loads(content):
            raise ValueError(f"Settings changed in {output}. Choose a new --output-dir.")
    else:
        path.write_text(content, encoding="utf-8")


def run_experiment(args, output, cfg, methods, scenarios, *, compute_mse=True):
    """Share one pilot and one partition per seed across matched settings."""
    if not args.data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory {args.data_dir} not found. Set --data-dir.")
    check_config(output, args, cfg, methods, scenarios, compute_mse)
    print(f"{cfg['dataset']} on {common.DEVICE} | {output}", flush=True)
    records = {key: [] for key in ("summary", "accuracy", "mse", "gain", "round")}
    data = None
    pilots = {}
    for i, scenario in enumerate(scenarios):
        alpha = cfg["dirichlet_alpha"] if scenario.alpha is None else scenario.alpha
        current = dict(cfg, dirichlet_alpha=alpha)
        schedule = scenario.schedule(cfg)
        for seed in cfg["seed_list"]:
            path = output / f"seed_{seed}_setting_{i + 1}.json"
            if path.exists():
                result = json.loads(path.read_text(encoding="utf-8"))
                expected = {(scenario.name, method, seed) for method in methods}
                found = {(row["scenario"], row["method"], row["seed"]) for row in result["summary"]}
                if found != expected or len(result["round"]) != len(methods) * len(schedule):
                    raise ValueError(f"Incomplete or mismatched results in {path}")
                print(f"Reusing {path.name}")
            else:
                if data is None:
                    data = prepare_data(args, cfg)
                if alpha not in pilots:
                    pilots[alpha] = pilot(args.dataset, current, data, output)
                partitions, variance = pilots[alpha]
                result = common.run_federated_once(
                    args.dataset,
                    current,
                    data,
                    partitions[seed],
                    methods,
                    seed,
                    scenario.stream_id,
                    schedule,
                    scenario.sigma_nom,
                    variance,
                    scenario.name,
                    compute_mse=compute_mse,
                )
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(result), encoding="utf-8")
                tmp.replace(path)
            for key in records:
                records[key].extend(result[key])
    return {key: pd.DataFrame(rows) for key, rows in records.items()}


def write_workbook(path, sheets):
    tmp = path.with_suffix(".tmp.xlsx")
    with pd.ExcelWriter(tmp, engine="openpyxl") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name, index=False)
    tmp.replace(path)
    print(f"Saved {path}")
