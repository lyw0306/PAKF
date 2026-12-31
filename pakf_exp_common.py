"""Models, client updates and the paired federated training loop."""

from __future__ import annotations

import argparse
import gzip
import math
import os
import random
import struct
import time
from collections import OrderedDict
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

from pakf import ADAPTIVE_FILTERS, filter_gain, noise_std

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULT_DIR = ROOT / "results"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.fp32_precision = "tf32"
    torch.backends.cudnn.conv.fp32_precision = "tf32"


def configure_determinism(enabled: bool) -> None:
    """Opt in before the first CUDA operation. Keep the paper defaults otherwise."""
    if enabled:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def experiment_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--dataset", choices=("mnist", "cifar10"), required=True)
    parser.add_argument(
        "--data-dir", type=Path, default=DATA_DIR, help="Root of the local datasets"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=RESULT_DIR, help="Root for experiment outputs"
    )
    parser.add_argument("--quick", action="store_true", help="Run a small check on real data")
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Require deterministic PyTorch operations and disable cuDNN benchmarking",
    )
    return parser


def output_dir(args, experiment):
    root = args.output_dir.resolve()
    if args.quick:
        root = root / "quick"
    path = root / experiment / args.dataset
    path.mkdir(parents=True, exist_ok=True)
    return path


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        groups = max(1, min(32, out_channels // 8))
        while out_channels % groups != 0:
            groups -= 1
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(groups, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(groups, out_channels)
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.GroupNorm(groups, out_channels),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.skip(x)
        x = F.relu(self.gn1(self.conv1(x)), inplace=True)
        x = self.gn2(self.conv2(x))
        return F.relu(x + identity, inplace=True)


class MNISTResidualCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1, bias=False),
            nn.GroupNorm(4, 32),
            nn.ReLU(inplace=True),
        )
        self.stage1 = nn.Sequential(
            ResidualBlock(32, 32),
            ResidualBlock(32, 32),
        )
        self.stage2 = nn.Sequential(
            ResidualBlock(32, 64, 2),
            ResidualBlock(64, 64),
        )
        self.stage3 = nn.Sequential(
            ResidualBlock(64, 128, 2),
            ResidualBlock(128, 128),
        )
        self.dropout = nn.Dropout(0.10)
        self.fc = nn.Linear(128, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.fc(self.dropout(x))


class CIFARResNet(nn.Module):
    """Narrow ResNet-34-style model: blocks [3,4,6,3], GroupNorm only."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False),
            nn.GroupNorm(4, 32),
            nn.ReLU(inplace=True),
        )
        self.stage1 = self._make_stage(32, 32, blocks=3, stride=1)
        self.stage2 = self._make_stage(32, 64, blocks=4, stride=2)
        self.stage3 = self._make_stage(64, 128, blocks=6, stride=2)
        self.stage4 = self._make_stage(128, 256, blocks=3, stride=2)
        self.dropout = nn.Dropout(0.20)
        self.fc = nn.Linear(256, 10)

    @staticmethod
    def _make_stage(in_channels: int, out_channels: int, blocks: int, stride: int) -> nn.Sequential:
        layers = [ResidualBlock(in_channels, out_channels, stride)]
        layers.extend(ResidualBlock(out_channels, out_channels) for _ in range(blocks - 1))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.fc(self.dropout(x))


def build_model(dataset_name: str) -> nn.Module:
    name = dataset_name.lower()
    if name == "mnist":
        return MNISTResidualCNN().to(DEVICE)
    if name in {"cifar10", "cifar-10"}:
        return CIFARResNet().to(DEVICE)
    raise ValueError(f"Unsupported dataset: {dataset_name}")


def base_config(dataset_name: str) -> dict:
    if dataset_name.lower() not in {"mnist", "cifar10", "cifar-10"}:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    is_mnist = dataset_name.lower() == "mnist"
    return {
        "dataset": "MNIST" if is_mnist else "CIFAR-10",
        "quick_mode": False,
        "num_clients": 100,
        "participation_probability": 0.30,
        "dirichlet_alpha": 0.50,
        "min_client_samples": 20 if is_mnist else 15,
        "num_rounds": 300 if is_mnist else 500,
        "seed_list": [2026, 2027, 2028],
        "validation_fraction": 0.10,
        "batch_size": 64,
        "local_steps": 5 if is_mnist else 12,
        "local_learning_rate": 0.030 if is_mnist else 0.080,
        "local_momentum": 0.90,
        "weight_decay": 1e-4 if is_mnist else 5e-4,
        "server_learning_rate": 1.00,
        "warmup_rounds": 10 if is_mnist else 20,
        "warmup_start_factor": 0.20,
        "min_learning_rate_factor": 0.10,
        "label_smoothing": 0.05 if is_mnist else 0.10,
        "ema_gain": 0.30,
        "pilot_num_clients": 40,
        "clipping_threshold": 6.0 if is_mnist else 35.0,
        "test_interval": 5 if is_mnist else 20,
        "reference_interval": 20 if is_mnist else 50,
        "reference_subset_size": 5000,
        "reference_batch_size": 256 if is_mnist else 200,
        "test_batch_size": 512 if is_mnist else 500,
        "final_average_rounds": 10,
        "use_augmentation": not is_mnist,
        "crop_padding": 4,
        "pakf_process_factor": 0.040,
        "pakf_innovation_factor": 0.40,
        "pakf_kappa_min": 0.08,
        "pakf_kappa_max": 0.92,
        "pakf_eps": 1e-14,
        "R_stochastic_factor": 1.0,
        "R_heterogeneity_factor": 1.0,
        "R_dp_factor": 1.0,
        "R_clipping_factor": 0.04,
        "disk_process_factor": 0.015,
        "disk_innovation_factor": 0.025,
        "disk_kappa_min": 0.08,
        "disk_kappa_max": 0.85,
        "prox_mu": 0.010 if is_mnist else 0.002,
        "adam_beta1": 0.9,
        "adam_beta2": 0.99,
        "adam_tau": 1e-3,
        "adam_server_lr": 0.010 if is_mnist else 0.005,
    }


def _read_idx_images(path: Path) -> torch.Tensor:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"Invalid IDX image file: {path}")
        raw = np.frombuffer(f.read(), dtype=np.uint8)
    return torch.from_numpy(raw.copy()).reshape(n, 1, rows, cols)


def _read_idx_labels(path: Path) -> torch.Tensor:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"Invalid IDX label file: {path}")
        raw = np.frombuffer(f.read(), dtype=np.uint8)
    if raw.size != n:
        raise ValueError(f"Label count mismatch: {path}")
    return torch.from_numpy(raw.copy()).long()


def _locate_idx(filename: str, root: Path) -> Path:
    candidates = [
        root / filename,
        root / f"{filename}.gz",
        root / "MNIST" / filename,
        root / "MNIST" / f"{filename}.gz",
        root / "MNIST" / "raw" / filename,
        root / "MNIST" / "raw" / f"{filename}.gz",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Cannot find MNIST file {filename} under {root}")


def load_data(dataset_name: str, cfg: dict, root: Path = DATA_DIR) -> dict:
    set_seed(1001)
    if dataset_name.lower() == "mnist":
        try:
            train_ds = datasets.MNIST(root=str(root), train=True, download=False)
            test_ds = datasets.MNIST(root=str(root), train=False, download=False)
            x_all = train_ds.data.unsqueeze(1).contiguous()
            y_all = train_ds.targets.long()
            x_test = test_ds.data.unsqueeze(1).contiguous()
            y_test = test_ds.targets.long()
        except (RuntimeError, FileNotFoundError):
            x_all = _read_idx_images(_locate_idx("train-images-idx3-ubyte", root))
            y_all = _read_idx_labels(_locate_idx("train-labels-idx1-ubyte", root))
            x_test = _read_idx_images(_locate_idx("t10k-images-idx3-ubyte", root))
            y_test = _read_idx_labels(_locate_idx("t10k-labels-idx1-ubyte", root))
    else:
        try:
            train_ds = datasets.CIFAR10(root=str(root), train=True, download=False)
            test_ds = datasets.CIFAR10(root=str(root), train=False, download=False)
        except (RuntimeError, FileNotFoundError) as exc:
            raise RuntimeError(
                f"CIFAR-10 missing or incomplete. Expected {root / 'cifar-10-batches-py'}"
            ) from exc
        x_all = torch.from_numpy(np.asarray(train_ds.data).copy()).permute(0, 3, 1, 2).contiguous()
        y_all = torch.tensor(train_ds.targets, dtype=torch.long)
        x_test = torch.from_numpy(np.asarray(test_ds.data).copy()).permute(0, 3, 1, 2).contiguous()
        y_test = torch.tensor(test_ds.targets, dtype=torch.long)

    rng = np.random.default_rng(1001)
    order = rng.permutation(len(y_all))
    n_val = int(round(cfg["validation_fraction"] * len(order)))
    val_idx, train_idx = order[:n_val], order[n_val:]
    x_train, y_train = x_all[train_idx], y_all[train_idx]
    ref_n = min(cfg["reference_subset_size"], len(y_train))
    ref_idx = torch.as_tensor(rng.choice(len(y_train), ref_n, replace=False), dtype=torch.long)
    return {
        "x_train": x_train,
        "y_train": y_train,
        "x_val": x_all[val_idx],
        "y_val": y_all[val_idx],
        "x_test": x_test,
        "y_test": y_test,
        "ref_idx": ref_idx,
    }


def normalize_batch(dataset_name: str, x: torch.Tensor) -> torch.Tensor:
    x = x.to(DEVICE, non_blocking=True).float().div_(255.0)
    if dataset_name.lower() == "mnist":
        return (x - 0.1307) / 0.3081
    mean = torch.tensor([0.4914, 0.4822, 0.4465], device=DEVICE).view(1, 3, 1, 1)
    std = torch.tensor([0.2470, 0.2435, 0.2616], device=DEVICE).view(1, 3, 1, 1)
    return (x - mean) / std


def augment_cifar(x: torch.Tensor, rng: np.random.Generator, padding: int) -> torch.Tensor:
    padded = F.pad(x, (padding, padding, padding, padding))
    out = torch.empty_like(x)
    for i in range(x.shape[0]):
        row = int(rng.integers(0, 2 * padding + 1))
        col = int(rng.integers(0, 2 * padding + 1))
        crop = padded[i, :, row : row + 32, col : col + 32]
        if rng.random() < 0.5:
            crop = torch.flip(crop, dims=[2])
        out[i] = crop
    return out


def dirichlet_partition(labels: torch.Tensor, cfg: dict, seed: int) -> list[np.ndarray]:
    labels_np = labels.cpu().numpy()
    rng = np.random.default_rng(seed)
    n_clients = cfg["num_clients"]
    alpha = cfg["dirichlet_alpha"]
    min_size = cfg["min_client_samples"]
    for _ in range(3000):
        parts = [[] for _ in range(n_clients)]
        for cls in range(10):
            ids = np.where(labels_np == cls)[0]
            rng.shuffle(ids)
            proportions = rng.dirichlet(np.full(n_clients, alpha))
            cuts = (np.cumsum(proportions) * len(ids)).astype(int)[:-1]
            for cid, split in enumerate(np.split(ids, cuts)):
                parts[cid].extend(split.tolist())
        if min(map(len, parts)) >= min_size:
            for values in parts:
                rng.shuffle(values)
            return [np.asarray(values, dtype=np.int64) for values in parts]
    raise RuntimeError("Dirichlet partition failed; increase alpha or reduce min_client_samples.")


def clone_params(model: nn.Module) -> OrderedDict:
    return OrderedDict((name, p.detach().clone()) for name, p in model.named_parameters())


def load_params(model: nn.Module, state: Mapping[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.copy_(state[name])


def zeros_like_params(model: nn.Module) -> OrderedDict:
    return OrderedDict((name, torch.zeros_like(p)) for name, p in model.named_parameters())


def random_like_params(model: nn.Module, generator: torch.Generator) -> OrderedDict:
    return OrderedDict(
        (name, torch.randn(p.shape, device=p.device, dtype=p.dtype, generator=generator))
        for name, p in model.named_parameters()
    )


def add_scaled(
    a: Mapping[str, torch.Tensor], b: Mapping[str, torch.Tensor], scale: float
) -> OrderedDict:
    return OrderedDict((key, a[key] + scale * b[key]) for key in a)


def scale_state(a: Mapping[str, torch.Tensor], scale: float) -> OrderedDict:
    return OrderedDict((key, scale * value) for key, value in a.items())


def convex_combine(
    old: Mapping[str, torch.Tensor], obs: Mapping[str, torch.Tensor], gain: float
) -> OrderedDict:
    return OrderedDict((key, (1.0 - gain) * old[key] + gain * obs[key]) for key in old)


def state_sqrt_div(
    a: Mapping[str, torch.Tensor], b: Mapping[str, torch.Tensor], eps: float
) -> OrderedDict:
    return OrderedDict((key, a[key] / (torch.sqrt(b[key]) + eps)) for key in a)


def state_l2_norm(state: Mapping[str, torch.Tensor]) -> float:
    total = torch.zeros((), device=DEVICE)
    for value in state.values():
        total += torch.sum(value.float() ** 2)
    return float(torch.sqrt(total).item())


def state_mse(
    a: Mapping[str, torch.Tensor], b: Mapping[str, torch.Tensor], parameter_dim: int
) -> float:
    total = torch.zeros((), device=DEVICE)
    for key in a:
        total += torch.sum((a[key].float() - b[key].float()) ** 2)
    return float((total / max(parameter_dim, 1)).item())


def estimation_error_metrics(estimate, reference, parameter_dim):
    """MSE per parameter at the current pre-update model."""
    mse = state_mse(estimate, reference, parameter_dim)
    reference_sq_norm = sum(
        float(torch.sum(v.detach().double() ** 2).item()) for v in reference.values()
    )
    return {
        "estimation_mse": mse,
        "reference_sq_norm": reference_sq_norm,
        "reference_parameter_dim": int(parameter_dim),
    }


def state_mean_square(a: Mapping[str, torch.Tensor], parameter_dim: int) -> float:
    total = torch.zeros((), device=DEVICE)
    for value in a.values():
        total += torch.sum(value.float() ** 2)
    return float((total / max(parameter_dim, 1)).item())


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def scheduled_lr(cfg: dict, round_id: int) -> float:
    base = cfg["local_learning_rate"]
    warmup = int(cfg.get("warmup_rounds", 0))
    if warmup > 0 and round_id <= warmup:
        start = cfg.get("warmup_start_factor", 0.2)
        frac = round_id / warmup
        return base * (start + (1.0 - start) * frac)
    remaining = max(cfg["num_rounds"] - warmup, 1)
    progress = max(round_id - warmup - 1, 0) / max(remaining - 1, 1)
    min_factor = cfg["min_learning_rate_factor"]
    factor = min_factor + 0.5 * (1.0 - min_factor) * (1.0 + math.cos(math.pi * progress))
    return base * factor


def sample_batch(
    dataset_name: str, data: dict, client_ids: np.ndarray, rng: np.random.Generator, cfg: dict
) -> tuple[torch.Tensor, torch.Tensor]:
    positions = rng.integers(0, len(client_ids), size=cfg["batch_size"])
    ids = torch.as_tensor(client_ids[positions], dtype=torch.long)
    x = normalize_batch(dataset_name, data["x_train"][ids])
    if dataset_name.lower() != "mnist" and cfg.get("use_augmentation", True):
        x = augment_cifar(x, rng, cfg["crop_padding"])
    y = data["y_train"][ids].to(DEVICE, non_blocking=True)
    return x, y


def local_direction(
    dataset_name: str,
    local_model: nn.Module,
    global_state: OrderedDict,
    data: dict,
    client_ids: np.ndarray,
    local_seed: int,
    local_lr: float,
    cfg: dict,
    prox_mu: float = 0.0,
) -> OrderedDict:
    set_seed(local_seed)
    rng = np.random.default_rng(local_seed)
    load_params(local_model, global_state)
    local_model.train()
    optimizer = torch.optim.SGD(
        local_model.parameters(),
        lr=local_lr,
        momentum=cfg["local_momentum"],
        weight_decay=cfg["weight_decay"],
    )
    for _ in range(cfg["local_steps"]):
        x, y = sample_batch(dataset_name, data, client_ids, rng, cfg)
        optimizer.zero_grad(set_to_none=True)
        logits = local_model(x)
        loss = F.cross_entropy(logits, y, label_smoothing=cfg.get("label_smoothing", 0.0))
        if prox_mu > 0:
            prox = torch.zeros((), device=DEVICE)
            for name, p in local_model.named_parameters():
                prox += torch.sum((p - global_state[name]) ** 2)
            loss = loss + 0.5 * prox_mu * prox
        loss.backward()
        optimizer.step()
    denom = max(local_lr * cfg["local_steps"], 1e-12)
    direction = OrderedDict()
    with torch.no_grad():
        for name, p_local in local_model.named_parameters():
            direction[name] = (global_state[name] - p_local.detach()) / denom
    return direction


def clip_direction(direction: OrderedDict, threshold: float):
    norm = state_l2_norm(direction)
    if norm <= threshold:
        return direction, False, norm
    return scale_state(direction, threshold / max(norm, 1e-12)), True, norm


def aggregate_directions(
    dataset_name: str,
    model: nn.Module,
    data: dict,
    partitions: Sequence[np.ndarray],
    active_clients: np.ndarray,
    round_id: int,
    base_seed: int,
    local_lr: float,
    cfg: dict,
    prox_mu: float = 0.0,
):
    global_state = clone_params(model)
    accumulator = zeros_like_params(model)
    local_model = build_model(dataset_name)
    clipped = 0
    norms = []
    for cid in active_clients:
        local_seed = base_seed + round_id * 100000 + int(cid) * 97
        direction = local_direction(
            dataset_name,
            local_model,
            global_state,
            data,
            partitions[int(cid)],
            local_seed,
            local_lr,
            cfg,
            prox_mu,
        )
        direction, was_clipped, norm = clip_direction(direction, cfg["clipping_threshold"])
        clipped += int(was_clipped)
        norms.append(norm)
        for key in accumulator:
            accumulator[key].add_(direction[key])
    for key in accumulator:
        accumulator[key].div_(len(active_clients))
    return accumulator, clipped / len(active_clients), float(np.mean(norms))


def estimate_signal(
    dataset_name: str, model: nn.Module, data: dict, partitions: Sequence[np.ndarray], cfg: dict
):
    """Median squared norm per coordinate before clipping, from a fixed client sample."""
    rng = np.random.default_rng(7788)
    client_ids = rng.choice(
        cfg["num_clients"], min(cfg["pilot_num_clients"], cfg["num_clients"]), replace=False
    )
    global_state = clone_params(model)
    local_model = build_model(dataset_name)
    energies = []
    parameter_dim = count_parameters(model)
    for j, cid in enumerate(client_ids):
        direction = local_direction(
            dataset_name,
            local_model,
            global_state,
            data,
            partitions[int(cid)],
            900000 + j,
            cfg["local_learning_rate"],
            cfg,
        )
        energies.append(state_mean_square(direction, parameter_dim))
    return max(float(np.median(energies)), 1e-12)


def apply_direction(
    model: nn.Module, direction: Mapping[str, torch.Tensor], step_size: float
) -> None:
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.add_(direction[name], alpha=-step_size)


@torch.no_grad()
def evaluate_accuracy(dataset_name: str, model: nn.Module, data: dict, cfg: dict) -> float:
    model.eval()
    correct = 0
    total = len(data["y_test"])
    for first in range(0, total, cfg["test_batch_size"]):
        last = min(first + cfg["test_batch_size"], total)
        x = normalize_batch(dataset_name, data["x_test"][first:last])
        y = data["y_test"][first:last].to(DEVICE, non_blocking=True)
        correct += int((model(x).argmax(1) == y).sum().item())
    return correct / total


def reference_gradient(dataset_name: str, model: nn.Module, data: dict, cfg: dict) -> OrderedDict:
    was_training = model.training
    model.eval()
    gradient_sum = zeros_like_params(model)
    ids_all = data["ref_idx"]
    total = len(ids_all)
    for first in range(0, total, cfg["reference_batch_size"]):
        ids = ids_all[first : first + cfg["reference_batch_size"]]
        x = normalize_batch(dataset_name, data["x_train"][ids])
        y = data["y_train"][ids].to(DEVICE, non_blocking=True)
        model.zero_grad(set_to_none=True)
        F.cross_entropy(model(x), y, label_smoothing=cfg.get("label_smoothing", 0.0)).backward()
        weight = len(ids) / total
        for name, p in model.named_parameters():
            gradient_sum[name].add_(p.grad.detach(), alpha=weight)
    model.zero_grad(set_to_none=True)
    model.train(was_training)
    return gradient_sum


def init_models(dataset_name: str, methods: Sequence[str], seed: int):
    set_seed(seed)
    base = build_model(dataset_name)
    initial_state = clone_params(base)
    models = {}
    for method in methods:
        model = build_model(dataset_name)
        load_params(model, initial_state)
        models[method] = model
    return base, models


def run_federated_once(
    dataset_name,
    cfg,
    data,
    partitions,
    methods,
    seed,
    stream_id,
    p_schedule,
    sigma_nom,
    pilot_var,
    scenario,
    compute_mse=True,
):
    """Train the methods on the same check-ins, client batches and noise draws."""
    clipping_threshold = cfg["clipping_threshold"]
    base_model, models = init_models(dataset_name, methods, seed)
    parameter_dim = count_parameters(base_model)
    g_hat = {method: zeros_like_params(base_model) for method in methods}
    filter_p = {method: max(pilot_var, 1e-12) for method in methods}
    previous_innovation = {method: 0.0 for method in methods}
    average_k = cfg["num_clients"] * float(np.mean(p_schedule))

    update_count = 0
    if "DP-FedAdam" in methods:
        adam_m = zeros_like_params(base_model)
        adam_v = zeros_like_params(base_model)

    accuracy_records, mse_records, gain_records, round_records = [], [], [], []
    final_windows = {method: [] for method in methods}

    def record_key(method, round_id):
        return {
            "dataset": cfg["dataset"],
            "scenario": scenario,
            "stream_id": stream_id,
            "method": method,
            "seed": seed,
            "round": round_id,
        }

    for method in methods:
        accuracy_records.append(
            {
                **record_key(method, 0),
                "test_accuracy": evaluate_accuracy(dataset_name, models[method], data, cfg),
            }
        )
        if compute_mse:
            reference = reference_gradient(dataset_name, models[method], data, cfg)
            mse_records.append(
                {
                    **record_key(method, 0),
                    **estimation_error_metrics(g_hat[method], reference, parameter_dim),
                }
            )

    rng_active = np.random.default_rng(seed + int(1000 * stream_id) + 17)
    noise_generator = torch.Generator(device=DEVICE.type)
    noise_generator.manual_seed(seed + int(2000 * stream_id) + 29)
    start_time = time.time()

    for round_id in range(1, cfg["num_rounds"] + 1):
        p_t = float(p_schedule[round_id - 1])
        active = np.where(rng_active.random(cfg["num_clients"]) < p_t)[0]
        active_count = len(active)
        local_lr = scheduled_lr(cfg, round_id)
        if active_count:
            update_count += 1
            common_noise = random_like_params(base_model, noise_generator)
            std = noise_std(sigma_nom, clipping_threshold, active_count, parameter_dim)
        mse_eval_round = (
            active_count > 0
            and compute_mse
            and (round_id % cfg["reference_interval"] == 0 or round_id == cfg["num_rounds"])
        )
        # Each reference belongs to that method's model before the update.
        references_for_mse = (
            {
                method: reference_gradient(dataset_name, models[method], data, cfg)
                for method in methods
            }
            if mse_eval_round
            else {}
        )

        diagnostics_by_method = {}
        for method in methods:
            key = record_key(method, round_id)
            gain_row = {**key, "gain": None, "innovation_mse": None}
            diagnostics = {
                **gain_row,
                "participation_probability": p_t,
                "active_clients": active_count,
                "gain_count": None,
                "noise_multiplier": sigma_nom,
                "noise_std_per_coordinate": None,
                "dp_noise_contribution": None,
                "clipping_threshold": clipping_threshold,
                "clipping_fraction": None,
                "mean_unclipped_direction_norm": None,
                "local_learning_rate": local_lr,
                "server_step_size": 0.0,
                "final_window_accuracy": None,
            }
            gain_records.append(gain_row)
            diagnostics_by_method[method] = diagnostics
            if not active_count:
                # Keep the evaluation schedule, but skip every model and filter update.
                continue

            gain = 1.0
            if method == "DP-FedAdam":
                gain = None
            elif method == "DP-FedAvg-EMA":
                gain = cfg["ema_gain"]
            elif method in ADAPTIVE_FILTERS:
                # ExpK follows the schedule. The shared noise above always uses the realized count.
                mean_k = cfg["num_clients"] * p_t if method == "PAKF-ExpK" else average_k
                diagnostics["gain_count"] = active_count if method == "PAKF" else mean_k
                gain, filter_p[method] = filter_gain(
                    method,
                    filter_p[method],
                    previous_innovation[method],
                    pilot_var,
                    active_count,
                    mean_k,
                    sigma_nom,
                    parameter_dim,
                    cfg,
                )

            prox_mu = cfg["prox_mu"] if method == "DP-FedProx" else 0.0
            observation, clip_fraction, mean_norm = aggregate_directions(
                dataset_name,
                models[method],
                data,
                partitions,
                active,
                round_id,
                seed + int(stream_id * 10000),
                local_lr,
                cfg,
                prox_mu=prox_mu,
            )
            observation = add_scaled(observation, common_noise, std)
            innovation = None
            if method in {"DP-FedAvg", "DP-FedProx"}:
                direction = observation
            elif method == "DP-FedAvg-EMA" or method in ADAPTIVE_FILTERS:
                innovation = state_mse(observation, g_hat[method], parameter_dim)
                previous_innovation[method] = innovation
                g_hat[method] = convex_combine(g_hat[method], observation, gain)
                direction = g_hat[method]
            elif method == "DP-FedAdam":
                beta1, beta2 = cfg["adam_beta1"], cfg["adam_beta2"]
                adam_m = OrderedDict(
                    (key, beta1 * adam_m[key] + (1.0 - beta1) * observation[key])
                    for key in observation
                )
                adam_v = OrderedDict(
                    (key, beta2 * adam_v[key] + (1.0 - beta2) * observation[key] ** 2)
                    for key in observation
                )
                m_hat = scale_state(adam_m, 1.0 / (1.0 - beta1**update_count))
                v_hat = scale_state(adam_v, 1.0 / (1.0 - beta2**update_count))
                direction = state_sqrt_div(m_hat, v_hat, cfg["adam_tau"])
            else:
                raise ValueError(f"Unknown method: {method}")

            if method == "DP-FedAdam":
                server_step = cfg["adam_server_lr"] * (local_lr / cfg["local_learning_rate"])
            else:
                server_step = cfg["server_learning_rate"] * local_lr * cfg["local_steps"]

            if mse_eval_round:
                mse_records.append(
                    {
                        **record_key(method, round_id),
                        **estimation_error_metrics(
                            direction, references_for_mse[method], parameter_dim
                        ),
                    }
                )
            apply_direction(models[method], direction, server_step)

            gain_row.update(gain=gain, innovation_mse=innovation)
            diagnostics.update(
                noise_std_per_coordinate=std,
                dp_noise_contribution=parameter_dim * std**2,
                clipping_fraction=clip_fraction,
                mean_unclipped_direction_norm=mean_norm,
                server_step_size=server_step,
                gain=gain,
                innovation_mse=innovation,
            )

        regular_eval = round_id % cfg["test_interval"] == 0 or round_id == cfg["num_rounds"]
        final_eval = round_id > cfg["num_rounds"] - cfg["final_average_rounds"]
        if regular_eval or final_eval:
            current_accuracy = {
                method: evaluate_accuracy(dataset_name, models[method], data, cfg)
                for method in methods
            }
            for method, accuracy in current_accuracy.items():
                if regular_eval:
                    accuracy_records.append(
                        {**record_key(method, round_id), "test_accuracy": accuracy}
                    )
                if final_eval:
                    final_windows[method].append(accuracy)
                    diagnostics_by_method[method]["final_window_accuracy"] = accuracy
        round_records.extend(diagnostics_by_method.values())

        if round_id == 1 or round_id % 10 == 0 or round_id == cfg["num_rounds"]:
            elapsed = (time.time() - start_time) / 60.0
            print(
                f"[{cfg['dataset']}][{scenario}] seed={seed} "
                f"round={round_id}/{cfg['num_rounds']}, p={p_t:.2f}, "
                f"K={active_count}, elapsed={elapsed:.1f} min",
                flush=True,
            )

    summary_records = []
    for method in methods:
        recorded = [row["test_accuracy"] for row in accuracy_records if row["method"] == method]
        final_values = final_windows[method]
        summary_records.append(
            {
                "dataset": cfg["dataset"],
                "scenario": scenario,
                "stream_id": stream_id,
                "method": method,
                "seed": seed,
                "final_accuracy_last10_rounds": (
                    float(np.mean(final_values)) if final_values else np.nan
                ),
                "best_recorded_accuracy": float(np.max(recorded)),
                "parameter_dim": parameter_dim,
                "clipping_threshold": clipping_threshold,
                "noise_multiplier": sigma_nom,
                "dimension_normalized_noise": True,
            }
        )

    return {
        "summary": summary_records,
        "accuracy": accuracy_records,
        "mse": mse_records,
        "gain": gain_records,
        "round": round_records,
    }
