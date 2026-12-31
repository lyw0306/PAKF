# Participation-Aware Kalman Filtering (PAKF)

PyTorch experiments for *From Privacy Amplification to State Estimation:
Participation-Aware Kalman Filtering for Differentially Private Federated Learning*.

Two rounds with the same participation probability can have quite different
numbers of clients. PAKF uses the realized count to decide how much weight
to give the incoming aggregate. The gain calculation is in [pakf.py](pakf.py).
To see what changes when the server uses the average count instead, run
Experiment 4 and compare PAKF with PAKF-AvgK.

## Setup

We tested all experiment scripts on an NVIDIA GPU with Python 3.12,
PyTorch 2.9.0, torchvision 0.24.0 and CUDA 12.8. Install matching PyTorch
and torchvision builds for your GPU first. The scripts use CUDA when available.

For CPU-only checks, start with MNIST. On our Windows setup, the CIFAR-10
CPU run sometimes stopped inside a PyTorch convolution or backward pass.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

The tests need no data. To download the datasets, run these commands from
the repository root. You can omit the dataset you do not plan to use.

```bash
python -c "from torchvision.datasets import MNIST; MNIST('data', train=True, download=True); MNIST('data', train=False, download=True)"
python -c "from torchvision.datasets import CIFAR10; CIFAR10('data', download=True)"
```

If you already have the data, pass `--data-dir` the directory containing
`MNIST/raw/` or `cifar-10-batches-py/`. The MNIST reader also accepts raw
or gzipped IDX files directly under that directory.

## Run an experiment

Start with a short run to check the data loader, training loop and Excel export.

```bash
python exp4_time_varying.py --dataset mnist --quick
```

This runs four rounds with four clients and one seed. Look for the
`phase_summary` sheet in
`results/quick/exp4_time_varying/mnist/exp4_mnist_temporal_filtering.xlsx`.
For the paper settings, omit `--quick`.
Each command accepts either `--dataset mnist` or `--dataset cifar10`.

| Experiment | Command | Paper |
| --- | --- | --- |
| Filtering at nominal noise 1 | `python exp1_filtering.py --dataset mnist --sigma 1` | Fig. 2, Table II |
| Filtering at nominal noise 4 | `python exp1_filtering.py --dataset mnist --sigma 4` | Table II |
| Participation sweep | `python exp2_participation.py --dataset cifar10` | Fig. 3(a,b) |
| Observation error at fixed checkpoints | `python exp2_decomposition.py --dataset cifar10` | Fig. 3(c,d) |
| Federated optimizers | `python exp3_optimizers.py --dataset cifar10` | Fig. 4, Table III |
| Time-varying participation | `python exp4_time_varying.py --dataset cifar10` | Fig. 5, Table IV |

Experiment 3 runs both CIFAR-10 settings. The challenging setting uses a
Dirichlet concentration of 0.1 and a nominal noise multiplier of 4. MNIST
uses the default setting only.

Results go to `results/<experiment>/<dataset>/`. Use `--output-dir` to
change the root. Rerunning the same command reuses completed seeds. The
decomposition script saves checkpoints and batches separately. If you change
the training code, settings or data, use a fresh output directory.

## Reading the results

For a concrete comparison, open `phase_summary` after a full CIFAR-10 run of
Experiment 4. In the second phase, participation falls to 0.1. In the paper,
PAKF reduces its mean gain to 0.48, while PAKF-AvgK raises its gain to 0.75.
Their MSE ratios in that phase are 0.30 and 0.61, respectively.

Full training runs use 100 clients, seeds 2026–2028 and 300 rounds on
MNIST or 500 on CIFAR-10. Within a run, methods share the initialization,
client partition, participation draws, local sampling seeds and Gaussian
noise. CUDA kernels can give slightly different results across runs.

- **Accuracy.** We average the last ten rounds of each seed, then report
  the mean and sample standard deviation across seeds. Accuracy is a
  fraction unless the column ends in `_pct`. In Experiment 3,
  `rounds_to_target` is the first recorded round at which the mean curve
  reaches the target.
- **MSE ratio (MR).** For each seed and round, we divide a method's MSE
  by the MSE of DP-FedAvg. We then take the geometric mean of the ratios.
  See `mr_by_seed`, `final_summary.mr_2nd_half` in Experiment 1 and
  `phase_summary.mr` in Experiment 4. The separate
  `relative_estimation_error` field uses each method's own reference
  gradient energy as the denominator. The
  `error_reduction_vs_DP_FedAvg_pct` column also uses this normalization.
- **Observation error.** In Experiment 2, compare `V0_rel_mean` with
  `V0_rel_pred` in `summary_rel`. The prediction uses independent
  measurements from all clients. Columns ending in `_fit` are diagnostics.

## Noise and participation

These experiments compare utility at prescribed noise levels. Given a
positive count $K_t$, clipping radius $C$ and model dimension $d$, the
per-coordinate noise standard deviation is
$\sigma_{\mathrm{nom}} C/(K_t\sqrt{d})$. Experiment 2 sets
$\sigma_{\mathrm{nom}}=p/0.3$. Experiment 4 keeps it at 4 as participation
follows the sequence 0.5, 0.1, 0.4, 0.2 in four equal phases.

The scripts simulate aggregation locally. They do not implement secure
aggregation or certify a client-level privacy budget. In the original
workbook format, `epsilon` identifies the random stream and `delta` is
metadata. Use `round_diagnostics.noise_multiplier` for the actual nominal
multiplier.

The training simulator selects one random client if a draw is empty.
No empty draws occurred under the full training schedules and seeds above.
The checkpoint experiment resamples until the count is positive, as required
by the conditional moments in the analysis.

## License

The code is released under the [MIT License](LICENSE).
