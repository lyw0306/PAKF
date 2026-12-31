# Participation-Aware Kalman Filtering (PAKF)

PyTorch experiments for *From Privacy Amplification to State Estimation:
Participation-Aware Kalman Filtering for Differentially Private Federated Learning*.

Two rounds with the same participation probability can have quite different
numbers of clients. PAKF uses the realized count to decide how much weight
to give the incoming aggregate. The gain calculation is in [pakf.py](pakf.py).
To see what changes when the server uses the average count instead, run
Experiment 4 and compare PAKF with PAKF-AvgK.

## Setup

Our GPU setup uses Python 3.12, PyTorch 2.9.0, torchvision 0.24.0 and
CUDA 12.8. Install matching PyTorch and torchvision builds for your GPU
first. The scripts use CUDA when available.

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
With this small schedule, no client checks in during rounds 2 and 4.
Those phases have a test accuracy but no gain or MSE ratio.
Omit `--quick` for the paper settings.
Each command accepts either `--dataset mnist` or `--dataset cifar10`.

| Experiment | Command | Paper |
| --- | --- | --- |
| Filtering at nominal noise 1 | `python exp1_filtering.py --dataset mnist --sigma 1` | Fig. 2, Table II |
| Filtering at nominal noise 4 | `python exp1_filtering.py --dataset mnist --sigma 4` | Table II |
| Participation sweep | `python exp2_participation.py --dataset cifar10` | Fig. 3(a,b) |
| Observation error at fixed checkpoints | `python exp2_decomposition.py --dataset cifar10` | Fig. 3(c,d) |
| Federated optimizers | `python exp3_optimizers.py --dataset cifar10` | Fig. 4, Table III |
| Time-varying participation | `python exp4_time_varying.py --dataset cifar10` | Fig. 5, Table IV |

Experiment 3 runs the default setting on both datasets. On CIFAR-10 it
also runs the challenging setting with Dirichlet concentration 0.1 and
nominal noise 4. In Experiment 4, nominal noise stays at 4 and the
participation probabilities are 0.5, 0.1, 0.4 and 0.2 in four equal phases.

Results go to `results/<experiment>/<dataset>/`. The `config` sheet lists
the settings for each case. The accompanying `config.json` records the
software versions and source hashes used to check saved runs. Rerunning a
command reuses completed seeds or, for the decomposition, saved checkpoints
and batches. Choose a fresh `--output-dir` when changing the code, inputs
or settings, including when upgrading from an earlier release.

The default GPU settings use TF32 and cuDNN benchmarking. To request
deterministic PyTorch operations on the same setup, add `--deterministic`.
This disables benchmarking and raises an error if a required operation
has no deterministic implementation. Results can vary across hardware
and software versions.

## Training settings

We hold out 10% of the training data and partition the rest among 100 clients
by label using a Dirichlet distribution with concentration 0.5 by default.
Each client checks in independently with probability 0.3 unless the
experiment varies participation. Within each setting and seed, the methods
share the partition, initial weights, check-ins, local sampling seeds and
Gaussian draws. Tables II and III use separate runs. The split and
reference sample use seed 1001. The client partition uses the run seed
plus 100.

| Setting | MNIST | CIFAR-10 |
| --- | --- | --- |
| Model | Residual CNN, 2 blocks per stage | Narrow ResNet-34 |
| Stage widths | 32, 64, 128 | 32, 64, 128, 256 |
| Dropout | 0.1 | 0.2 |
| Minimum examples per client | 20 | 15 |
| Rounds / local steps | 300 / 5 | 500 / 12 |
| Peak local learning rate / warm-up rounds | 0.03 / 10 | 0.08 / 20 |
| Weight decay / label smoothing | 0.0001 / 0.05 | 0.0005 / 0.10 |
| Clipping radius | 6 | 35 |
| DP-FedProx coefficient | 0.01 | 0.002 |
| DP-FedAdam peak server learning rate | 0.01 | 0.005 |
| Test accuracy interval | 5 | 20 |
| MR interval in Experiments 1 / 4 | 20 / 5 | 50 / 10 |

Both models use group normalization. Clients run SGD with momentum 0.9
and a batch size of 64, sampling with replacement. CIFAR-10 uses random
crops and horizontal flips. Each client divides its model difference by
the current local learning rate times the number of local steps, then
clips the resulting direction. The server averages clients with equal
weights. After linear warm-up, the learning rate follows a cosine schedule
down to 10% of its peak. The server step equals the local learning rate
times the number of local steps, except for DP-FedAdam, which uses the
same schedule with its own peak, betas (0.9, 0.99) and offset 0.001.

### Counts, gains and noise

[The training loop](pakf_exp_common.py) draws the count before calling
[the gain recursion](pakf.py). An empty round leaves the model, filter
and optimizer states unchanged. Scheduled evaluations still take place.
The full training schedules for seeds 2026, 2027 and 2028 had no empty rounds.

For each dataset and partition concentration, an offline pilot uses
40 clients from the first seed's partition, its initial model and the
peak local learning rate. The median squared norm of the unclipped
directions divided by model dimension $d$ gives the initial per-coordinate
variance $P=\widehat P_{-1}$, shared across seeds. Write $I$ for the
last nonempty round's squared innovation divided by $d$, initially zero.

- **PAKF** uses the realized count $K_t$. The prediction variance increases
  by $0.04P+0.4I$. The sampling term is $(1+1/(bQ))P/K_t$, with batch
  size $b$ and local steps $Q$. The gain lies in $[0.08,0.92]$.
- **PAKF-AvgK** uses 30 in both count terms of the gain throughout
  Experiment 4. The actual aggregate and its noise still use $K_t$.
- **DiSK-FL** is our single-aggregate adaptation of DiSK. It uses $pN$,
  increment $0.015P+0.025I$, sampling term $P/(pN)$ and gain range
  $[0.08,0.85]$. It omits the two-point gradient evaluation.
- **DP-FedAvg-EMA** uses a fixed gain of 0.3. **DP-FedAvg** uses the
  incoming aggregate directly.

The gain denominator includes a floor of $0.04P$ and the per-coordinate
noise variance evaluated at the count used by that filter. For $K_t>0$,
the noise added to the mean has standard deviation
$\sigma_{\mathrm{nom}}C/(K_t\sqrt{d})$ per coordinate. Experiment 2 uses
$\sigma_{\mathrm{nom}}=p/0.3$ to keep the leading noise energy fixed.
`stream_id` selects the random stream for check-ins, local sampling and
noise. The participation sweep uses the same stream at every probability.
The nominal multiplier is recorded in `round_diagnostics.noise_multiplier`.

These scripts simulate aggregation locally and compare utility at matched
perturbation levels. They use $\sigma_t=\sigma_{\mathrm{nom}}/\sqrt{d}<1$.
The paper's privacy bound assumes $\sigma_t\geq1$, hidden client identities
and filter settings derived from public data or previously accounted
releases. The training-client pilot and reference gradients are offline
measurements. The simulator does not implement secure aggregation or
compute an end-to-end privacy budget.

## Checking the results

**Tables II and III.** Accuracy is stored as a fraction. For each seed,
average `round_diagnostics.final_window_accuracy` over the last ten
rounds. The result is in `summary_by_seed.final_accuracy_last10_rounds`.
`final_summary` reports the mean and sample standard deviation across
seeds. Multiply both by 100 for the tables. The curves use scheduled
evaluations in `accuracy_by_seed`, with round 0 denoting initialization.
`rounds_to_target` is the first recorded crossing of the mean curve.
The targets in Table III are 98% on MNIST and 60% or 45% on CIFAR-10.

**MSE ratio (MR).** In Experiments 1 and 4 each method has its own reference
gradient at its pre-update model. We use the same 5,000 training examples,
weighted equally, and label-smoothed cross-entropy in evaluation mode,
without augmentation, dropout or weight decay. [metrics.py](metrics.py)
pairs each per-coordinate MSE with DP-FedAvg at the same setting, seed and
round. Round 0 and empty rounds are excluded. `mr_by_seed` contains the
two MSEs and their ratio. `mr_by_round` gives the geometric mean and sample
standard deviation of the natural log ratios across seeds. Experiment 1
reports the geometric mean over the second half in `final_summary.mr_2nd_half`.

**Fig. 3.** The participation sweep trains PAKF at five probabilities from
0.1 to 0.5. The separate decomposition uses one fixed partition (seed 2126).
We train on half of the holdout at a constant learning rate and freeze
the model at epochs 1, 2 and 3 on MNIST (rate 0.03) or 2, 5 and 10 on
CIFAR-10 (rate 0.08). Four paths per client at full participation give
the variance components for the prediction. At each checkpoint and
probability, five independent batches of 20 noiseless aggregates measure
the fluctuation conditional on a positive count. The Gaussian term uses
the exact conditional count distribution.

In `summary_rel` compare `V0_rel_pred` with `V0_rel_mean`. Each component
is divided by the corrected signal energy at its checkpoint before averaging
over checkpoints. `prediction_curve_rel` uses the full-participation
estimates and the conditional count law. `paper_numbers` reports the maximum
relative prediction error, Gaussian shares and changes in total fluctuation.

**Fig. 5 and Table IV.** In `phase_summary` the counts and gains are
arithmetic means, accuracy uses scheduled evaluations, and MR is a geometric
mean. For the second CIFAR-10 phase, the paper reports mean gains of 0.48
and 0.75 for PAKF and PAKF-AvgK, with MR of 0.30 and 0.61, respectively.

All workbook statistics use unsmoothed records. For Fig. 5 only, we smooth
each seed within each phase before aggregating across seeds. Centered
windows span three recorded MR values and five gain values on MNIST or
15 gain values on CIFAR-10. Windows shrink symmetrically near phase
boundaries. The first and last MR values and the first and last two gains
of each phase are kept unchanged.

## License

The code is released under the [MIT License](LICENSE).
