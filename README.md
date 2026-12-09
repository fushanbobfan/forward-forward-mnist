# Forward-Forward vs. backpropagation on MNIST

A PyTorch port of Geoffrey Hinton's supervised Forward-Forward (FF) code, run next to a backpropagation
baseline with the same hidden layers on permutation-invariant MNIST. It holds the code and results behind the
experiments of the report "From Boltzmann Machines to Forward-Forward: Geoffrey Hinton and the 2024 Nobel Prize in
Physics" (UCLA COM SCI 259, Fall 2026): accuracy over ten seeds, the arithmetic and energy of training, weight noise,
and training on a simulated analog chip.

- Paper: G. Hinton, "The Forward-Forward Algorithm: Some Preliminary Investigations",
  [arXiv:2212.13345](https://arxiv.org/abs/2212.13345) (2022), Sections 3.1 and 3.3.
- Reference code: [ffcode.zip](https://www.cs.toronto.edu/~hinton/ffcode.zip) (Matlab, February 2023):
  `ffnew.m` for training, `ffenergytest.m` and `ffsoftmaxtest.m` for testing.

## How FF learns here

Each image gets its label written into its first 10 pixels. Every hidden layer is trained on its own:
its goodness, the sum of squared ReLU activities, should sit above a threshold equal to the layer's width
for the image with its correct label and below it for the same image with a wrong label, so
p(real) = sigmoid(goodness - width). Each layer passes on only the direction of its activity vector
(rows rescaled to a mean square of 1), so the next layer cannot read the previous goodness. The wrong
labels are hard ones: a pass with a neutral label (0.1 in each label pixel) feeds a softmax over the upper
hidden layers, and the negative label is drawn from that softmax with the true label excluded.

Two ways to classify a test image:
- **goodness**: run it once per label and pick the label with the largest goodness summed over all
  hidden layers but the first;
- **softmax**: one pass with the neutral label, then the softmax learned during training.

## What follows the Matlab code, and what had to be chosen

Taken from `ffnew.m`: learning rate 0.01 with gradient smoothing 0.9, weight cost 0.001, the softmax's
learning rate 0.1 and weight cost 0.003, peer normalization of mean activities with strength 0.03,
temperature 1, label strength 1, weights initialised as N(0, 1/fan-in), and a learning rate held for the
first half of training and then cut linearly to near zero. The update for each layer is (temperature / 2)
times the gradient of the log probability of classifying positive and negative data correctly;
`test_ff.py` checks this against autograd.

Not fixed by the code or the paper, so chosen here:
- minibatches of 100 cases, formed once from a seeded shuffle and kept fixed, as Hinton's batch files are;
- the training error is estimated on the first 10,000 training cases, as `ffenergytest.m` does;
- the softmax has no bias (`ffnew.m` never updates the label layer's biases from zero).

Layer sizes: the released code uses 3 hidden layers of 1000 units; the paper reports 4 layers of 2000.
Both are run, with 60 epochs as in the paper.

Data: 50,000 official training images for training, the other 10,000 for validation, and the official
10,000 test images for the reported error (paper, Section 3.1). The four IDX files are checked against
their MD5 sums.

The backprop baseline (`bp.py`) is a ReLU net with the same hidden layers, softmax output, cross-entropy,
Adam at 1e-3, minibatches of 100 and 20 epochs with the same learning-rate schedule, and no dropout or
weight decay.

## Setup

Python 3.14 with PyTorch 2.13 (CPU), NumPy, SciPy and Matplotlib: `pip install -r requirements.txt`. `mnist.py`
downloads the four MNIST files into `data/` on first use and checks their MD5 sums. `energy.py` reads Windows
performance counters and also needs `psutil` and `pywin32`. Trained weights go to `runs/` (about 2.7 GB, not
included), so the weight-noise, label-row and chip evaluations need the training runs first; the per-run results and
summaries in `results/` hold the numbers in the tables below, and `check.py` reads them directly.

## Run

```
python test_ff.py      # unit checks, a few seconds
bash run_seeds.sh      # 3 seeds x (FF, backprop, row-normalized backprop) x 2 sizes, about 3 hours on 16 threads
python check.py        # PASS when all 18 runs finished and every test error is below 2%
python noise.py        # weight-noise evaluation of every saved net, about an hour
python plot_noise.py   # results/noise.png, noise.pdf, noise_summary.md
python check_noise.py  # PASS when the noise results are complete and sigma 0 reproduces each clean error
python label_rows.py   # FF nets with the label rows protected or isolated, about 40 minutes
python plot_label_rows.py
python check_label_rows.py
python test_chip.py    # checks of the simulated chip and of backprop's two backward rules on it
bash run_insitu.sh     # on-chip training, offline deployment and check_insitu.py, about an hour
python test_device.py  # checks of the read noise, write noise and soft bounds
bash run_device.sh     # device-effect runs, device.py, device_eval.py and check_device.py, about 5.5 hours
python plot_device.py  # results/device.png and device.pdf
python count_flops.py  # multiply-accumulates per example and per run, results/flops.json, a few seconds
python energy.py       # package energy of seed 17 of each configuration (Windows), about 70 minutes of runs
python run_more_seeds.py  # seeds 20 to 26 for FF and backprop at both sizes, about 7 hours, then the ten-seed check
python check.py --seeds 17-26 --groups ff_3x1000 ff_4x2000 bp_3x1000 bp_4x2000
python run_chip_seeds.py     # seeds 18 to 21 for the on-chip runs, about 5 hours, then insitu_seeds.py
python compute_curve.py      # validation error against training compute, from the ten-seed logs
python run_schedule_check.py # FF on a 20-epoch schedule, seeds 17 to 19, about 50 minutes, then schedule_check.py
```

`run_all.sh` is the first single-seed pass (seed 17 only); `run_seeds.sh` trains every configuration for seeds 17
to 19. The Python runners resume: they skip a run whose result file in `results/` is complete, and
`run_more_seeds.py` also wants its weights in `runs/`, which `insitu_seeds.py` loads. Since the result files are
part of this repository, delete a run's result file to train it again. `check.py` uses 2%
because the paper (footnote 7) treats more than 2% on permutation-invariant MNIST as a sign that a
procedure does not work nearly as well as backpropagation.

## Results

Three seeds (17, 18, 19) per configuration, CPU only (AMD Ryzen AI Max+ 395, 16 threads, PyTorch 2.13).
Test errors are measured once, after the last epoch; nothing was selected on the test set. Mean and
sample standard deviation over seeds, test error in percent:

| Net | Hidden layers | Epochs | Seed 17 | Seed 18 | Seed 19 | Mean +- sd | FF softmax test |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FF | 3 x 1000 | 60 | 1.47 | 1.53 | 1.53 | 1.51 +- 0.03 | 1.52 +- 0.06 |
| FF | 4 x 2000 | 60 | 1.50 | 1.42 | 1.46 | 1.46 +- 0.04 | 1.57 +- 0.06 |
| Backprop | 3 x 1000 | 20 | 1.50 | 1.39 | 1.38 | 1.42 +- 0.07 | |
| Backprop | 4 x 2000 | 20 | 1.50 | 1.29 | 1.30 | 1.36 +- 0.12 | |
| Backprop, row-normalized | 3 x 1000 | 20 | 1.47 | 1.33 | 1.36 | 1.39 +- 0.07 | |
| Backprop, row-normalized | 4 x 2000 | 20 | 1.56 | 1.53 | 1.36 | 1.48 +- 0.11 | |

FF errors use the goodness test; the last column is FF's one-pass softmax test. "Row-normalized" backprop
puts FF's normalization in front of every layer (`bp.py --normrows`); it is the control for the weight-noise
experiment below. The paper reports 1.36% for FF with 4 x 2000 after 60 epochs and about 1.4% for a
typical backprop net. Rerunning a seed reproduces its result exactly (backprop seed 17: 150 test errors
both times).

- FF comes within about 0.1 percentage point of backprop: 1.51% against 1.42% for 3 x 1000 and 1.46%
  against 1.36% for 4 x 2000. With three seeds the gap is not clearly real (Welch t of 2.0 and 1.3).
- The port lands 0.10 points above the paper's 1.36% for 4 x 2000, about 2.5 times its seed-to-seed
  standard deviation. Both numbers come from the same 10,000 test images, so this is not test-sampling
  luck. The released code is set up for 3 x 1000; whatever settings the paper used for 4 x 2000 are not
  published, and nothing was tuned here.
- FF learns more slowly per epoch. At epoch 20 its validation error is 2.19% (3 x 1000) and 2.07%
  (4 x 2000), against 1.61% and 1.65% for backprop at its final epoch 20. The learning-rate schedules
  differ in length, so this is not a controlled measure of speed.
- The goodness test beats the softmax for 4 x 2000 on every seed (1.46% against 1.57% on average) and ties
  it for 3 x 1000, in line with the paper calling the softmax quick but sub-optimal.
- FF ends with zero errors on its 10,000-case training estimate and backprop's training loss falls to
  about 1e-5, so both fit the training set; neither uses a regularizer beyond FF's weight cost and peer
  normalization.
- Run time on this CPU: FF 7 to 12 minutes (3 x 1000) and 32 to 45 minutes (4 x 2000); backprop 1 to 2
  and 5 to 7 minutes.

### Ten seeds (17 to 26)

`run_more_seeds.py` added seeds 20 to 26 for FF and backprop at both sizes on 2026-10-22; `python check.py --seeds
17-26 --groups ff_3x1000 ff_4x2000 bp_3x1000 bp_4x2000` passes on all 40 runs.

| Net | Hidden layers | Mean +- sd over 10 seeds | FF softmax test |
| --- | --- | --- | --- |
| FF | 3 x 1000 | 1.48 +- 0.05 | 1.50 |
| FF | 4 x 2000 | 1.44 +- 0.04 | 1.59 |
| Backprop | 3 x 1000 | 1.45 +- 0.07 | |
| Backprop | 4 x 2000 | 1.44 +- 0.09 | |

- FF minus backprop is +0.03 points at 3 x 1000 (Welch t 1.05, p 0.31) and +0.00 at 4 x 2000 (t 0.09, p 0.93). The
  three-seed gap of 0.10 at 4 x 2000 came from backprop's seeds 18 and 19, its two best runs of the ten (1.29% and
  1.30%).
- FF at 4 x 2000 sits 0.08 points above the paper's 1.36%, which is just below its best run here (1.38%).
- The goodness test beats the softmax on 9 of 10 seeds at 4 x 2000 and on 6 of 10 at 3 x 1000, with one tie.
- Mean run times over the ten seeds, checks included: FF 35.11 against backprop 6.12 minutes at 4 x 2000 (5.7 times,
  4.6 to 8.5 seed by seed) and 9.84 against 1.60 minutes at 3 x 1000 (6.2 times). Times vary between sessions:
  backprop's 4 x 2000 seed-17 run took 12.4 minutes on 2026-10-02, in the session that timed FF's seed-17 run
  (`results/superseded/bp_4x2000_s17_noweights.json`), and 5.2 minutes when rerun on 2026-10-03 with the same test
  errors. FF's seed-17 runs come from the 10-02 session and backprop's from the 10-03 rerun, so the seed-17 ratio pairs
  two sessions; the multiply-accumulate counts are the firmer cost measure.
- The softmax mean at 4 x 2000 is 1.585 exactly and is shown rounded half up as 1.59.
- The weight-noise, label-row, chip and device experiments below use the nets of seeds 17 to 19 (the chip runs use
  seed 17).

### Cost

`count_flops.py` counts the matrix products of one training step and of each test with PyTorch's
`FlopCounterMode`, as multiply-accumulates (MACs) per example. A training step of FF runs five products the size
of each weight matrix (the positive pass and its update, the neutral-label pass, the negative pass and its update);
backprop runs three (forward, backward to the layer below, weight gradient), with no backward product into the
image. The count matches that tally by hand (67.8M and 39.2M at 4 x 2000).

| Hidden layers | FF training | Backprop training | FF / backprop | Per run (60 against 20 epochs) | Measured run time |
| --- | --- | --- | --- | --- | --- |
| 3 x 1000 | 14.0M | 7.6M | 1.84 | 5.51 | 9.1 against 1.3 minutes, 7.0 |
| 4 x 2000 | 68.0M | 39.2M | 1.73 | 5.20 | 37.6 against 5.2 minutes, 7.2 |

MACs per training example; run times are the means of the three seeds above. A test image costs FF's goodness
test ten times as much as backprop (135.7M against 13.6M at 4 x 2000, one pass per label), and FF's softmax test the
same as backprop. On a digital computer FF does more arithmetic for about the same accuracy, so its case rests on the analog
hardware of the paper's Section 8, where the backward pass is what is hard to build.

### Energy

`energy.py` (run on 2026-10-23) trains seed 17 of each
configuration again and reads the processor's RAPL energy counter, which Windows exposes as the "Energy Meter"
performance counters (`RAPL_Package0_PKG`, cumulative picowatt-hours). The package's idle power is read for 120 s
before and after each run and subtracted. A run counts only on AC power, with the load of other programs steady (12% of
the CPU at idle and 15% to 17% during the runs) and the two idle powers within 4 W (they differed by 0.25 to 0.52 W). All four reruns reproduced their test
errors exactly. Results: `results/energy.json`, `results/energy_summary.md`, the per-run records and power traces in
`results/energy/`.

| Run | Minutes | Package above idle (kJ) | Package while running (W) | Idle package (W) |
| --- | --- | --- | --- | --- |
| backprop 3 x 1000 | 1.80 | 1.55 | 32.4 | 18.0 |
| FF 3 x 1000 | 9.76 | 8.92 | 33.3 | 18.1 |
| backprop 4 x 2000 | 6.72 | 7.25 | 36.1 | 18.1 |
| FF 4 x 2000 | 34.55 | 37.57 | 36.1 | 18.0 |

- FF over backprop: 5.18 times the package energy at 4 x 2000 and 5.74 times at 3 x 1000; the cores' own counter
  ("CPU Power") gives 5.17 and 5.69.
- Both methods draw about the same power (36 W for the package at 4 x 2000, 18 W of it above idle), so energy follows
  run time: on the training loop, the clock of the run times above, these reruns took 5.24 and 5.84 times as long (5.14
  and 5.43 for the whole process, start-up included); the MAC ratios are 5.20 and 5.51. This session's run times
  differ from the ten-seed means of the table above (6.72 against 6.12 minutes for backprop at 4 x 2000), as the
  earlier sessions did.
- RAPL energy on AMD processors is the processor's own estimate. On Zen 2, Schöne et al. (IEEE CLUSTER 2021, Section
  VII) found that it is modeled and misses part of the energy of memory accesses. The ratios above rest mostly on the
  run times, which the clock measures, since both methods drew the same power.

## Weight noise

Hinton (2022, Section 8) notes that a matrix-vector product is cheap in analog hardware, where activities
are voltages and weights are conductances, and stored conductances vary from device to device. `noise.py`
perturbs every weight of each trained net, multiplicatively (`w(1 + σε)`) or additively
(`w + σ·rms(W)·ε`, with the layer's root-mean-square weight), and measures test error. Biases stay exact,
each σ gets 5 draws per seed, and nets of the same shape share their draws. Full table:
`results/noise_summary.md`.

![Test error under weight noise](results/noise.png)

- Up to σ = 0.2 every net stays within about 0.1 point of its clean error.
- Beyond that FF degrades far faster. With multiplicative noise at σ = 0.5, FF's goodness test reaches
  2.35% (3 x 1000) and 2.05% (4 x 2000) against 1.62% and 1.55% for backprop; at σ = 1 it reaches about
  20% against 2.7% to 2.8%. With additive noise at σ = 1: about 11% against 1.7% to 2.0%.
- Row-normalized backprop is as robust as plain backprop (2.51% and 2.26% at σ = 1, multiplicative), so
  FF's normalization is not what makes FF fragile.
- The gap sits in the hidden layers. With the output weights left exact, backprop reaches 2.58% and 2.29%
  at σ = 1 (multiplicative) and FF's softmax test 8.79% and 7.52%.
- FF's softmax test holds up better than its goodness test under multiplicative noise (13.1% and 11.2%
  against about 20% at σ = 1) but not under additive noise (15.3% and 12.6% against 11.5% and 11.1%).

This measures trained nets at inference. Section 9's case for FF ("mortal computation") is about learning:
a procedure that trains on hardware whose details are unknown, so that the parameters fit that one device.
Perturbing the weights after training does not test that claim; the in-situ experiment below does.

### The label rows

The label reaches an FF net only through the first layer's 10 label-pixel rows, and FF makes them large:
their root-mean-square weight is 0.23 to 0.24 against 0.037 for the other rows, 6.3 to 6.5 times as large,
so those 10 rows hold 34% to 36% of the first layer's squared weight (all six nets). `label_rows.py`
repeats the noise evaluation with the same draws in two conditions: every hidden weight perturbed except
those rows, and only those rows perturbed. Table: `results/label_rows_summary.md`.

![FF goodness test with the label rows protected or isolated](results/label_rows.png)

- Under multiplicative noise the label rows matter a great deal. At σ = 1, perturbing only them (0.36% of
  the hidden weights in 3 x 1000, 0.15% in 4 x 2000) raises the goodness test's error from 1.51% to 4.52%
  and from 1.46% to 3.03%; keeping them exact while everything else is perturbed cuts the error from 20.3%
  to 8.4% and from 20.6% to 8.2%.
- Under additive noise they do not matter: the noise is scaled by the layer's root-mean-square weight,
  small next to the label weights, and perturbing only the label rows leaves the error at 1.54% and 1.46%.
- The rest of the net is still more fragile than backprop's. With the label rows exact, FF's goodness test
  reaches 8.4% and 8.2% at σ = 1 (multiplicative) against 2.58% and 2.29% for backprop, and FF's softmax
  test, which hardly uses the label rows (perturbing only them moves it by at most 0.07 points), reaches
  8.7% and 7.1%.
- Backprop has no such channel: its first-layer weights from pixels 0 to 9, which are always blank in
  MNIST, stay at their initial size (root-mean-square 0.0207).

So the goodness test's extra fragility has two sources: a high-gain label pathway that multiplicative
noise attacks directly, and hidden representations that degrade faster than backprop's under either noise.

## Training on the chip (Section 9)

Section 9 argues that "mortal computation" needs a learning procedure that runs in hardware whose precise
details are unknown, and calls FF a promising candidate. `chip.py` simulates such hardware: every hidden
weight is stored with a fixed gain error the learner never sees, `w_eff = w(1 + σε)` with ε ~ N(0, 1)
drawn once per chip. Activities are read exactly and the softmax or output layer is digital. Two chips at
each of σ = 0.5 and σ = 1, 3 x 1000 nets:
- **trained offline, then deployed**: the nets above (seeds 17 to 19) loaded onto the chip;
- **FF trained on the chip** (`ff.py --chip`): all three passes run through the chip, and each update,
  computed from the measured activities, is written to the stored weights;
- **backprop trained on the chip** (`bp.py --chip`): forward through the chip; the backward pass goes
  either through the stored weights, since the chip is unknown (`--backward nominal`), or through the
  true chip weights for comparison (`--backward aware`). Single runs do not separate the two: the true-chip
  runs do better at σ = 1 (1.45% and 1.42% against 1.57% and 1.48%) and worse at σ = 0.5 (1.55% and 1.50%
  against 1.39% and 1.49%).

A σ = 0 chip reproduces the plain seed-17 runs exactly (147 test errors for FF, 150 for backprop), which
`check_insitu.py` requires. On-chip runs use seed 17; test errors are measured on the same chip.

![Test error on simulated chips](results/insitu.png)

| Method | σ = 0.5, chip 1 | σ = 0.5, chip 2 | σ = 1, chip 1 | σ = 1, chip 2 |
| --- | --- | --- | --- | --- |
| FF trained offline, goodness test (mean of 3 seeds) | 2.46 | 2.52 | 20.46 | 25.01 |
| FF trained offline, softmax test (mean of 3 seeds) | 2.05 | 2.06 | 7.78 | 10.21 |
| Backprop trained offline (mean of 3 seeds) | 1.61 | 1.58 | 2.32 | 2.52 |
| FF trained on the chip, goodness test | 1.56 | 1.48 | 1.68 | 1.71 |
| FF trained on the chip, softmax test | 1.55 | 1.51 | 1.63 | 1.70 |
| Backprop on the chip, backward through the stored weights | 1.39 | 1.49 | 1.57 | 1.48 |
| Backprop on the chip, backward through the true chip | 1.55 | 1.50 | 1.45 | 1.42 |

Test error in percent; the clean seed-17 nets have 1.47% (FF) and 1.50% (backprop).

- Trained offline, FF falls apart on the chip and backprop holds up: at σ = 1 FF's goodness test reaches
  20.5% and 25.0% on the two chips, its softmax test 7.8% and 10.2%, and backprop 2.3% and 2.5%.
- Trained on the chip, FF recovers almost all of its clean accuracy: 1.68% and 1.71% at σ = 1 against
  1.47% for the clean net. This is what Section 9 asks of a learning procedure.
- Backprop trained on the chip does as well even when its backward pass does not know the chip: 1.57% and
  1.48% at σ = 1, against 1.45% and 1.42% through the true chip. That fits the paper's footnote 2, which
  notes that even random backward weights work surprisingly well on small tasks like MNIST, though they
  scale poorly.
- So in this simulation FF's edge is not accuracy. What the simulation leaves out is the cost Section 8
  points to: on analog hardware the backward pass needs A-to-D converters and digital gradient
  computation, while FF's two forward passes would make them unnecessary.

Limits: one training seed and two chips per σ, so on-chip differences of 0.1 to 0.2 points are within
run-to-run variation (seed standard deviations of 0.03 to 0.07 above); the chip has only fixed gain errors,
with exact reads and exact weight writes (the next section adds read noise, write noise and soft bounds);
backprop's backward pass is computed digitally and exactly.

## Device effects

Fixed gain errors are not the only way analog hardware departs from its stored weights. `chip.Device` adds
three more effects to chip 1 at σ = 0.5, the same way for both learners:
- **read noise**: every forward pass reads each hidden weight as `w_eff(1 + σ_r ε)`, with a fresh ε for each
  pass (one draw per batch: 100 images in training, 1,000 at test);
- **write noise**: an update Δw is written as `Δw(1 + σ_w ε)`, a cycle-to-cycle variation of the step;
- **soft bounds**: stored weights stay within ±w_max, with w_max = B/√fan-in (B times FF's initial
  root-mean-square weight), and a step shrinks as the weight nears a bound: Δw(1 − w/w_max) upwards,
  Δw(1 + w/w_max) downwards.

Write noise and soft bounds follow the step rule of the soft-bounds device in IBM's Analog Hardware
Acceleration Kit ([aihwkit](https://aihwkit.readthedocs.io): `LinearStepDevice` with γ = 1 and
multiplicative cycle-to-cycle noise), applied to the whole step rather than to discrete pulses. Backprop's
Adam step is computed digitally and written by the chip with the same noise and bounds; its backward pass
goes through the stored weights, as in the chip-unaware runs above. Biases, FF's softmax and backprop's
output layer are exact. One run per condition (3 x 1000, seed 17); the levels are stress tests, not
measurements of a device. `device_eval.py` then retests the saved nets without further training: under 10
read-noise draws, with exact reads, and with FF's ten labels scored under one shared draw. Tables:
`results/device_summary.md` and `results/device_eval_summary.md`.

![Test error with device effects on the chip](results/device.png)

| Device effects, in training and at test | FF, goodness test | FF, softmax test | Backprop |
| --- | --- | --- | --- |
| none (fixed gain errors only) | 1.56 | 1.55 | 1.39 |
| read noise σ_r = 0.2 | 1.63 ± 0.07 | 1.60 ± 0.05 | 1.41 ± 0.05 |
| read noise σ_r = 0.5 | 2.13 ± 0.10 | 1.94 ± 0.08 | 1.45 ± 0.06 |
| write noise σ_w = 1 | 1.63 | 1.56 | 1.47 |
| soft bounds, B = 10 | 1.46 | 1.54 | 1.32 |
| soft bounds, B = 5 | 1.78 | 2.23 | 1.33 |
| σ_r = 0.2, σ_w = 1 and B = 10 together | 1.60 ± 0.04 | 1.64 ± 0.04 | 1.38 ± 0.04 |

Test error in percent on chip 1. With read noise: mean ± standard deviation over 10 test-time draws;
without it the test is deterministic.

- Moderate effects cost little. Write noise of 100% of each step, read noise 0.2, bounds at B = 10 and all
  three together move each learner by at most 0.1 point from its error without them; the seed-to-seed
  standard deviation above is 0.03 to 0.07.
- Heavy read noise hurts FF more than backprop. At σ_r = 0.5 FF's goodness test reaches 2.13% and its
  softmax test 1.94%, against 1.45% for backprop. Training under the noise keeps FF from doing worse: the
  nets trained without read noise reach 3.19%, 2.48% and 1.58% under the same draws.
- Most of the goodness test's loss sits in the net FF learns, not in the noise at test time. Read exactly,
  the FF net trained at σ_r = 0.5 scores 1.98% on the goodness test, against 1.56% for the net trained
  without read noise. Its softmax test is unaffected (1.49%), so the softmax test loses only to the noise
  at test time.
- Scoring each label under its own draw matters only for a net that never saw the noise. At σ_r = 0.5 it
  costs the net trained without read noise 0.42 points (3.19% against 2.77% when the ten labels share one
  draw) and the net trained with it nothing (2.13% both ways).
- Tight bounds hurt FF and not backprop. At B = 5 FF's goodness test rises to 1.78% and its softmax test to
  2.23%; backprop stays at 1.33%.
- The bounds act less as a ceiling than as a pull towards zero: a step towards a bound shrinks and a step
  away from it grows, so a weight that moves back and forth drifts inwards. Fewer than 0.05% of any bounded
  net's weights end within 1% of a bound. At B = 5 FF's weights shrink about 2 to 4 times (root-mean-square
  0.21 down to 0.078 in the label rows, 0.036 to 0.037 down to 0.008 to 0.010 in layers 2 and 3), its
  biases turn positive (layer 1 mean +0.38, against −0.21 without bounds), and the gap between the goodness
  of correct and wrong labels narrows from 0.32 to 0.60 times the threshold to 0.11 to 0.16. B = 10 narrows
  the gap too, to 0.16 to 0.31, at no cost, so what tips FF over at B = 5 is not pinned down here.
  Backprop's weights shrink as well at B = 5 (root-mean-square 0.05 to 0.06 down to 0.02 to 0.03), at no
  cost.

So the device effects leave the in-situ result standing and widen backprop's lead. On this simulated chip,
backprop with a chip-unaware backward pass stays within 0.1 point of its 1.39% under every effect tried,
while FF loses up to 0.7 point under heavy read noise or tight bounds.

Limits: one training run per condition, on one chip, so differences of about 0.1 point are within
run-to-run variation; the levels are stress tests; read noise is drawn per batch, not per image;
backprop's backward pass runs digitally through the exact stored weights and its Adam step is exact, which
spares it the read noise and gain errors a backward pass through the same analog array would meet; no
drift, no device-to-device spread in the bounds or step sizes, and no pulse discretization.

## Files

| File | Purpose |
| --- | --- |
| `mnist.py` | download, checksum and split MNIST |
| `ff.py` | Forward-Forward training and both test procedures |
| `bp.py` | backpropagation baseline, optionally with FF's row normalization |
| `test_ff.py` | checks of the port |
| `check.py` | pass/fail check over the 18 training runs |
| `run_all.sh` | the first single-seed pass (four runs, seed 17) |
| `run_seeds.sh` | the three-seed runs |
| `noise.py` | test error of every saved net under weight noise |
| `plot_noise.py` | figure and table of the noise results |
| `check_noise.py` | pass/fail check over the noise results |
| `label_rows.py` | the noise evaluation with FF's label rows protected or isolated |
| `plot_label_rows.py` | figure and table of the label-row results |
| `check_label_rows.py` | pass/fail check over the label-row results |
| `chip.py` | the simulated chip's fixed per-weight gain errors, and its read noise, write noise and soft bounds (`Device`) |
| `test_chip.py` | checks of the chip and of backprop's backward rules on it |
| `run_insitu.sh` | on-chip training runs, then `insitu.py` and `check_insitu.py` |
| `insitu.py` | offline nets deployed on the chips, and the summary table |
| `check_insitu.py` | pass/fail check over the in-situ experiment |
| `plot_insitu.py` | figure of the in-situ results |
| `test_device.py` | checks of the device effects and of their use in `ff.py` |
| `run_device.sh` | device-effect training runs, then `device.py`, `device_eval.py` and `check_device.py` |
| `device.py` | summary table of the device-effect runs |
| `device_eval.py` | retests of the device-effect nets: read-noise draws, exact reads, shared-draw goodness test, weights at the bound |
| `check_device.py` | pass/fail check over the device-effect experiment |
| `plot_device.py` | figure of the device-effect results |
| `count_flops.py` | multiply-accumulates per training example, per run and per test image |
| `energy.py` | package energy of one training run per configuration from the processor's RAPL counters (Windows) |
| `run_more_seeds.py` | seeds 20 to 26 for FF and backprop at both sizes, resumable, then the ten-seed check |
| `run_chip_seeds.py` | seeds 18 to 21 for the on-chip runs (FF and backprop with the stored-weight backward pass, chips 1 and 2, sigma 0.5 and 1), resumable, then `insitu_seeds.py` |
| `insitu_seeds.py` | the on-chip table with five seeds per cell (offline nets deployed for seeds 17 to 21 too), mean, standard deviation and Welch's t-test; result: on the chip backprop ends below FF on all four chips (sigma 1: p = 0.002 and p < 0.001); `insitu.py` stays as the single-seed record |
| `compute_curve.py` | validation error against cumulative training multiply-accumulates for the ten-seed runs, and the compute each method needs to reach a given error |
| `measure_corr.py` | correlation of stored and effective hidden weights for the backprop nets trained on the sigma = 1 chips, with the weights' mean against their spread; result: 0.698 to 0.700 over 10 nets, against 1/sqrt(2) = 0.707 for zero-mean weights (the means are 0.15 to 0.23 of the spread); writes `results/corr_summary.md` |
| `run_schedule_check.py`, `schedule_check.py` | FF on backprop's 20-epoch schedule (same shape, scaled), seeds 17 to 19, against the 60-epoch runs and backprop, with both FF tests (goodness and softmax; the softmax test wins after 20 epochs on some seeds); result: on every seed and at both sizes FF at 20 epochs trails backprop with either test, and its goodness test trails FF at 60 epochs (its softmax test beats the 60-epoch one on seeds 17 and 19 at 4 x 2000); its weights go to `runs/ff_*_e20_s*.pt`, which `noise.py` and `label_rows.py` skip |
| `results/repro/` | the seed-17 rerun that confirmed the environment reproduces an archived chip run exactly (2026-11-19) |

## License

MIT, see `LICENSE`. The FF procedure follows Hinton's Matlab code (`ffcode.zip`, linked above), which this
repository does not include.
