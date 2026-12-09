Test error (%) on each simulated chip, 3 x 1000 nets: mean ± standard deviation over training seeds (number of seeds). Exact weights, seeds 17 to 21: FF goodness test 1.48 ± 0.07, backprop 1.44 ± 0.05.

| Method | σ = 0.5, chip 1 | σ = 0.5, chip 2 | σ = 1, chip 1 | σ = 1, chip 2 |
| --- | --- | --- | --- | --- |
| FF trained offline, goodness test | 2.30 ± 0.23 (5) | 2.50 ± 0.26 (5) | 19.70 ± 3.75 (5) | 24.78 ± 3.64 (5) |
| FF trained offline, softmax test | 2.04 ± 0.19 (5) | 2.14 ± 0.13 (5) | 7.76 ± 0.39 (5) | 10.31 ± 2.64 (5) |
| Backprop trained offline | 1.63 ± 0.10 (5) | 1.59 ± 0.04 (5) | 2.40 ± 0.35 (5) | 2.46 ± 0.24 (5) |
| FF trained on the chip, goodness test | 1.60 ± 0.10 (5) | 1.54 ± 0.06 (5) | 1.78 ± 0.10 (5) | 1.78 ± 0.07 (5) |
| FF trained on the chip, softmax test | 1.62 ± 0.05 (5) | 1.58 ± 0.05 (5) | 1.78 ± 0.12 (5) | 1.77 ± 0.09 (5) |
| Backprop trained on the chip (backward through the stored weights) | 1.43 ± 0.09 (5) | 1.42 ± 0.11 (5) | 1.50 ± 0.10 (5) | 1.45 ± 0.10 (5) |

On the chip, FF goodness test against backprop (Welch's t-test, two-sided):

- σ = 0.5, chip 1: FF 1.60, backprop 1.43, p = 0.023
- σ = 0.5, chip 2: FF 1.54, backprop 1.42, p = 0.087
- σ = 1, chip 1: FF 1.78, backprop 1.50, p = 0.002
- σ = 1, chip 2: FF 1.78, backprop 1.45, p < 0.001

check: PASS, every cell has five seeds
