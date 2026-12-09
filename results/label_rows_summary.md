Test error (%) under weight noise, mean ± sd over 3 seeds (each averaged over 5 draws). Softmax weights stay exact; the backprop rows keep the output layer exact.

| Readout | Condition | Hidden | Noise | σ = 0 | σ = 0.3 | σ = 0.5 | σ = 0.7 | σ = 1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| goodness | FF, all hidden weights noisy | 3 x 1000 | mult | 1.51 ± 0.03 | 1.67 ± 0.07 | 2.35 ± 0.17 | 5.02 ± 0.68 | 20.26 ± 3.09 |
| goodness | FF, all hidden weights noisy | 3 x 1000 | add | 1.51 ± 0.03 | 1.62 ± 0.04 | 2.01 ± 0.13 | 3.20 ± 0.39 | 11.47 ± 1.12 |
| goodness | FF, all hidden weights noisy | 4 x 2000 | mult | 1.46 ± 0.04 | 1.58 ± 0.04 | 2.05 ± 0.14 | 4.23 ± 0.34 | 20.64 ± 1.97 |
| goodness | FF, all hidden weights noisy | 4 x 2000 | add | 1.46 ± 0.04 | 1.54 ± 0.02 | 1.84 ± 0.07 | 2.91 ± 0.25 | 11.10 ± 2.92 |
| goodness | FF, label rows kept exact | 3 x 1000 | mult | 1.51 ± 0.03 | 1.64 ± 0.04 | 1.94 ± 0.09 | 2.88 ± 0.12 | 8.43 ± 0.84 |
| goodness | FF, label rows kept exact | 3 x 1000 | add | 1.51 ± 0.03 | 1.61 ± 0.04 | 2.00 ± 0.13 | 3.11 ± 0.33 | 10.90 ± 0.84 |
| goodness | FF, label rows kept exact | 4 x 2000 | mult | 1.46 ± 0.04 | 1.54 ± 0.03 | 1.77 ± 0.04 | 2.43 ± 0.12 | 8.22 ± 0.56 |
| goodness | FF, label rows kept exact | 4 x 2000 | add | 1.46 ± 0.04 | 1.55 ± 0.02 | 1.84 ± 0.07 | 2.88 ± 0.24 | 10.65 ± 2.50 |
| goodness | FF, only the 10 label rows noisy | 3 x 1000 | mult | 1.51 ± 0.03 | 1.55 ± 0.03 | 1.69 ± 0.04 | 2.11 ± 0.09 | 4.52 ± 0.35 |
| goodness | FF, only the 10 label rows noisy | 3 x 1000 | add | 1.51 ± 0.03 | 1.52 ± 0.02 | 1.53 ± 0.00 | 1.53 ± 0.01 | 1.54 ± 0.01 |
| goodness | FF, only the 10 label rows noisy | 4 x 2000 | mult | 1.46 ± 0.04 | 1.49 ± 0.03 | 1.56 ± 0.05 | 1.77 ± 0.13 | 3.03 ± 0.32 |
| goodness | FF, only the 10 label rows noisy | 4 x 2000 | add | 1.46 ± 0.04 | 1.45 ± 0.03 | 1.45 ± 0.03 | 1.45 ± 0.03 | 1.46 ± 0.03 |
| output | Backprop, all hidden weights noisy | 3 x 1000 | mult | 1.42 ± 0.07 | 1.49 ± 0.02 | 1.60 ± 0.03 | 1.83 ± 0.06 | 2.58 ± 0.04 |
| output | Backprop, all hidden weights noisy | 3 x 1000 | add | 1.42 ± 0.07 | 1.45 ± 0.05 | 1.53 ± 0.03 | 1.61 ± 0.02 | 1.86 ± 0.03 |
| output | Backprop, all hidden weights noisy | 4 x 2000 | mult | 1.36 ± 0.12 | 1.43 ± 0.10 | 1.54 ± 0.10 | 1.73 ± 0.11 | 2.29 ± 0.10 |
| output | Backprop, all hidden weights noisy | 4 x 2000 | add | 1.36 ± 0.12 | 1.40 ± 0.08 | 1.45 ± 0.07 | 1.51 ± 0.08 | 1.70 ± 0.12 |
| softmax | FF, all hidden weights noisy | 3 x 1000 | mult | 1.52 ± 0.06 | 1.71 ± 0.11 | 2.21 ± 0.10 | 3.36 ± 0.23 | 8.79 ± 1.33 |
| softmax | FF, all hidden weights noisy | 3 x 1000 | add | 1.52 ± 0.06 | 1.75 ± 0.08 | 2.28 ± 0.08 | 3.65 ± 0.13 | 9.89 ± 0.51 |
| softmax | FF, all hidden weights noisy | 4 x 2000 | mult | 1.57 ± 0.06 | 1.72 ± 0.12 | 2.10 ± 0.14 | 2.95 ± 0.17 | 7.52 ± 0.63 |
| softmax | FF, all hidden weights noisy | 4 x 2000 | add | 1.57 ± 0.06 | 1.74 ± 0.11 | 2.19 ± 0.14 | 3.38 ± 0.13 | 9.27 ± 1.00 |
| softmax | FF, label rows kept exact | 3 x 1000 | mult | 1.52 ± 0.06 | 1.70 ± 0.12 | 2.19 ± 0.10 | 3.30 ± 0.25 | 8.67 ± 1.29 |
| softmax | FF, label rows kept exact | 3 x 1000 | add | 1.52 ± 0.06 | 1.75 ± 0.07 | 2.28 ± 0.09 | 3.66 ± 0.12 | 9.88 ± 0.50 |
| softmax | FF, label rows kept exact | 4 x 2000 | mult | 1.57 ± 0.06 | 1.73 ± 0.10 | 2.09 ± 0.16 | 2.89 ± 0.20 | 7.14 ± 0.65 |
| softmax | FF, label rows kept exact | 4 x 2000 | add | 1.57 ± 0.06 | 1.74 ± 0.11 | 2.19 ± 0.15 | 3.37 ± 0.14 | 9.25 ± 1.02 |
| softmax | FF, only the 10 label rows noisy | 3 x 1000 | mult | 1.52 ± 0.06 | 1.54 ± 0.09 | 1.55 ± 0.09 | 1.56 ± 0.10 | 1.59 ± 0.09 |
| softmax | FF, only the 10 label rows noisy | 3 x 1000 | add | 1.52 ± 0.06 | 1.52 ± 0.06 | 1.52 ± 0.07 | 1.53 ± 0.08 | 1.53 ± 0.08 |
| softmax | FF, only the 10 label rows noisy | 4 x 2000 | mult | 1.57 ± 0.06 | 1.57 ± 0.06 | 1.58 ± 0.05 | 1.60 ± 0.07 | 1.63 ± 0.10 |
| softmax | FF, only the 10 label rows noisy | 4 x 2000 | add | 1.57 ± 0.06 | 1.58 ± 0.06 | 1.58 ± 0.05 | 1.58 ± 0.05 | 1.58 ± 0.05 |
