Validation error (%) against cumulative training multiply-accumulates, mean ± standard deviation over seeds 17 to 26 (10,000 validation images; FF checks every 5 epochs).

## 3x1000

Training compute per epoch: FF 0.70T, backprop 0.38T multiply-accumulates.

| Method | epoch 5 | epoch 10 | epoch 15 | epoch 20 | epoch 25 | epoch 30 | epoch 35 | epoch 40 | epoch 45 | epoch 50 | epoch 55 | epoch 60 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FF goodness test | 3.32 ± 0.33 | 2.65 ± 0.29 | 2.27 ± 0.23 | 2.12 ± 0.13 | 2.00 ± 0.17 | 2.00 ± 0.15 | 1.82 ± 0.09 | 1.74 ± 0.12 | 1.65 ± 0.07 | 1.60 ± 0.06 | 1.63 ± 0.05 | 1.62 ± 0.06 |
| FF softmax test | 3.16 ± 0.27 | 2.56 ± 0.15 | 2.27 ± 0.13 | 2.14 ± 0.10 | 2.10 ± 0.15 | 2.10 ± 0.10 | 1.92 ± 0.19 | 1.82 ± 0.10 | 1.77 ± 0.11 | 1.76 ± 0.09 | 1.77 ± 0.08 | 1.74 ± 0.09 |

| Backprop | epoch 1 | epoch 2 | epoch 3 | epoch 4 | epoch 5 | epoch 6 | epoch 7 | epoch 8 | epoch 9 | epoch 10 | epoch 11 | epoch 12 | epoch 13 | epoch 14 | epoch 15 | epoch 16 | epoch 17 | epoch 18 | epoch 19 | epoch 20 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| validation error | 3.39 ± 0.46 | 2.90 ± 0.26 | 2.57 ± 0.24 | 2.46 ± 0.27 | 2.32 ± 0.17 | 2.33 ± 0.19 | 2.36 ± 0.17 | 2.29 ± 0.34 | 2.22 ± 0.17 | 2.20 ± 0.19 | 2.16 ± 0.15 | 2.02 ± 0.17 | 1.87 ± 0.11 | 1.89 ± 0.18 | 1.74 ± 0.10 | 1.67 ± 0.15 | 1.62 ± 0.08 | 1.58 ± 0.09 | 1.57 ± 0.08 | 1.57 ± 0.08 |

First epoch at which the seed mean reaches each validation error, with the training compute so far:

| Target | FF goodness test | FF softmax test | Backprop | FF goodness / backprop |
| --- | --- | --- | --- | --- |
| 2.00% | epoch 25, 17.4T | epoch 35, 24.4T | epoch 13, 4.9T | 3.5 |
| 1.80% | epoch 40, 27.9T | epoch 45, 31.4T | epoch 15, 5.7T | 4.9 |
| 1.70% | epoch 45, 31.4T | not reached | epoch 16, 6.1T | 5.2 |
| 1.65% | epoch 50, 34.9T | not reached | epoch 17, 6.5T | 5.4 |
| 1.60% | not reached | not reached | epoch 18, 6.8T | - |

## 4x2000

Training compute per epoch: FF 3.40T, backprop 1.96T multiply-accumulates.

| Method | epoch 5 | epoch 10 | epoch 15 | epoch 20 | epoch 25 | epoch 30 | epoch 35 | epoch 40 | epoch 45 | epoch 50 | epoch 55 | epoch 60 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FF goodness test | 3.32 ± 0.40 | 2.45 ± 0.21 | 2.15 ± 0.12 | 2.09 ± 0.11 | 1.98 ± 0.15 | 1.92 ± 0.11 | 1.76 ± 0.08 | 1.66 ± 0.09 | 1.60 ± 0.08 | 1.53 ± 0.08 | 1.53 ± 0.07 | 1.52 ± 0.06 |
| FF softmax test | 3.69 ± 0.51 | 2.79 ± 0.21 | 2.40 ± 0.26 | 2.20 ± 0.13 | 2.13 ± 0.18 | 2.08 ± 0.19 | 1.89 ± 0.10 | 1.78 ± 0.11 | 1.76 ± 0.08 | 1.71 ± 0.10 | 1.72 ± 0.09 | 1.72 ± 0.09 |

| Backprop | epoch 1 | epoch 2 | epoch 3 | epoch 4 | epoch 5 | epoch 6 | epoch 7 | epoch 8 | epoch 9 | epoch 10 | epoch 11 | epoch 12 | epoch 13 | epoch 14 | epoch 15 | epoch 16 | epoch 17 | epoch 18 | epoch 19 | epoch 20 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| validation error | 3.63 ± 0.23 | 3.07 ± 0.21 | 2.95 ± 0.46 | 2.70 ± 0.21 | 2.42 ± 0.20 | 2.46 ± 0.21 | 2.24 ± 0.19 | 2.31 ± 0.29 | 2.23 ± 0.20 | 2.16 ± 0.14 | 2.00 ± 0.25 | 1.91 ± 0.20 | 1.83 ± 0.12 | 1.87 ± 0.20 | 1.77 ± 0.09 | 1.72 ± 0.12 | 1.64 ± 0.10 | 1.57 ± 0.11 | 1.57 ± 0.09 | 1.57 ± 0.09 |

First epoch at which the seed mean reaches each validation error, with the training compute so far:

| Target | FF goodness test | FF softmax test | Backprop | FF goodness / backprop |
| --- | --- | --- | --- | --- |
| 2.00% | epoch 25, 85.0T | epoch 35, 118.9T | epoch 12, 23.5T | 3.6 |
| 1.80% | epoch 35, 118.9T | epoch 40, 135.9T | epoch 15, 29.4T | 4.0 |
| 1.70% | epoch 40, 135.9T | not reached | epoch 17, 33.3T | 4.1 |
| 1.65% | epoch 45, 152.9T | not reached | epoch 17, 33.3T | 4.6 |
| 1.60% | epoch 45, 152.9T | not reached | epoch 18, 35.3T | 4.3 |
