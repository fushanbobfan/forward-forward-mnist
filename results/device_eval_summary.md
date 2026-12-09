All nets 3 x 1000, seed 17, trained on chip 1 (sigma = 0.5 gain errors) and tested on it. Test error in percent.

Exact reads at test time:

| Trained with | FF, goodness test | FF, softmax test | Backprop |
| --- | --- | --- | --- |
| none (fixed gain errors only) | 1.56 | 1.55 | 1.39 |
| read noise 0.2 | 1.54 | 1.52 | 1.34 |
| read noise 0.5 | 1.98 | 1.49 | 1.32 |
| write noise 1 | 1.63 | 1.56 | 1.47 |
| soft bounds at 10/sqrt(fan-in) | 1.46 | 1.54 | 1.32 |
| soft bounds at 5/sqrt(fan-in) | 1.78 | 2.23 | 1.33 |
| read 0.2 + write 1 + bounds at 10 | 1.57 | 1.61 | 1.36 |

Read noise at test time, mean ± standard deviation over 10 draws, the same draws for every net. 'Own draw per label' is the goodness test of the training runs; 'shared draw' scores the ten labels under one draw.

| Trained with | Read noise at test | FF goodness, own draw per label | FF goodness, shared draw | FF softmax | Backprop |
| --- | --- | --- | --- | --- | --- |
| none (fixed gain errors only) | 0.2 | 1.67 ± 0.07 | 1.66 ± 0.06 | 1.68 ± 0.04 | 1.39 ± 0.05 |
| read noise 0.2 | 0.2 | 1.63 ± 0.07 | 1.60 ± 0.05 | 1.60 ± 0.05 | 1.41 ± 0.05 |
| read 0.2 + write 1 + bounds at 10 | 0.2 | 1.60 ± 0.04 | 1.59 ± 0.04 | 1.64 ± 0.04 | 1.38 ± 0.04 |
| none (fixed gain errors only) | 0.5 | 3.19 ± 0.25 | 2.77 ± 0.13 | 2.48 ± 0.07 | 1.58 ± 0.07 |
| read noise 0.5 | 0.5 | 2.13 ± 0.10 | 2.13 ± 0.08 | 1.94 ± 0.08 | 1.45 ± 0.06 |

Soft bounds, w_max = bound / sqrt(fan-in). Bounded nets: share of weights within 1% of w_max. Nets trained without bounds: share of weights at or beyond it. The output layer has no bound.

| Net | Bound | Weights | RMS weight | w_max | Share |
| --- | --- | --- | --- | --- | --- |
| FF, none (fixed gain errors only) | 10 | layer 1, label rows | 0.2105 | 0.3571 | 6.89% |
| FF, none (fixed gain errors only) | 10 | layer 1, image rows | 0.0380 | 0.3571 | 0.03% |
| FF, none (fixed gain errors only) | 10 | layer 2 | 0.0372 | 0.3162 | 0.01% |
| FF, none (fixed gain errors only) | 10 | layer 3 | 0.0359 | 0.3162 | 0.00% |
| Backprop, none (fixed gain errors only) | 10 | layer 1 | 0.0579 | 0.3571 | 0.01% |
| Backprop, none (fixed gain errors only) | 10 | layer 2 | 0.0572 | 0.3162 | 0.01% |
| Backprop, none (fixed gain errors only) | 10 | layer 3 | 0.0482 | 0.3162 | 0.00% |
| FF, none (fixed gain errors only) | 5 | layer 1, label rows | 0.2105 | 0.1786 | 39.80% |
| FF, none (fixed gain errors only) | 5 | layer 1, image rows | 0.0380 | 0.1786 | 0.19% |
| FF, none (fixed gain errors only) | 5 | layer 2 | 0.0372 | 0.1581 | 0.19% |
| FF, none (fixed gain errors only) | 5 | layer 3 | 0.0359 | 0.1581 | 0.01% |
| Backprop, none (fixed gain errors only) | 5 | layer 1 | 0.0579 | 0.1786 | 1.02% |
| Backprop, none (fixed gain errors only) | 5 | layer 2 | 0.0572 | 0.1581 | 1.59% |
| Backprop, none (fixed gain errors only) | 5 | layer 3 | 0.0482 | 0.1581 | 0.57% |
| FF, soft bounds at 10/sqrt(fan-in) | 10 | layer 1, label rows | 0.1161 | 0.3571 | 0.00% |
| FF, soft bounds at 10/sqrt(fan-in) | 10 | layer 1, image rows | 0.0216 | 0.3571 | 0.00% |
| FF, soft bounds at 10/sqrt(fan-in) | 10 | layer 2 | 0.0161 | 0.3162 | 0.00% |
| FF, soft bounds at 10/sqrt(fan-in) | 10 | layer 3 | 0.0120 | 0.3162 | 0.00% |
| Backprop, soft bounds at 10/sqrt(fan-in) | 10 | layer 1 | 0.0414 | 0.3571 | 0.00% |
| Backprop, soft bounds at 10/sqrt(fan-in) | 10 | layer 2 | 0.0336 | 0.3162 | 0.00% |
| Backprop, soft bounds at 10/sqrt(fan-in) | 10 | layer 3 | 0.0276 | 0.3162 | 0.00% |
| FF, soft bounds at 5/sqrt(fan-in) | 5 | layer 1, label rows | 0.0781 | 0.1786 | 0.04% |
| FF, soft bounds at 5/sqrt(fan-in) | 5 | layer 1, image rows | 0.0177 | 0.1786 | 0.00% |
| FF, soft bounds at 5/sqrt(fan-in) | 5 | layer 2 | 0.0097 | 0.1581 | 0.00% |
| FF, soft bounds at 5/sqrt(fan-in) | 5 | layer 3 | 0.0082 | 0.1581 | 0.00% |
| Backprop, soft bounds at 5/sqrt(fan-in) | 5 | layer 1 | 0.0335 | 0.1786 | 0.00% |
| Backprop, soft bounds at 5/sqrt(fan-in) | 5 | layer 2 | 0.0229 | 0.1581 | 0.00% |
| Backprop, soft bounds at 5/sqrt(fan-in) | 5 | layer 3 | 0.0203 | 0.1581 | 0.00% |

FF goodness levels with exact reads, all test images: mean goodness over the threshold (the layer's width) for the correct label and for the nine wrong ones.

| Trained with | Layer | Mean bias | Correct label | Wrong labels | Gap |
| --- | --- | --- | --- | --- | --- |
| none (fixed gain errors only) | 1 | -0.206 | 1.136 | 0.813 | 0.323 |
| none (fixed gain errors only) | 2 | -0.023 | 1.268 | 0.668 | 0.600 |
| none (fixed gain errors only) | 3 | -0.028 | 1.199 | 0.621 | 0.578 |
| read noise 0.2 | 1 | -0.217 | 1.106 | 0.787 | 0.319 |
| read noise 0.2 | 2 | -0.030 | 1.363 | 0.686 | 0.677 |
| read noise 0.2 | 3 | -0.044 | 1.258 | 0.634 | 0.624 |
| read noise 0.5 | 1 | -0.315 | 0.974 | 0.610 | 0.364 |
| read noise 0.5 | 2 | -0.079 | 1.786 | 0.743 | 1.043 |
| read noise 0.5 | 3 | -0.175 | 1.574 | 0.640 | 0.934 |
| write noise 1 | 1 | -0.210 | 1.131 | 0.812 | 0.319 |
| write noise 1 | 2 | -0.023 | 1.268 | 0.673 | 0.595 |
| write noise 1 | 3 | -0.023 | 1.192 | 0.626 | 0.566 |
| soft bounds at 10/sqrt(fan-in) | 1 | +0.088 | 1.055 | 0.893 | 0.162 |
| soft bounds at 10/sqrt(fan-in) | 2 | +0.027 | 1.130 | 0.817 | 0.313 |
| soft bounds at 10/sqrt(fan-in) | 3 | +0.053 | 1.081 | 0.810 | 0.271 |
| soft bounds at 5/sqrt(fan-in) | 1 | +0.378 | 1.037 | 0.927 | 0.110 |
| soft bounds at 5/sqrt(fan-in) | 2 | +0.072 | 1.060 | 0.903 | 0.157 |
| soft bounds at 5/sqrt(fan-in) | 3 | +0.135 | 1.046 | 0.907 | 0.139 |
| read 0.2 + write 1 + bounds at 10 | 1 | +0.130 | 1.046 | 0.891 | 0.155 |
| read 0.2 + write 1 + bounds at 10 | 2 | +0.027 | 1.132 | 0.857 | 0.275 |
| read 0.2 + write 1 + bounds at 10 | 3 | +0.070 | 1.081 | 0.837 | 0.244 |

Checks: 11 run, all passed
