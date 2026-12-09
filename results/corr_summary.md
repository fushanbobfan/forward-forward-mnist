Correlation of stored and effective hidden weights, backprop trained on the sigma = 1 chips (3 x 1000, seeds 17 to 21, chips 1 and 2): 0.698 to 0.700 over the 10 nets; 1/sqrt(1 + sigma^2) = 0.707 for zero-mean weights. The weights' mean is 0.15 to 0.23 of their standard deviation, which lowers the correlation slightly.

| Seed | Chip | Correlation | abs(mean) / sd per hidden layer |
| --- | --- | --- | --- |
| 17 | 1 | 0.699 | 0.16, 0.20, 0.21 |
| 17 | 2 | 0.699 | 0.16, 0.19, 0.22 |
| 18 | 1 | 0.699 | 0.15, 0.20, 0.21 |
| 18 | 2 | 0.700 | 0.16, 0.19, 0.22 |
| 19 | 1 | 0.698 | 0.16, 0.19, 0.21 |
| 19 | 2 | 0.700 | 0.15, 0.19, 0.22 |
| 20 | 1 | 0.699 | 0.16, 0.19, 0.23 |
| 20 | 2 | 0.699 | 0.16, 0.20, 0.23 |
| 21 | 1 | 0.699 | 0.16, 0.19, 0.21 |
| 21 | 2 | 0.699 | 0.16, 0.19, 0.22 |
