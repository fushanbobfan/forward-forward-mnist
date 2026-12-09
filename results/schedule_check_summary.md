FF on backprop's 20-epoch schedule (same schedule shape, scaled) against the 60-epoch runs and backprop. Mean ± standard deviation over seeds 17 to 19.

| Size | Run | Training MACs | Validation error (%) | Test error (%) | Seeds |
| --- | --- | --- | --- | --- | --- |
| 3x1000 | FF, 20 epochs, goodness test | 14.0T | 1.80 ± 0.07 | 1.68 ± 0.05 | 3 |
| 3x1000 | FF, 20 epochs, softmax test | 14.0T | 1.80 ± 0.10 | 1.64 ± 0.09 | 3 |
| 3x1000 | FF, 60 epochs, goodness test | 41.9T | 1.67 ± 0.04 | 1.51 ± 0.03 | 3 |
| 3x1000 | FF, 60 epochs, softmax test | 41.9T | 1.75 ± 0.06 | 1.52 ± 0.06 | 3 |
| 3x1000 | Backprop, 20 epochs | 7.6T | 1.61 ± 0.04 | 1.42 ± 0.07 | 3 |
| 4x2000 | FF, 20 epochs, goodness test | 68.0T | 1.73 ± 0.07 | 1.62 ± 0.07 | 3 |
| 4x2000 | FF, 20 epochs, softmax test | 68.0T | 1.81 ± 0.13 | 1.54 ± 0.05 | 3 |
| 4x2000 | FF, 60 epochs, goodness test | 203.9T | 1.55 ± 0.04 | 1.46 ± 0.04 | 3 |
| 4x2000 | FF, 60 epochs, softmax test | 203.9T | 1.79 ± 0.15 | 1.57 ± 0.06 | 3 |
| 4x2000 | Backprop, 20 epochs | 39.2T | 1.65 ± 0.12 | 1.36 ± 0.12 | 3 |

check: PASS, all runs present
