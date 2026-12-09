Test error (%) measured on each simulated chip. Clean nets (sigma = 0, seed 17): FF 1.47 (goodness), backprop 1.50.

| Method | σ = 0.5, chip 1 | σ = 0.5, chip 2 | σ = 1, chip 1 | σ = 1, chip 2 |
| --- | --- | --- | --- | --- |
| FF trained offline, goodness test (mean of 3 seeds) | 2.46 | 2.52 | 20.46 | 25.01 |
| FF trained offline, softmax test (mean of 3 seeds) | 2.05 | 2.06 | 7.78 | 10.21 |
| Backprop trained offline (mean of 3 seeds) | 1.61 | 1.58 | 2.32 | 2.52 |
| FF trained on the chip, goodness test | 1.56 | 1.48 | 1.68 | 1.71 |
| FF trained on the chip, softmax test | 1.55 | 1.51 | 1.63 | 1.70 |
| Backprop trained on the chip, backward through the stored weights | 1.39 | 1.49 | 1.57 | 1.48 |
| Backprop trained on the chip, backward through the true chip (upper bound) | 1.55 | 1.50 | 1.45 | 1.42 |
