Test error (%) on chip 1 (sigma = 0.5 gain errors), 3 x 1000 nets trained on the chip, seed 17. Clean nets: FF 1.47 (goodness), backprop 1.50.

| Device effects | FF, goodness test | FF, softmax test | Backprop, chip-unaware backward |
| --- | --- | --- | --- |
| none (fixed gain errors only) | 1.56 | 1.55 | 1.39 |
| read noise 0.2 | 1.72 | 1.54 | 1.36 |
| read noise 0.5 | 2.24 | 1.92 | 1.49 |
| write noise 1 | 1.63 | 1.56 | 1.47 |
| soft bounds at 10/sqrt(fan-in) | 1.46 | 1.54 | 1.32 |
| soft bounds at 5/sqrt(fan-in) | 1.78 | 2.23 | 1.33 |
| read 0.2 + write 1 + bounds at 10 | 1.65 | 1.66 | 1.39 |
