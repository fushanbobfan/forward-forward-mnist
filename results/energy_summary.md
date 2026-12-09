# Energy of one training run (seed 17), from the RAPL counters

Machine: AMD64 Family 26 Model 112 Stepping 0, AuthenticAMD, 32 logical CPUs, 16 threads per run; Windows power scheme: 27fa6203-3987-4dcc-918d-748559d549ec (performance). Net energy is the run's energy minus the mean idle power of the 120 s before and after it, times the run's length.

| Run | Minutes | Package net (kJ) | Cores net (kJ) | Package gross (kJ) | Idle package (W) | Other CPU use | Same test errors |
| --- | --- | --- | --- | --- | --- | --- | --- |
| bp_3x1000 | 1.80 | 1.6 | 1.9 | 3.5 | 18.0 | 15.2% | True |
| ff_3x1000 | 9.76 | 8.9 | 10.7 | 19.5 | 18.1 | 15.4% | True |
| bp_4x2000 | 6.72 | 7.3 | 7.8 | 14.6 | 18.1 | 16.7% | True |
| ff_4x2000 | 34.55 | 37.6 | 40.4 | 74.9 | 18.0 | 16.4% | True |

- 3x1000: FF over backprop, package net energy 5.74 times, cores 5.69 times, run time 5.43 times.

- 4x2000: FF over backprop, package net energy 5.18 times, cores 5.17 times, run time 5.14 times.
