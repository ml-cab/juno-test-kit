| Bench | Shape/type | Batch | Variant | A median ms | B median ms | B/A | Spread A / B | Verdict |
|---|---|---|---|---|---|---|---|---|
| decode-batch | Q4_K 11008x2048 | 1 | decode-batch | 1.306 | 1.305 | 1.000 | 24% / 47% | NOISY |
| decode-batch | Q4_K 11008x2048 | 1 | gemm | 4.734 | 3.564 | 0.753 | 25% / 18% | NOISY |
| decode-batch | Q4_K 11008x2048 | 1 | single-calls | 1.315 | 1.378 | 1.048 | 27% / 20% | NOISY |
| decode-batch | Q4_K 11008x2048 | 2 | decode-batch | 2.520 | 2.499 | 0.992 | 22% / 17% | NOISY |
| decode-batch | Q4_K 11008x2048 | 2 | gemm | 4.677 | 3.563 | 0.762 | 17% / 38% | NOISY |
| decode-batch | Q4_K 11008x2048 | 2 | single-calls | 2.567 | 2.529 | 0.985 | 24% / 28% | NOISY |
| decode-batch | Q4_K 11008x2048 | 4 | decode-batch | 4.866 | 5.012 | 1.030 | 39% / 18% | NOISY |
| decode-batch | Q4_K 11008x2048 | 4 | gemm | 4.838 | 3.582 | 0.740 | 30% / 22% | NOISY |
| decode-batch | Q4_K 11008x2048 | 4 | single-calls | 5.501 | 5.184 | 0.942 | 28% / 19% | NOISY |
| decode-batch | Q4_K 11008x2048 | 8 | decode-batch | 9.507 | 10.020 | 1.054 | 40% / 11% | NOISY |
| decode-batch | Q4_K 11008x2048 | 8 | gemm | 6.549 | 5.374 | 0.821 | 21% / 25% | NOISY |
| decode-batch | Q4_K 11008x2048 | 8 | single-calls | 10.798 | 10.533 | 0.975 | 24% / 15% | NOISY |
| decode-batch | Q4_K 2048x2048 | 1 | decode-batch | 0.359 | 0.304 | 0.849 | 40% / 29% | NOISY |
| decode-batch | Q4_K 2048x2048 | 1 | gemm | 0.795 | 0.707 | 0.888 | 32% / 22% | NOISY |
| decode-batch | Q4_K 2048x2048 | 1 | single-calls | 0.353 | 0.314 | 0.890 | 34% / 41% | NOISY |
| decode-batch | Q4_K 2048x2048 | 2 | decode-batch | 0.614 | 0.615 | 1.002 | 26% / 43% | NOISY |
| decode-batch | Q4_K 2048x2048 | 2 | gemm | 0.873 | 0.774 | 0.886 | 42% / 33% | NOISY |
| decode-batch | Q4_K 2048x2048 | 2 | single-calls | 0.671 | 0.628 | 0.936 | 39% / 42% | NOISY |
| decode-batch | Q4_K 2048x2048 | 4 | decode-batch | 1.081 | 1.023 | 0.947 | 25% / 13% | NOISY |
| decode-batch | Q4_K 2048x2048 | 4 | gemm | 0.904 | 0.809 | 0.895 | 34% / 22% | NOISY |
| decode-batch | Q4_K 2048x2048 | 4 | single-calls | 1.330 | 1.263 | 0.950 | 42% / 24% | NOISY |
| decode-batch | Q4_K 2048x2048 | 8 | decode-batch | 2.181 | 1.995 | 0.915 | 21% / 12% | NOISY |
| decode-batch | Q4_K 2048x2048 | 8 | gemm | 1.259 | 1.140 | 0.906 | 38% / 24% | NOISY |
| decode-batch | Q4_K 2048x2048 | 8 | single-calls | 2.850 | 2.484 | 0.871 | 48% / 29% | NOISY |
| decode-batch | Q4_K 5632x2048 | 1 | decode-batch | 0.768 | 0.698 | 0.909 | 32% / 31% | NOISY |
| decode-batch | Q4_K 5632x2048 | 1 | gemm | 1.967 | 1.689 | 0.859 | 47% / 14% | NOISY |
| decode-batch | Q4_K 5632x2048 | 1 | single-calls | 0.703 | 0.683 | 0.972 | 42% / 17% | NOISY |
| decode-batch | Q4_K 5632x2048 | 2 | decode-batch | 1.392 | 1.324 | 0.951 | 24% / 61% | NOISY |
| decode-batch | Q4_K 5632x2048 | 2 | gemm | 2.115 | 1.941 | 0.918 | 24% / 45% | NOISY |
| decode-batch | Q4_K 5632x2048 | 2 | single-calls | 1.537 | 1.370 | 0.891 | 29% / 44% | NOISY |
| decode-batch | Q4_K 5632x2048 | 4 | decode-batch | 2.653 | 2.534 | 0.955 | 23% / 19% | NOISY |
| decode-batch | Q4_K 5632x2048 | 4 | gemm | 2.121 | 1.800 | 0.849 | 32% / 24% | NOISY |
| decode-batch | Q4_K 5632x2048 | 4 | single-calls | 2.942 | 2.820 | 0.959 | 21% / 31% | NOISY |
| decode-batch | Q4_K 5632x2048 | 8 | decode-batch | 5.445 | 5.294 | 0.972 | 26% / 14% | NOISY |
| decode-batch | Q4_K 5632x2048 | 8 | gemm | 3.143 | 2.817 | 0.896 | 26% / 18% | NOISY |
| decode-batch | Q4_K 5632x2048 | 8 | single-calls | 5.536 | 5.721 | 1.034 | 42% / 20% | NOISY |
| decode-batch | Q5_K 2048x2048 | 1 | decode-batch | 0.684 | 0.658 | 0.963 | 18% / 21% | NOISY |
| decode-batch | Q5_K 2048x2048 | 1 | gemm | 1.139 | 1.042 | 0.916 | 19% / 21% | NOISY |
| decode-batch | Q5_K 2048x2048 | 1 | single-calls | 0.712 | 0.644 | 0.905 | 21% / 16% | NOISY |
| decode-batch | Q5_K 2048x2048 | 2 | decode-batch | 1.359 | 1.205 | 0.887 | 26% / 25% | NOISY |
| decode-batch | Q5_K 2048x2048 | 2 | gemm | 1.272 | 1.230 | 0.967 | 16% / 24% | NOISY |
| decode-batch | Q5_K 2048x2048 | 2 | single-calls | 1.371 | 1.288 | 0.939 | 22% / 10% | NOISY |
| decode-batch | Q5_K 2048x2048 | 4 | decode-batch | 2.603 | 2.394 | 0.920 | 15% / 25% | NOISY |
| decode-batch | Q5_K 2048x2048 | 4 | gemm | 1.194 | 1.146 | 0.960 | 16% / 22% | NOISY |
| decode-batch | Q5_K 2048x2048 | 4 | single-calls | 2.779 | 2.581 | 0.929 | 29% / 21% | NOISY |
| decode-batch | Q5_K 2048x2048 | 8 | decode-batch | 5.050 | 4.646 | 0.920 | 11% / 29% | NOISY |
| decode-batch | Q5_K 2048x2048 | 8 | gemm | 1.551 | 1.597 | 1.029 | 22% / 44% | NOISY |
| decode-batch | Q5_K 2048x2048 | 8 | single-calls | 5.561 | 5.456 | 0.981 | 20% / 37% | NOISY |
| decode-batch | Q6_K 2048x11008 | 1 | decode-batch | 2.819 | 2.928 | 1.039 | 18% / 49% | NOISY |
| decode-batch | Q6_K 2048x11008 | 1 | gemm | 6.601 | 6.208 | 0.940 | 21% / 26% | NOISY |
| decode-batch | Q6_K 2048x11008 | 1 | single-calls | 2.659 | 2.798 | 1.052 | 21% / 32% | NOISY |
| decode-batch | Q6_K 2048x11008 | 2 | decode-batch | 5.582 | 5.621 | 1.007 | 19% / 21% | NOISY |
| decode-batch | Q6_K 2048x11008 | 2 | gemm | 6.651 | 5.879 | 0.884 | 22% / 21% | NOISY |
| decode-batch | Q6_K 2048x11008 | 2 | single-calls | 5.031 | 5.487 | 1.091 | 12% / 21% | NOISY |
| decode-batch | Q6_K 2048x11008 | 4 | decode-batch | 11.078 | 11.108 | 1.003 | 19% / 16% | NOISY |
| decode-batch | Q6_K 2048x11008 | 4 | gemm | 6.507 | 5.787 | 0.889 | 20% / 15% | NOISY |
| decode-batch | Q6_K 2048x11008 | 4 | single-calls | 10.173 | 11.196 | 1.101 | 13% / 11% | FAIL |
| decode-batch | Q6_K 2048x11008 | 8 | decode-batch | 22.806 | 22.004 | 0.965 | 20% / 13% | NOISY |
| decode-batch | Q6_K 2048x11008 | 8 | gemm | 9.534 | 9.121 | 0.957 | 19% / 17% | NOISY |
| decode-batch | Q6_K 2048x11008 | 8 | single-calls | 21.273 | 21.898 | 1.029 | 15% / 11% | NOISY |
| decode-batch | Q6_K 2048x5632 | 1 | decode-batch | 1.672 | 1.461 | 0.874 | 43% / 35% | NOISY |
| decode-batch | Q6_K 2048x5632 | 1 | gemm | 3.289 | 2.830 | 0.860 | 49% / 17% | NOISY |
| decode-batch | Q6_K 2048x5632 | 1 | single-calls | 1.367 | 1.380 | 1.009 | 53% / 14% | NOISY |
| decode-batch | Q6_K 2048x5632 | 2 | decode-batch | 3.265 | 2.823 | 0.865 | 33% / 22% | NOISY |
| decode-batch | Q6_K 2048x5632 | 2 | gemm | 3.349 | 2.950 | 0.881 | 37% / 22% | NOISY |
| decode-batch | Q6_K 2048x5632 | 2 | single-calls | 2.870 | 2.983 | 1.039 | 41% / 22% | NOISY |
| decode-batch | Q6_K 2048x5632 | 4 | decode-batch | 6.036 | 5.660 | 0.938 | 34% / 17% | NOISY |
| decode-batch | Q6_K 2048x5632 | 4 | gemm | 3.381 | 2.909 | 0.860 | 36% / 22% | NOISY |
| decode-batch | Q6_K 2048x5632 | 4 | single-calls | 5.854 | 5.704 | 0.974 | 25% / 12% | NOISY |
| decode-batch | Q6_K 2048x5632 | 8 | decode-batch | 11.413 | 11.341 | 0.994 | 39% / 12% | NOISY |
| decode-batch | Q6_K 2048x5632 | 8 | gemm | 4.984 | 4.479 | 0.899 | 45% / 17% | NOISY |
| decode-batch | Q6_K 2048x5632 | 8 | single-calls | 10.963 | 11.202 | 1.022 | 55% / 16% | NOISY |
| decode-batch | Q8_0 2048x2048 | 1 | decode-batch | 0.598 | 0.350 | 0.585 | 29% / 36% | NOISY |
| decode-batch | Q8_0 2048x2048 | 1 | gemm | 1.104 | 0.912 | 0.826 | 17% / 20% | NOISY |
| decode-batch | Q8_0 2048x2048 | 1 | single-calls | 0.657 | 0.336 | 0.511 | 32% / 24% | NOISY |
| decode-batch | Q8_0 2048x2048 | 2 | decode-batch | 1.198 | 0.625 | 0.522 | 20% / 28% | NOISY |
| decode-batch | Q8_0 2048x2048 | 2 | gemm | 1.108 | 0.967 | 0.873 | 19% / 20% | NOISY |
| decode-batch | Q8_0 2048x2048 | 2 | single-calls | 1.275 | 0.685 | 0.537 | 34% / 22% | NOISY |
| decode-batch | Q8_0 2048x2048 | 4 | decode-batch | 2.231 | 1.167 | 0.523 | 17% / 18% | NOISY |
| decode-batch | Q8_0 2048x2048 | 4 | gemm | 1.142 | 0.975 | 0.854 | 17% / 40% | NOISY |
| decode-batch | Q8_0 2048x2048 | 4 | single-calls | 2.571 | 1.413 | 0.550 | 25% / 20% | NOISY |
| decode-batch | Q8_0 2048x2048 | 8 | decode-batch | 4.426 | 2.391 | 0.540 | 11% / 18% | NOISY |
| decode-batch | Q8_0 2048x2048 | 8 | gemm | 1.804 | 1.742 | 0.966 | 16% / 41% | NOISY |
| decode-batch | Q8_0 2048x2048 | 8 | single-calls | 5.079 | 2.825 | 0.556 | 25% / 30% | NOISY |
| float-path |  |  | type 12 float activation | 3.164 | 3.438 | 1.087 | 28% / 22% | NOISY |
| float-path |  |  | type 12 integer decode | 0.662 | 0.689 | 1.041 | 69% / 102% | NOISY |
| float-path |  |  | type 12 lora transposed | 3.206 | 3.197 | 0.997 | 24% / 39% | NOISY |
| float-path |  |  | type 14 float activation | 4.809 | 5.013 | 1.042 | 32% / 29% | NOISY |
| float-path |  |  | type 14 integer decode | 1.264 | 1.369 | 1.083 | 19% / 51% | NOISY |
| float-path |  |  | type 14 lora transposed | 5.343 | 5.338 | 0.999 | 47% / 81% | NOISY |
| prefill | Q4_K | 128 | a-float-ws | 267.700 | 259.760 | 0.970 | 32% / 10% | NOISY |
| prefill | Q4_K | 128 | b-float-split4 | 215.250 | 210.100 | 0.976 | 31% / 20% | reported |
| prefill | Q4_K | 128 | c-int-scalar | 291.200 | 291.680 | 1.002 | 27% / 17% | reported |
| prefill | Q4_K | 128 | d-int-gemm | 50.010 | 49.720 | 0.994 | 77% / 52% | NOISY |
| prefill | Q4_K | 741 | a-float-ws | 1643.620 | 1632.590 | 0.993 | 16% / 24% | NOISY |
| prefill | Q4_K | 741 | b-float-split4 | 1382.670 | 1448.430 | 1.048 | 15% / 28% | reported |
| prefill | Q4_K | 741 | c-int-scalar | 1712.300 | 1744.830 | 1.019 | 10% / 16% | reported |
| prefill | Q4_K | 741 | d-int-gemm | 288.150 | 306.920 | 1.065 | 21% / 21% | NOISY |
| prefill | Q5_K | 128 | a-float-ws | 257.330 | 271.490 | 1.055 | 19% / 19% | NOISY |
| prefill | Q5_K | 128 | d-int-gemm | 50.290 | 54.300 | 1.080 | 17% / 31% | NOISY |
| prefill | Q5_K | 741 | a-float-ws | 1637.790 | 1747.100 | 1.067 | 19% / 18% | NOISY |
| prefill | Q5_K | 741 | d-int-gemm | 287.100 | 304.510 | 1.061 | 30% / 17% | NOISY |
| prefill | Q6_K | 128 | a-float-per-row | 945.440 | 999.010 | 1.057 | 13% / 8% | FAIL |
| prefill | Q6_K | 128 | d-int-gemm | 76.690 | 75.190 | 0.980 | 18% / 12% | NOISY |
| prefill | Q6_K | 741 | a-float-per-row | 5303.050 | 5761.620 | 1.086 | 5% / 12% | FAIL |
| prefill | Q6_K | 741 | d-int-gemm | 419.060 | 428.990 | 1.024 | 7% / 17% | NOISY |

scored 3, failed 3, noisy 99 (threshold B/A <= 1.05; spread > 15% is NOISY)
