| Bench | Shape/type | Batch | Variant | A median ms | B median ms | B/A | Spread A / B | Verdict |
|---|---|---|---|---|---|---|---|---|
| decode-batch | Q4_K 11008x2048 | 1 | decode-batch | 1.303 | 1.339 | 1.027 | 31% / 18% | NOISY |
| decode-batch | Q4_K 11008x2048 | 1 | gemm | 4.320 | 5.032 | 1.165 | 18% / 33% | NOISY |
| decode-batch | Q4_K 11008x2048 | 1 | single-calls | 1.233 | 1.273 | 1.033 | 30% / 20% | NOISY |
| decode-batch | Q4_K 11008x2048 | 2 | decode-batch | 2.319 | 2.405 | 1.037 | 49% / 15% | NOISY |
| decode-batch | Q4_K 11008x2048 | 2 | gemm | 4.375 | 5.142 | 1.175 | 38% / 18% | NOISY |
| decode-batch | Q4_K 11008x2048 | 2 | single-calls | 2.551 | 2.672 | 1.047 | 76% / 20% | NOISY |
| decode-batch | Q4_K 11008x2048 | 4 | decode-batch | 4.851 | 4.900 | 1.010 | 20% / 19% | NOISY |
| decode-batch | Q4_K 11008x2048 | 4 | gemm | 4.314 | 4.994 | 1.157 | 34% / 16% | NOISY |
| decode-batch | Q4_K 11008x2048 | 4 | single-calls | 5.008 | 5.106 | 1.020 | 20% / 14% | NOISY |
| decode-batch | Q4_K 11008x2048 | 8 | decode-batch | 9.278 | 9.870 | 1.064 | 16% / 28% | NOISY |
| decode-batch | Q4_K 11008x2048 | 8 | gemm | 6.272 | 6.678 | 1.065 | 10% / 14% | FAIL |
| decode-batch | Q4_K 11008x2048 | 8 | single-calls | 9.945 | 10.622 | 1.068 | 15% / 20% | NOISY |
| decode-batch | Q4_K 2048x2048 | 1 | decode-batch | 0.288 | 0.314 | 1.089 | 46% / 34% | NOISY |
| decode-batch | Q4_K 2048x2048 | 1 | gemm | 0.702 | 0.840 | 1.196 | 24% / 29% | NOISY |
| decode-batch | Q4_K 2048x2048 | 1 | single-calls | 0.285 | 0.303 | 1.065 | 114% / 38% | NOISY |
| decode-batch | Q4_K 2048x2048 | 2 | decode-batch | 0.517 | 0.561 | 1.084 | 16% / 33% | NOISY |
| decode-batch | Q4_K 2048x2048 | 2 | gemm | 0.734 | 0.968 | 1.318 | 28% / 29% | NOISY |
| decode-batch | Q4_K 2048x2048 | 2 | single-calls | 0.582 | 0.633 | 1.087 | 28% / 49% | NOISY |
| decode-batch | Q4_K 2048x2048 | 4 | decode-batch | 0.964 | 1.083 | 1.123 | 34% / 22% | NOISY |
| decode-batch | Q4_K 2048x2048 | 4 | gemm | 0.786 | 0.941 | 1.197 | 50% / 27% | NOISY |
| decode-batch | Q4_K 2048x2048 | 4 | single-calls | 1.193 | 1.279 | 1.072 | 49% / 25% | NOISY |
| decode-batch | Q4_K 2048x2048 | 8 | decode-batch | 1.927 | 2.084 | 1.081 | 14% / 21% | NOISY |
| decode-batch | Q4_K 2048x2048 | 8 | gemm | 1.100 | 1.354 | 1.231 | 22% / 62% | NOISY |
| decode-batch | Q4_K 2048x2048 | 8 | single-calls | 2.456 | 2.542 | 1.035 | 26% / 27% | NOISY |
| decode-batch | Q4_K 5632x2048 | 1 | decode-batch | 0.675 | 0.758 | 1.123 | 23% / 38% | NOISY |
| decode-batch | Q4_K 5632x2048 | 1 | gemm | 1.777 | 2.292 | 1.290 | 55% / 25% | NOISY |
| decode-batch | Q4_K 5632x2048 | 1 | single-calls | 0.718 | 0.749 | 1.042 | 51% / 31% | NOISY |
| decode-batch | Q4_K 5632x2048 | 2 | decode-batch | 1.254 | 1.396 | 1.114 | 17% / 16% | NOISY |
| decode-batch | Q4_K 5632x2048 | 2 | gemm | 1.823 | 2.329 | 1.278 | 27% / 33% | NOISY |
| decode-batch | Q4_K 5632x2048 | 2 | single-calls | 1.379 | 1.440 | 1.044 | 18% / 19% | NOISY |
| decode-batch | Q4_K 5632x2048 | 4 | decode-batch | 2.542 | 2.665 | 1.048 | 21% / 18% | NOISY |
| decode-batch | Q4_K 5632x2048 | 4 | gemm | 1.855 | 2.305 | 1.242 | 41% / 18% | NOISY |
| decode-batch | Q4_K 5632x2048 | 4 | single-calls | 2.668 | 2.916 | 1.093 | 36% / 15% | NOISY |
| decode-batch | Q4_K 5632x2048 | 8 | decode-batch | 5.141 | 5.172 | 1.006 | 15% / 26% | NOISY |
| decode-batch | Q4_K 5632x2048 | 8 | gemm | 2.862 | 3.438 | 1.201 | 24% / 17% | NOISY |
| decode-batch | Q4_K 5632x2048 | 8 | single-calls | 5.402 | 5.602 | 1.037 | 18% / 33% | NOISY |
| decode-batch | Q6_K 2048x11008 | 1 | decode-batch | 2.695 | 3.146 | 1.167 | 25% / 18% | NOISY |
| decode-batch | Q6_K 2048x11008 | 1 | gemm | 6.132 | 5.551 | 0.905 | 25% / 17% | NOISY |
| decode-batch | Q6_K 2048x11008 | 1 | single-calls | 2.409 | 2.788 | 1.157 | 21% / 16% | NOISY |
| decode-batch | Q6_K 2048x11008 | 2 | decode-batch | 5.296 | 6.191 | 1.169 | 19% / 16% | NOISY |
| decode-batch | Q6_K 2048x11008 | 2 | gemm | 6.158 | 6.080 | 0.987 | 20% / 25% | NOISY |
| decode-batch | Q6_K 2048x11008 | 2 | single-calls | 4.806 | 5.567 | 1.159 | 13% / 22% | NOISY |
| decode-batch | Q6_K 2048x11008 | 4 | decode-batch | 10.510 | 12.369 | 1.177 | 25% / 18% | NOISY |
| decode-batch | Q6_K 2048x11008 | 4 | gemm | 6.334 | 5.656 | 0.893 | 32% / 20% | NOISY |
| decode-batch | Q6_K 2048x11008 | 4 | single-calls | 10.177 | 11.333 | 1.114 | 26% / 13% | NOISY |
| decode-batch | Q6_K 2048x11008 | 8 | decode-batch | 22.041 | 24.214 | 1.099 | 33% / 9% | NOISY |
| decode-batch | Q6_K 2048x11008 | 8 | gemm | 9.180 | 8.735 | 0.952 | 19% / 16% | NOISY |
| decode-batch | Q6_K 2048x11008 | 8 | single-calls | 20.688 | 22.319 | 1.079 | 17% / 13% | NOISY |
| decode-batch | Q6_K 2048x5632 | 1 | decode-batch | 1.484 | 1.747 | 1.177 | 34% / 13% | NOISY |
| decode-batch | Q6_K 2048x5632 | 1 | gemm | 2.907 | 2.965 | 1.020 | 31% / 24% | NOISY |
| decode-batch | Q6_K 2048x5632 | 1 | single-calls | 1.338 | 1.443 | 1.078 | 22% / 17% | NOISY |
| decode-batch | Q6_K 2048x5632 | 2 | decode-batch | 2.800 | 3.289 | 1.175 | 34% / 20% | NOISY |
| decode-batch | Q6_K 2048x5632 | 2 | gemm | 3.005 | 3.159 | 1.051 | 33% / 14% | NOISY |
| decode-batch | Q6_K 2048x5632 | 2 | single-calls | 2.601 | 3.016 | 1.160 | 25% / 18% | NOISY |
| decode-batch | Q6_K 2048x5632 | 4 | decode-batch | 5.627 | 6.566 | 1.167 | 22% / 9% | NOISY |
| decode-batch | Q6_K 2048x5632 | 4 | gemm | 3.076 | 3.053 | 0.993 | 35% / 28% | NOISY |
| decode-batch | Q6_K 2048x5632 | 4 | single-calls | 5.026 | 6.072 | 1.208 | 28% / 16% | NOISY |
| decode-batch | Q6_K 2048x5632 | 8 | decode-batch | 11.054 | 12.688 | 1.148 | 17% / 16% | NOISY |
| decode-batch | Q6_K 2048x5632 | 8 | gemm | 4.685 | 4.826 | 1.030 | 14% / 21% | NOISY |
| decode-batch | Q6_K 2048x5632 | 8 | single-calls | 10.605 | 11.804 | 1.113 | 26% / 24% | NOISY |
| float-path |  |  | type 12 float activation | 3.130 | 3.105 | 0.992 | 45% / 22% | NOISY |
| float-path |  |  | type 12 integer decode | 0.687 | 0.622 | 0.905 | 85% / 59% | NOISY |
| float-path |  |  | type 12 lora transposed | 2.989 | 2.943 | 0.985 | 52% / 72% | NOISY |
| float-path |  |  | type 14 float activation | 4.767 | 4.622 | 0.970 | 35% / 21% | NOISY |
| float-path |  |  | type 14 integer decode | 1.222 | 1.306 | 1.069 | 54% / 29% | NOISY |
| float-path |  |  | type 14 lora transposed | 5.324 | 5.380 | 1.010 | 56% / 88% | NOISY |
| prefill | Q4_K | 128 | a-float-ws | 285.630 | 249.210 | 0.872 | 32% / 19% | NOISY |
| prefill | Q4_K | 128 | b-float-split4 | 215.210 | 202.890 | 0.943 | 22% / 20% | reported |
| prefill | Q4_K | 128 | c-int-scalar | 292.330 | 297.740 | 1.019 | 26% / 12% | reported |
| prefill | Q4_K | 128 | d-int-gemm | 51.750 | 71.330 | 1.378 | 65% / 37% | NOISY |
| prefill | Q4_K | 741 | a-float-ws | 1590.370 | 1620.120 | 1.019 | 45% / 11% | NOISY |
| prefill | Q4_K | 741 | b-float-split4 | 1386.170 | 1361.440 | 0.982 | 63% / 21% | reported |
| prefill | Q4_K | 741 | c-int-scalar | 1647.350 | 1580.260 | 0.959 | 14% / 7% | reported |
| prefill | Q4_K | 741 | d-int-gemm | 286.430 | 282.610 | 0.987 | 46% / 13% | NOISY |
| prefill | Q5_K | 128 | a-float-ws | 272.560 | 239.840 | 0.880 | 33% / 10% | NOISY |
| prefill | Q5_K | 128 | d-int-gemm | 50.820 | 50.210 | 0.988 | 10% / 14% | PASS |
| prefill | Q5_K | 741 | a-float-ws | 1717.180 | 1622.970 | 0.945 | 19% / 7% | NOISY |
| prefill | Q5_K | 741 | d-int-gemm | 293.170 | 275.350 | 0.939 | 14% / 10% | PASS |
| prefill | Q6_K | 128 | a-float-per-row | 897.130 | 911.730 | 1.016 | 18% / 14% | NOISY |
| prefill | Q6_K | 128 | d-int-gemm | 78.120 | 69.040 | 0.884 | 17% / 10% | NOISY |
| prefill | Q6_K | 741 | a-float-per-row | 5265.140 | 5329.830 | 1.012 | 10% / 3% | PASS |
| prefill | Q6_K | 741 | d-int-gemm | 426.440 | 405.980 | 0.952 | 26% / 13% | NOISY |

scored 4, failed 1, noisy 74 (threshold B/A <= 1.05; spread > 15% is NOISY)
