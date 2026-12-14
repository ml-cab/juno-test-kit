| Bench | Shape/type | Batch | Variant | A median ms | B median ms | B/A | Spread A / B | Verdict |
|---|---|---|---|---|---|---|---|---|
| decode-batch | Q4_K 11008x2048 | 1 | decode-batch | 1.147 | 1.167 | 1.017 | 9% / 13% | PASS |
| decode-batch | Q4_K 11008x2048 | 1 | gemm | 3.849 | 2.954 | 0.767 | 6% / 6% | PASS |
| decode-batch | Q4_K 11008x2048 | 1 | single-calls | 1.131 | 1.158 | 1.023 | 17% / 1% | NOISY |
| decode-batch | Q4_K 11008x2048 | 2 | decode-batch | 2.235 | 2.278 | 1.019 | 14% / 6% | PASS |
| decode-batch | Q4_K 11008x2048 | 2 | gemm | 3.864 | 2.963 | 0.767 | 10% / 11% | PASS |
| decode-batch | Q4_K 11008x2048 | 2 | single-calls | 2.274 | 2.318 | 1.019 | 15% / 10% | NOISY |
| decode-batch | Q4_K 11008x2048 | 4 | decode-batch | 4.449 | 4.683 | 1.052 | 8% / 6% | FAIL |
| decode-batch | Q4_K 11008x2048 | 4 | gemm | 3.885 | 2.960 | 0.762 | 9% / 11% | PASS |
| decode-batch | Q4_K 11008x2048 | 4 | single-calls | 4.551 | 4.642 | 1.020 | 7% / 1% | PASS |
| decode-batch | Q4_K 11008x2048 | 8 | decode-batch | 8.921 | 9.261 | 1.038 | 5% / 5% | PASS |
| decode-batch | Q4_K 11008x2048 | 8 | gemm | 5.614 | 4.724 | 0.841 | 3% / 12% | PASS |
| decode-batch | Q4_K 11008x2048 | 8 | single-calls | 9.227 | 9.361 | 1.015 | 6% / 6% | PASS |
| decode-batch | Q4_K 2048x2048 | 1 | decode-batch | 0.239 | 0.248 | 1.036 | 27% / 13% | NOISY |
| decode-batch | Q4_K 2048x2048 | 1 | gemm | 0.641 | 0.617 | 0.963 | 10% / 14% | PASS |
| decode-batch | Q4_K 2048x2048 | 1 | single-calls | 0.237 | 0.248 | 1.049 | 24% / 26% | NOISY |
| decode-batch | Q4_K 2048x2048 | 2 | decode-batch | 0.473 | 0.482 | 1.019 | 14% / 12% | PASS |
| decode-batch | Q4_K 2048x2048 | 2 | gemm | 0.643 | 0.623 | 0.969 | 13% / 15% | PASS |
| decode-batch | Q4_K 2048x2048 | 2 | single-calls | 0.486 | 0.488 | 1.003 | 20% / 21% | NOISY |
| decode-batch | Q4_K 2048x2048 | 4 | decode-batch | 0.931 | 0.955 | 1.026 | 6% / 10% | PASS |
| decode-batch | Q4_K 2048x2048 | 4 | gemm | 0.654 | 0.631 | 0.965 | 16% / 21% | NOISY |
| decode-batch | Q4_K 2048x2048 | 4 | single-calls | 1.025 | 0.993 | 0.968 | 13% / 29% | NOISY |
| decode-batch | Q4_K 2048x2048 | 8 | decode-batch | 1.823 | 1.871 | 1.026 | 5% / 5% | PASS |
| decode-batch | Q4_K 2048x2048 | 8 | gemm | 0.987 | 0.996 | 1.009 | 9% / 13% | PASS |
| decode-batch | Q4_K 2048x2048 | 8 | single-calls | 1.963 | 1.974 | 1.006 | 8% / 7% | PASS |
| decode-batch | Q4_K 5632x2048 | 1 | decode-batch | 0.621 | 0.628 | 1.010 | 5% / 8% | PASS |
| decode-batch | Q4_K 5632x2048 | 1 | gemm | 1.657 | 1.621 | 0.978 | 9% / 11% | PASS |
| decode-batch | Q4_K 5632x2048 | 1 | single-calls | 0.613 | 0.626 | 1.022 | 8% / 15% | NOISY |
| decode-batch | Q4_K 5632x2048 | 2 | decode-batch | 1.193 | 1.215 | 1.019 | 11% / 10% | PASS |
| decode-batch | Q4_K 5632x2048 | 2 | gemm | 1.637 | 1.634 | 0.998 | 10% / 14% | PASS |
| decode-batch | Q4_K 5632x2048 | 2 | single-calls | 1.229 | 1.260 | 1.025 | 13% / 2% | PASS |
| decode-batch | Q4_K 5632x2048 | 4 | decode-batch | 2.363 | 2.412 | 1.021 | 3% / 4% | PASS |
| decode-batch | Q4_K 5632x2048 | 4 | gemm | 1.699 | 1.637 | 0.963 | 13% / 10% | PASS |
| decode-batch | Q4_K 5632x2048 | 4 | single-calls | 2.444 | 2.513 | 1.028 | 4% / 6% | PASS |
| decode-batch | Q4_K 5632x2048 | 8 | decode-batch | 4.733 | 4.840 | 1.023 | 6% / 6% | PASS |
| decode-batch | Q4_K 5632x2048 | 8 | gemm | 2.571 | 2.575 | 1.002 | 16% / 14% | NOISY |
| decode-batch | Q4_K 5632x2048 | 8 | single-calls | 4.904 | 5.032 | 1.026 | 5% / 6% | PASS |
| decode-batch | Q5_K 2048x2048 | 1 | decode-batch | 0.608 | 0.565 | 0.930 | 23% / 14% | NOISY |
| decode-batch | Q5_K 2048x2048 | 1 | gemm | 0.993 | 0.949 | 0.956 | 29% / 6% | NOISY |
| decode-batch | Q5_K 2048x2048 | 1 | single-calls | 0.598 | 0.562 | 0.940 | 24% / 13% | NOISY |
| decode-batch | Q5_K 2048x2048 | 2 | decode-batch | 1.174 | 1.098 | 0.936 | 10% / 6% | PASS |
| decode-batch | Q5_K 2048x2048 | 2 | gemm | 1.005 | 0.979 | 0.974 | 16% / 13% | NOISY |
| decode-batch | Q5_K 2048x2048 | 2 | single-calls | 1.169 | 1.126 | 0.963 | 11% / 10% | PASS |
| decode-batch | Q5_K 2048x2048 | 4 | decode-batch | 2.284 | 2.185 | 0.957 | 11% / 6% | PASS |
| decode-batch | Q5_K 2048x2048 | 4 | gemm | 1.009 | 0.962 | 0.953 | 17% / 7% | NOISY |
| decode-batch | Q5_K 2048x2048 | 4 | single-calls | 2.389 | 2.260 | 0.946 | 10% / 7% | PASS |
| decode-batch | Q5_K 2048x2048 | 8 | decode-batch | 4.565 | 4.315 | 0.945 | 6% / 7% | PASS |
| decode-batch | Q5_K 2048x2048 | 8 | gemm | 1.347 | 1.314 | 0.975 | 2% / 11% | PASS |
| decode-batch | Q5_K 2048x2048 | 8 | single-calls | 4.716 | 4.585 | 0.972 | 5% / 5% | PASS |
| decode-batch | Q6_K 2048x11008 | 1 | decode-batch | 2.588 | 2.708 | 1.047 | 10% / 6% | PASS |
| decode-batch | Q6_K 2048x11008 | 1 | gemm | 5.821 | 5.328 | 0.915 | 6% / 7% | PASS |
| decode-batch | Q6_K 2048x11008 | 1 | single-calls | 2.375 | 2.492 | 1.049 | 10% / 5% | PASS |
| decode-batch | Q6_K 2048x11008 | 2 | decode-batch | 5.138 | 5.359 | 1.043 | 29% / 10% | NOISY |
| decode-batch | Q6_K 2048x11008 | 2 | gemm | 5.868 | 5.316 | 0.906 | 22% / 2% | NOISY |
| decode-batch | Q6_K 2048x11008 | 2 | single-calls | 4.766 | 5.037 | 1.057 | 23% / 3% | NOISY |
| decode-batch | Q6_K 2048x11008 | 4 | decode-batch | 10.038 | 10.751 | 1.071 | 17% / 6% | NOISY |
| decode-batch | Q6_K 2048x11008 | 4 | gemm | 5.894 | 5.351 | 0.908 | 18% / 8% | NOISY |
| decode-batch | Q6_K 2048x11008 | 4 | single-calls | 9.789 | 10.103 | 1.032 | 9% / 7% | PASS |
| decode-batch | Q6_K 2048x11008 | 8 | decode-batch | 19.658 | 21.348 | 1.086 | 8% / 5% | FAIL |
| decode-batch | Q6_K 2048x11008 | 8 | gemm | 8.651 | 8.117 | 0.938 | 2% / 6% | PASS |
| decode-batch | Q6_K 2048x11008 | 8 | single-calls | 19.044 | 20.270 | 1.064 | 6% / 9% | FAIL |
| decode-batch | Q6_K 2048x5632 | 1 | decode-batch | 1.413 | 1.398 | 0.989 | 24% / 14% | NOISY |
| decode-batch | Q6_K 2048x5632 | 1 | gemm | 2.897 | 2.689 | 0.928 | 8% / 6% | PASS |
| decode-batch | Q6_K 2048x5632 | 1 | single-calls | 1.232 | 1.275 | 1.035 | 20% / 11% | NOISY |
| decode-batch | Q6_K 2048x5632 | 2 | decode-batch | 2.760 | 2.760 | 1.000 | 15% / 9% | NOISY |
| decode-batch | Q6_K 2048x5632 | 2 | gemm | 2.909 | 2.708 | 0.931 | 8% / 10% | PASS |
| decode-batch | Q6_K 2048x5632 | 2 | single-calls | 2.466 | 2.569 | 1.042 | 6% / 10% | PASS |
| decode-batch | Q6_K 2048x5632 | 4 | decode-batch | 5.261 | 5.528 | 1.051 | 15% / 6% | NOISY |
| decode-batch | Q6_K 2048x5632 | 4 | gemm | 2.914 | 2.730 | 0.937 | 8% / 16% | NOISY |
| decode-batch | Q6_K 2048x5632 | 4 | single-calls | 4.865 | 5.117 | 1.052 | 6% / 8% | FAIL |
| decode-batch | Q6_K 2048x5632 | 8 | decode-batch | 10.249 | 10.941 | 1.068 | 9% / 6% | FAIL |
| decode-batch | Q6_K 2048x5632 | 8 | gemm | 4.343 | 4.175 | 0.961 | 11% / 8% | PASS |
| decode-batch | Q6_K 2048x5632 | 8 | single-calls | 9.774 | 10.303 | 1.054 | 6% / 7% | FAIL |
| decode-batch | Q8_0 2048x2048 | 1 | decode-batch | 0.530 | 0.272 | 0.513 | 8% / 17% | NOISY |
| decode-batch | Q8_0 2048x2048 | 1 | gemm | 0.933 | 0.785 | 0.842 | 13% / 8% | PASS |
| decode-batch | Q8_0 2048x2048 | 1 | single-calls | 0.550 | 0.282 | 0.513 | 13% / 41% | NOISY |
| decode-batch | Q8_0 2048x2048 | 2 | decode-batch | 1.043 | 0.538 | 0.516 | 6% / 24% | NOISY |
| decode-batch | Q8_0 2048x2048 | 2 | gemm | 0.942 | 0.786 | 0.835 | 16% / 14% | NOISY |
| decode-batch | Q8_0 2048x2048 | 2 | single-calls | 1.089 | 0.569 | 0.523 | 8% / 13% | PASS |
| decode-batch | Q8_0 2048x2048 | 4 | decode-batch | 2.073 | 1.056 | 0.509 | 3% / 17% | NOISY |
| decode-batch | Q8_0 2048x2048 | 4 | gemm | 0.952 | 0.811 | 0.852 | 8% / 11% | PASS |
| decode-batch | Q8_0 2048x2048 | 4 | single-calls | 2.204 | 1.109 | 0.503 | 5% / 11% | PASS |
| decode-batch | Q8_0 2048x2048 | 8 | decode-batch | 4.123 | 2.091 | 0.507 | 3% / 13% | PASS |
| decode-batch | Q8_0 2048x2048 | 8 | gemm | 1.477 | 1.336 | 0.904 | 13% / 10% | PASS |
| decode-batch | Q8_0 2048x2048 | 8 | single-calls | 4.463 | 2.300 | 0.515 | 5% / 14% | PASS |
| float-path |  |  | type 12 float activation | 3.064 | 3.163 | 1.032 | 4% / 5% | PASS |
| float-path |  |  | type 12 integer decode | 0.598 | 0.606 | 1.014 | 45% / 48% | NOISY |
| float-path |  |  | type 12 lora transposed | 3.051 | 3.010 | 0.986 | 39% / 13% | NOISY |
| float-path |  |  | type 14 float activation | 4.737 | 4.752 | 1.003 | 4% / 9% | PASS |
| float-path |  |  | type 14 integer decode | 1.268 | 1.305 | 1.030 | 4% / 14% | PASS |
| float-path |  |  | type 14 lora transposed | 5.214 | 5.228 | 1.003 | 9% / 21% | NOISY |
| prefill | Q4_K | 128 | a-float-ws | 249.750 | 251.090 | 1.005 | 3% / 4% | PASS |
| prefill | Q4_K | 128 | b-float-split4 | 205.620 | 207.410 | 1.009 | 5% / 8% | reported |
| prefill | Q4_K | 128 | c-int-scalar | 275.730 | 283.950 | 1.030 | 11% / 15% | reported |
| prefill | Q4_K | 128 | d-int-gemm | 66.410 | 67.060 | 1.010 | 52% / 50% | NOISY |
| prefill | Q4_K | 741 | a-float-ws | 1583.920 | 1569.370 | 0.991 | 3% / 1% | PASS |
| prefill | Q4_K | 741 | b-float-split4 | 1372.780 | 1336.400 | 0.973 | 5% / 2% | reported |
| prefill | Q4_K | 741 | c-int-scalar | 1577.710 | 1584.050 | 1.004 | 2% / 4% | reported |
| prefill | Q4_K | 741 | d-int-gemm | 270.480 | 268.770 | 0.994 | 6% / 12% | PASS |
| prefill | Q5_K | 128 | a-float-ws | 247.560 | 246.020 | 0.994 | 1% / 2% | PASS |
| prefill | Q5_K | 128 | d-int-gemm | 47.820 | 47.580 | 0.995 | 11% / 10% | PASS |
| prefill | Q5_K | 741 | a-float-ws | 1585.360 | 1584.480 | 0.999 | 2% / 1% | PASS |
| prefill | Q5_K | 741 | d-int-gemm | 269.320 | 265.820 | 0.987 | 9% / 9% | PASS |
| prefill | Q6_K | 128 | a-float-per-row | 845.240 | 889.620 | 1.053 | 1% / 4% | FAIL |
| prefill | Q6_K | 128 | d-int-gemm | 68.000 | 69.600 | 1.024 | 7% / 5% | PASS |
| prefill | Q6_K | 741 | a-float-per-row | 4924.940 | 5180.870 | 1.052 | 0% / 1% | FAIL |
| prefill | Q6_K | 741 | d-int-gemm | 392.610 | 388.510 | 0.990 | 10% / 12% | PASS |

scored 69, failed 8, noisy 33 (threshold B/A <= 1.05; spread > 15% is NOISY)
