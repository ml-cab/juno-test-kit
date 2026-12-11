| Bench | Shape/type | Batch | Variant | A median ms | B median ms | B/A | Spread A / B | Verdict |
|---|---|---|---|---|---|---|---|---|
| decode-batch | Q4_K 11008x2048 | 1 | decode-batch | 6.243 | 6.346 | 1.017 | 7% / 27% | NOISY |
| decode-batch | Q4_K 11008x2048 | 1 | gemm | 24.090 | 18.538 | 0.770 | 9% / 4% | PASS |
| decode-batch | Q4_K 11008x2048 | 1 | single-calls | 6.027 | 6.309 | 1.047 | 7% / 8% | PASS |
| decode-batch | Q4_K 11008x2048 | 2 | decode-batch | 12.530 | 12.718 | 1.015 | 8% / 11% | PASS |
| decode-batch | Q4_K 11008x2048 | 2 | gemm | 24.109 | 18.531 | 0.769 | 8% / 16% | NOISY |
| decode-batch | Q4_K 11008x2048 | 2 | single-calls | 12.416 | 12.553 | 1.011 | 9% / 8% | PASS |
| decode-batch | Q4_K 11008x2048 | 4 | decode-batch | 24.874 | 25.073 | 1.008 | 7% / 18% | NOISY |
| decode-batch | Q4_K 11008x2048 | 4 | gemm | 24.321 | 18.636 | 0.766 | 5% / 7% | PASS |
| decode-batch | Q4_K 11008x2048 | 4 | single-calls | 24.073 | 25.046 | 1.040 | 13% / 12% | PASS |
| decode-batch | Q4_K 11008x2048 | 8 | decode-batch | 50.473 | 51.156 | 1.014 | 8% / 6% | PASS |
| decode-batch | Q4_K 11008x2048 | 8 | gemm | 35.582 | 29.817 | 0.838 | 4% / 4% | PASS |
| decode-batch | Q4_K 11008x2048 | 8 | single-calls | 48.589 | 49.525 | 1.019 | 7% / 10% | PASS |
| decode-batch | Q4_K 2048x2048 | 1 | decode-batch | 1.169 | 1.214 | 1.039 | 11% / 7% | PASS |
| decode-batch | Q4_K 2048x2048 | 1 | gemm | 3.496 | 3.596 | 1.029 | 8% / 8% | PASS |
| decode-batch | Q4_K 2048x2048 | 1 | single-calls | 1.159 | 1.188 | 1.024 | 5% / 7% | PASS |
| decode-batch | Q4_K 2048x2048 | 2 | decode-batch | 2.336 | 2.379 | 1.018 | 10% / 6% | PASS |
| decode-batch | Q4_K 2048x2048 | 2 | gemm | 3.515 | 3.536 | 1.006 | 7% / 10% | PASS |
| decode-batch | Q4_K 2048x2048 | 2 | single-calls | 2.313 | 2.354 | 1.018 | 8% / 5% | PASS |
| decode-batch | Q4_K 2048x2048 | 4 | decode-batch | 4.675 | 4.784 | 1.023 | 10% / 13% | PASS |
| decode-batch | Q4_K 2048x2048 | 4 | gemm | 3.562 | 3.537 | 0.993 | 18% / 13% | NOISY |
| decode-batch | Q4_K 2048x2048 | 4 | single-calls | 4.509 | 4.722 | 1.047 | 21% / 13% | NOISY |
| decode-batch | Q4_K 2048x2048 | 8 | decode-batch | 9.761 | 9.647 | 0.988 | 15% / 15% | PASS |
| decode-batch | Q4_K 2048x2048 | 8 | gemm | 5.733 | 5.763 | 1.005 | 17% / 13% | NOISY |
| decode-batch | Q4_K 2048x2048 | 8 | single-calls | 9.420 | 9.341 | 0.992 | 14% / 35% | NOISY |
| decode-batch | Q4_K 5632x2048 | 1 | decode-batch | 3.287 | 3.310 | 1.007 | 26% / 40% | NOISY |
| decode-batch | Q4_K 5632x2048 | 1 | gemm | 9.721 | 9.823 | 1.010 | 31% / 15% | NOISY |
| decode-batch | Q4_K 5632x2048 | 1 | single-calls | 3.197 | 3.200 | 1.001 | 28% / 16% | NOISY |
| decode-batch | Q4_K 5632x2048 | 2 | decode-batch | 6.302 | 6.603 | 1.048 | 9% / 18% | NOISY |
| decode-batch | Q4_K 5632x2048 | 2 | gemm | 9.752 | 9.809 | 1.006 | 12% / 13% | PASS |
| decode-batch | Q4_K 5632x2048 | 2 | single-calls | 6.194 | 6.536 | 1.055 | 16% / 18% | NOISY |
| decode-batch | Q4_K 5632x2048 | 4 | decode-batch | 12.647 | 13.195 | 1.043 | 5% / 10% | PASS |
| decode-batch | Q4_K 5632x2048 | 4 | gemm | 9.620 | 9.653 | 1.003 | 7% / 10% | PASS |
| decode-batch | Q4_K 5632x2048 | 4 | single-calls | 12.429 | 12.989 | 1.045 | 3% / 8% | PASS |
| decode-batch | Q4_K 5632x2048 | 8 | decode-batch | 25.701 | 26.555 | 1.033 | 5% / 28% | NOISY |
| decode-batch | Q4_K 5632x2048 | 8 | gemm | 15.382 | 16.037 | 1.043 | 8% / 13% | PASS |
| decode-batch | Q4_K 5632x2048 | 8 | single-calls | 24.835 | 25.681 | 1.034 | 5% / 13% | PASS |
| decode-batch | Q5_K 2048x2048 | 1 | decode-batch | 3.235 | 3.088 | 0.955 | 8% / 25% | NOISY |
| decode-batch | Q5_K 2048x2048 | 1 | gemm | 5.442 | 5.423 | 0.996 | 7% / 15% | NOISY |
| decode-batch | Q5_K 2048x2048 | 1 | single-calls | 3.243 | 3.107 | 0.958 | 8% / 22% | NOISY |
| decode-batch | Q5_K 2048x2048 | 2 | decode-batch | 6.590 | 6.197 | 0.940 | 9% / 22% | NOISY |
| decode-batch | Q5_K 2048x2048 | 2 | gemm | 5.552 | 5.393 | 0.971 | 8% / 21% | NOISY |
| decode-batch | Q5_K 2048x2048 | 2 | single-calls | 6.547 | 6.320 | 0.965 | 7% / 14% | PASS |
| decode-batch | Q5_K 2048x2048 | 4 | decode-batch | 13.119 | 12.597 | 0.960 | 11% / 10% | PASS |
| decode-batch | Q5_K 2048x2048 | 4 | gemm | 5.478 | 5.520 | 1.008 | 11% / 13% | PASS |
| decode-batch | Q5_K 2048x2048 | 4 | single-calls | 13.081 | 12.346 | 0.944 | 8% / 9% | PASS |
| decode-batch | Q5_K 2048x2048 | 8 | decode-batch | 26.052 | 24.868 | 0.955 | 3% / 11% | PASS |
| decode-batch | Q5_K 2048x2048 | 8 | gemm | 7.524 | 7.675 | 1.020 | 7% / 32% | NOISY |
| decode-batch | Q5_K 2048x2048 | 8 | single-calls | 25.931 | 24.826 | 0.957 | 6% / 11% | PASS |
| decode-batch | Q6_K 2048x11008 | 1 | decode-batch | 14.527 | 14.582 | 1.004 | 8% / 15% | PASS |
| decode-batch | Q6_K 2048x11008 | 1 | gemm | 30.728 | 28.112 | 0.915 | 9% / 13% | PASS |
| decode-batch | Q6_K 2048x11008 | 1 | single-calls | 13.650 | 14.513 | 1.063 | 9% / 11% | FAIL |
| decode-batch | Q6_K 2048x11008 | 2 | decode-batch | 28.943 | 29.422 | 1.017 | 8% / 16% | NOISY |
| decode-batch | Q6_K 2048x11008 | 2 | gemm | 30.916 | 39.344 | 1.273 | 10% / 35% | NOISY |
| decode-batch | Q6_K 2048x11008 | 2 | single-calls | 27.595 | 28.865 | 1.046 | 5% / 9% | PASS |
| decode-batch | Q6_K 2048x11008 | 4 | decode-batch | 56.547 | 59.045 | 1.044 | 9% / 18% | NOISY |
| decode-batch | Q6_K 2048x11008 | 4 | gemm | 30.816 | 39.531 | 1.283 | 12% / 37% | NOISY |
| decode-batch | Q6_K 2048x11008 | 4 | single-calls | 55.267 | 57.870 | 1.047 | 8% / 13% | PASS |
| decode-batch | Q6_K 2048x11008 | 8 | decode-batch | 113.835 | 117.229 | 1.030 | 8% / 11% | PASS |
| decode-batch | Q6_K 2048x11008 | 8 | gemm | 53.596 | 46.117 | 0.860 | 9% / 22% | NOISY |
| decode-batch | Q6_K 2048x11008 | 8 | single-calls | 111.518 | 118.320 | 1.061 | 13% / 15% | NOISY |
| decode-batch | Q6_K 2048x5632 | 1 | decode-batch | 7.319 | 7.609 | 1.040 | 9% / 17% | NOISY |
| decode-batch | Q6_K 2048x5632 | 1 | gemm | 14.902 | 15.540 | 1.043 | 21% / 18% | NOISY |
| decode-batch | Q6_K 2048x5632 | 1 | single-calls | 6.943 | 7.459 | 1.074 | 11% / 8% | FAIL |
| decode-batch | Q6_K 2048x5632 | 2 | decode-batch | 14.886 | 15.072 | 1.012 | 10% / 14% | PASS |
| decode-batch | Q6_K 2048x5632 | 2 | gemm | 15.279 | 14.844 | 0.972 | 16% / 23% | NOISY |
| decode-batch | Q6_K 2048x5632 | 2 | single-calls | 14.110 | 15.043 | 1.066 | 16% / 10% | NOISY |
| decode-batch | Q6_K 2048x5632 | 4 | decode-batch | 29.613 | 29.746 | 1.004 | 11% / 10% | PASS |
| decode-batch | Q6_K 2048x5632 | 4 | gemm | 15.181 | 15.284 | 1.007 | 6% / 16% | NOISY |
| decode-batch | Q6_K 2048x5632 | 4 | single-calls | 28.494 | 29.762 | 1.045 | 8% / 12% | PASS |
| decode-batch | Q6_K 2048x5632 | 8 | decode-batch | 58.495 | 59.504 | 1.017 | 6% / 13% | PASS |
| decode-batch | Q6_K 2048x5632 | 8 | gemm | 24.113 | 23.223 | 0.963 | 15% / 21% | NOISY |
| decode-batch | Q6_K 2048x5632 | 8 | single-calls | 55.769 | 59.406 | 1.065 | 6% / 5% | FAIL |
| decode-batch | Q8_0 2048x2048 | 1 | decode-batch | 2.958 | 1.455 | 0.492 | 10% / 5% | PASS |
| decode-batch | Q8_0 2048x2048 | 1 | gemm | 5.358 | 4.569 | 0.853 | 4% / 5% | PASS |
| decode-batch | Q8_0 2048x2048 | 1 | single-calls | 3.104 | 1.427 | 0.460 | 6% / 5% | PASS |
| decode-batch | Q8_0 2048x2048 | 2 | decode-batch | 5.873 | 2.915 | 0.496 | 11% / 7% | PASS |
| decode-batch | Q8_0 2048x2048 | 2 | gemm | 5.342 | 4.606 | 0.862 | 4% / 5% | PASS |
| decode-batch | Q8_0 2048x2048 | 2 | single-calls | 6.199 | 2.838 | 0.458 | 6% / 11% | PASS |
| decode-batch | Q8_0 2048x2048 | 4 | decode-batch | 11.784 | 5.717 | 0.485 | 6% / 7% | PASS |
| decode-batch | Q8_0 2048x2048 | 4 | gemm | 5.412 | 4.595 | 0.849 | 5% / 5% | PASS |
| decode-batch | Q8_0 2048x2048 | 4 | single-calls | 12.391 | 5.722 | 0.462 | 13% / 20% | NOISY |
| decode-batch | Q8_0 2048x2048 | 8 | decode-batch | 23.453 | 11.565 | 0.493 | 9% / 19% | NOISY |
| decode-batch | Q8_0 2048x2048 | 8 | gemm | 8.617 | 8.237 | 0.956 | 11% / 30% | NOISY |
| decode-batch | Q8_0 2048x2048 | 8 | single-calls | 24.758 | 11.985 | 0.484 | 7% / 17% | NOISY |
| float-path |  |  | type 12 float activation | 3.101 | 3.288 | 1.060 | 29% / 43% | NOISY |
| float-path |  |  | type 12 integer decode | 0.645 | 0.695 | 1.077 | 127% / 77% | NOISY |
| float-path |  |  | type 12 lora transposed | 3.101 | 3.042 | 0.981 | 78% / 70% | NOISY |
| float-path |  |  | type 14 float activation | 4.799 | 4.912 | 1.024 | 39% / 88% | NOISY |
| float-path |  |  | type 14 integer decode | 1.255 | 1.358 | 1.082 | 62% / 87% | NOISY |
| float-path |  |  | type 14 lora transposed | 5.283 | 5.280 | 0.999 | 63% / 80% | NOISY |
| prefill | Q4_K | 128 | a-float-ws | 2343.850 | 2378.430 | 1.015 | 5% / 7% | PASS |
| prefill | Q4_K | 128 | b-float-split4 | 1406.020 | 1374.400 | 0.978 | 5% / 16% | reported |
| prefill | Q4_K | 128 | c-int-scalar | 1615.470 | 1609.570 | 0.996 | 7% / 9% | reported |
| prefill | Q4_K | 128 | d-int-gemm | 288.410 | 295.630 | 1.025 | 17% / 16% | NOISY |
| prefill | Q4_K | 741 | a-float-ws | 16429.370 | 16709.580 | 1.017 | 10% / 11% | PASS |
| prefill | Q4_K | 741 | b-float-split4 | 12521.920 | 12849.330 | 1.026 | 26% / 18% | reported |
| prefill | Q4_K | 741 | c-int-scalar | 10682.600 | 10898.760 | 1.020 | 4% / 7% | reported |
| prefill | Q4_K | 741 | d-int-gemm | 1849.570 | 1874.360 | 1.013 | 16% / 21% | NOISY |
| prefill | Q5_K | 128 | a-float-ws | 2335.950 | 2395.160 | 1.025 | 2% / 3% | PASS |
| prefill | Q5_K | 128 | d-int-gemm | 283.140 | 285.510 | 1.008 | 8% / 8% | PASS |
| prefill | Q5_K | 741 | a-float-ws | 15612.590 | 16277.640 | 1.043 | 3% / 5% | PASS |
| prefill | Q5_K | 741 | d-int-gemm | 1742.350 | 1848.210 | 1.061 | 17% / 15% | NOISY |
| prefill | Q6_K | 128 | a-float-per-row | 4978.860 | 5078.800 | 1.020 | 3% / 6% | PASS |
| prefill | Q6_K | 128 | d-int-gemm | 411.290 | 409.030 | 0.995 | 7% / 22% | NOISY |
| prefill | Q6_K | 741 | a-float-per-row | 28971.640 | 29392.560 | 1.015 | 6% / 5% | PASS |
| prefill | Q6_K | 741 | d-int-gemm | 2487.820 | 2412.060 | 0.970 | 5% / 7% | PASS |

scored 57, failed 3, noisy 45 (threshold B/A <= 1.05; spread > 15% is NOISY)
