| Bench | Shape/type | Batch | Variant | A median ms | B median ms | B/A | Spread A / B | Verdict |
|---|---|---|---|---|---|---|---|---|
| decode-batch | Q4_K 11008x2048 | 1 | decode-batch | 5.996 | 5.856 | 0.977 | 6% / 5% | PASS |
| decode-batch | Q4_K 11008x2048 | 1 | gemm | 22.502 | 17.138 | 0.762 | 7% / 4% | PASS |
| decode-batch | Q4_K 11008x2048 | 1 | single-calls | 5.764 | 5.697 | 0.988 | 5% / 7% | PASS |
| decode-batch | Q4_K 11008x2048 | 2 | decode-batch | 11.417 | 11.787 | 1.032 | 27% / 7% | NOISY |
| decode-batch | Q4_K 11008x2048 | 2 | gemm | 22.464 | 17.233 | 0.767 | 5% / 4% | PASS |
| decode-batch | Q4_K 11008x2048 | 2 | single-calls | 11.340 | 11.547 | 1.018 | 9% / 5% | PASS |
| decode-batch | Q4_K 11008x2048 | 4 | decode-batch | 22.615 | 23.680 | 1.047 | 8% / 9% | PASS |
| decode-batch | Q4_K 11008x2048 | 4 | gemm | 22.616 | 17.409 | 0.770 | 15% / 7% | PASS |
| decode-batch | Q4_K 11008x2048 | 4 | single-calls | 22.753 | 23.018 | 1.012 | 9% / 7% | PASS |
| decode-batch | Q4_K 11008x2048 | 8 | decode-batch | 46.458 | 47.568 | 1.024 | 8% / 4% | PASS |
| decode-batch | Q4_K 11008x2048 | 8 | gemm | 33.084 | 27.294 | 0.825 | 5% / 12% | PASS |
| decode-batch | Q4_K 11008x2048 | 8 | single-calls | 46.005 | 46.329 | 1.007 | 8% / 4% | PASS |
| decode-batch | Q4_K 2048x2048 | 1 | decode-batch | 1.085 | 1.112 | 1.025 | 9% / 7% | PASS |
| decode-batch | Q4_K 2048x2048 | 1 | gemm | 3.405 | 3.237 | 0.951 | 14% / 9% | PASS |
| decode-batch | Q4_K 2048x2048 | 1 | single-calls | 1.088 | 1.096 | 1.007 | 13% / 6% | PASS |
| decode-batch | Q4_K 2048x2048 | 2 | decode-batch | 2.195 | 2.226 | 1.014 | 7% / 9% | PASS |
| decode-batch | Q4_K 2048x2048 | 2 | gemm | 3.408 | 3.306 | 0.970 | 8% / 12% | PASS |
| decode-batch | Q4_K 2048x2048 | 2 | single-calls | 2.156 | 2.209 | 1.025 | 13% / 9% | PASS |
| decode-batch | Q4_K 2048x2048 | 4 | decode-batch | 4.332 | 4.489 | 1.036 | 8% / 6% | PASS |
| decode-batch | Q4_K 2048x2048 | 4 | gemm | 3.432 | 3.372 | 0.983 | 9% / 8% | PASS |
| decode-batch | Q4_K 2048x2048 | 4 | single-calls | 4.263 | 4.304 | 1.010 | 8% / 20% | NOISY |
| decode-batch | Q4_K 2048x2048 | 8 | decode-batch | 8.643 | 8.927 | 1.033 | 10% / 6% | PASS |
| decode-batch | Q4_K 2048x2048 | 8 | gemm | 5.376 | 5.316 | 0.989 | 10% / 7% | PASS |
| decode-batch | Q4_K 2048x2048 | 8 | single-calls | 8.443 | 8.518 | 1.009 | 11% / 5% | PASS |
| decode-batch | Q4_K 5632x2048 | 1 | decode-batch | 2.970 | 3.001 | 1.010 | 8% / 16% | NOISY |
| decode-batch | Q4_K 5632x2048 | 1 | gemm | 9.120 | 8.850 | 0.970 | 4% / 7% | PASS |
| decode-batch | Q4_K 5632x2048 | 1 | single-calls | 2.877 | 2.927 | 1.018 | 6% / 11% | PASS |
| decode-batch | Q4_K 5632x2048 | 2 | decode-batch | 5.891 | 6.021 | 1.022 | 4% / 5% | PASS |
| decode-batch | Q4_K 5632x2048 | 2 | gemm | 9.113 | 8.812 | 0.967 | 7% / 12% | PASS |
| decode-batch | Q4_K 5632x2048 | 2 | single-calls | 5.660 | 5.870 | 1.037 | 7% / 4% | PASS |
| decode-batch | Q4_K 5632x2048 | 4 | decode-batch | 11.661 | 12.149 | 1.042 | 7% / 12% | PASS |
| decode-batch | Q4_K 5632x2048 | 4 | gemm | 9.082 | 8.880 | 0.978 | 5% / 9% | PASS |
| decode-batch | Q4_K 5632x2048 | 4 | single-calls | 11.419 | 11.908 | 1.043 | 8% / 6% | PASS |
| decode-batch | Q4_K 5632x2048 | 8 | decode-batch | 23.727 | 24.279 | 1.023 | 8% / 8% | PASS |
| decode-batch | Q4_K 5632x2048 | 8 | gemm | 14.762 | 13.968 | 0.946 | 15% / 7% | NOISY |
| decode-batch | Q4_K 5632x2048 | 8 | single-calls | 23.052 | 23.399 | 1.015 | 6% / 6% | PASS |
| decode-batch | Q5_K 2048x2048 | 1 | decode-batch | 3.025 | 2.859 | 0.945 | 5% / 6% | PASS |
| decode-batch | Q5_K 2048x2048 | 1 | gemm | 5.109 | 4.995 | 0.978 | 9% / 6% | PASS |
| decode-batch | Q5_K 2048x2048 | 1 | single-calls | 3.021 | 2.850 | 0.944 | 6% / 8% | PASS |
| decode-batch | Q5_K 2048x2048 | 2 | decode-batch | 6.033 | 5.827 | 0.966 | 7% / 5% | PASS |
| decode-batch | Q5_K 2048x2048 | 2 | gemm | 5.160 | 5.113 | 0.991 | 5% / 5% | PASS |
| decode-batch | Q5_K 2048x2048 | 2 | single-calls | 5.963 | 5.806 | 0.974 | 7% / 7% | PASS |
| decode-batch | Q5_K 2048x2048 | 4 | decode-batch | 12.016 | 11.563 | 0.962 | 7% / 3% | PASS |
| decode-batch | Q5_K 2048x2048 | 4 | gemm | 5.243 | 5.096 | 0.972 | 11% / 6% | PASS |
| decode-batch | Q5_K 2048x2048 | 4 | single-calls | 12.130 | 11.524 | 0.950 | 17% / 8% | NOISY |
| decode-batch | Q5_K 2048x2048 | 8 | decode-batch | 24.150 | 23.184 | 0.960 | 7% / 10% | PASS |
| decode-batch | Q5_K 2048x2048 | 8 | gemm | 7.290 | 7.135 | 0.979 | 8% / 7% | PASS |
| decode-batch | Q5_K 2048x2048 | 8 | single-calls | 24.182 | 23.013 | 0.952 | 4% / 4% | PASS |
| decode-batch | Q6_K 2048x11008 | 1 | decode-batch | 13.720 | 14.178 | 1.033 | 13% / 6% | PASS |
| decode-batch | Q6_K 2048x11008 | 1 | gemm | 29.090 | 26.081 | 0.897 | 4% / 6% | PASS |
| decode-batch | Q6_K 2048x11008 | 1 | single-calls | 12.991 | 13.512 | 1.040 | 6% / 8% | PASS |
| decode-batch | Q6_K 2048x11008 | 2 | decode-batch | 27.244 | 28.001 | 1.028 | 25% / 7% | NOISY |
| decode-batch | Q6_K 2048x11008 | 2 | gemm | 29.242 | 36.121 | 1.235 | 5% / 7% | FAIL |
| decode-batch | Q6_K 2048x11008 | 2 | single-calls | 25.438 | 26.706 | 1.050 | 5% / 8% | PASS |
| decode-batch | Q6_K 2048x11008 | 4 | decode-batch | 54.933 | 55.821 | 1.016 | 11% / 5% | PASS |
| decode-batch | Q6_K 2048x11008 | 4 | gemm | 29.404 | 36.462 | 1.240 | 9% / 4% | FAIL |
| decode-batch | Q6_K 2048x11008 | 4 | single-calls | 51.694 | 53.222 | 1.030 | 8% / 6% | PASS |
| decode-batch | Q6_K 2048x11008 | 8 | decode-batch | 107.404 | 110.231 | 1.026 | 6% / 5% | PASS |
| decode-batch | Q6_K 2048x11008 | 8 | gemm | 50.619 | 42.790 | 0.845 | 9% / 8% | PASS |
| decode-batch | Q6_K 2048x11008 | 8 | single-calls | 101.622 | 107.915 | 1.062 | 6% / 9% | FAIL |
| decode-batch | Q6_K 2048x5632 | 1 | decode-batch | 7.013 | 7.296 | 1.040 | 9% / 9% | PASS |
| decode-batch | Q6_K 2048x5632 | 1 | gemm | 14.062 | 14.045 | 0.999 | 5% / 10% | PASS |
| decode-batch | Q6_K 2048x5632 | 1 | single-calls | 6.405 | 6.953 | 1.086 | 8% / 8% | FAIL |
| decode-batch | Q6_K 2048x5632 | 2 | decode-batch | 13.923 | 14.412 | 1.035 | 6% / 7% | PASS |
| decode-batch | Q6_K 2048x5632 | 2 | gemm | 14.246 | 14.032 | 0.985 | 6% / 9% | PASS |
| decode-batch | Q6_K 2048x5632 | 2 | single-calls | 13.064 | 13.768 | 1.054 | 7% / 9% | FAIL |
| decode-batch | Q6_K 2048x5632 | 4 | decode-batch | 27.894 | 28.644 | 1.027 | 7% / 3% | PASS |
| decode-batch | Q6_K 2048x5632 | 4 | gemm | 14.194 | 13.806 | 0.973 | 8% / 5% | PASS |
| decode-batch | Q6_K 2048x5632 | 4 | single-calls | 26.106 | 27.478 | 1.053 | 5% / 18% | NOISY |
| decode-batch | Q6_K 2048x5632 | 8 | decode-batch | 55.846 | 57.334 | 1.027 | 7% / 6% | PASS |
| decode-batch | Q6_K 2048x5632 | 8 | gemm | 22.671 | 21.783 | 0.961 | 6% / 6% | PASS |
| decode-batch | Q6_K 2048x5632 | 8 | single-calls | 52.060 | 55.956 | 1.075 | 7% / 5% | FAIL |
| decode-batch | Q8_0 2048x2048 | 1 | decode-batch | 2.754 | 1.372 | 0.498 | 14% / 8% | PASS |
| decode-batch | Q8_0 2048x2048 | 1 | gemm | 5.008 | 4.142 | 0.827 | 5% / 4% | PASS |
| decode-batch | Q8_0 2048x2048 | 1 | single-calls | 2.893 | 1.346 | 0.465 | 9% / 8% | PASS |
| decode-batch | Q8_0 2048x2048 | 2 | decode-batch | 5.582 | 2.654 | 0.475 | 8% / 8% | PASS |
| decode-batch | Q8_0 2048x2048 | 2 | gemm | 5.060 | 4.208 | 0.832 | 6% / 9% | PASS |
| decode-batch | Q8_0 2048x2048 | 2 | single-calls | 5.863 | 2.647 | 0.451 | 4% / 4% | PASS |
| decode-batch | Q8_0 2048x2048 | 4 | decode-batch | 10.936 | 5.340 | 0.488 | 4% / 5% | PASS |
| decode-batch | Q8_0 2048x2048 | 4 | gemm | 5.042 | 4.203 | 0.834 | 9% / 6% | PASS |
| decode-batch | Q8_0 2048x2048 | 4 | single-calls | 11.696 | 5.274 | 0.451 | 9% / 10% | PASS |
| decode-batch | Q8_0 2048x2048 | 8 | decode-batch | 22.084 | 10.554 | 0.478 | 3% / 5% | PASS |
| decode-batch | Q8_0 2048x2048 | 8 | gemm | 7.984 | 7.126 | 0.893 | 9% / 11% | PASS |
| decode-batch | Q8_0 2048x2048 | 8 | single-calls | 22.931 | 10.521 | 0.459 | 4% / 15% | PASS |
| float-path |  |  | type 12 float activation | 2.929 | 3.101 | 1.058 | 21% / 33% | NOISY |
| float-path |  |  | type 12 integer decode | 0.614 | 0.646 | 1.053 | 57% / 55% | NOISY |
| float-path |  |  | type 12 lora transposed | 2.934 | 3.117 | 1.062 | 69% / 40% | NOISY |
| float-path |  |  | type 14 float activation | 4.867 | 4.658 | 0.957 | 45% / 45% | NOISY |
| float-path |  |  | type 14 integer decode | 1.216 | 1.267 | 1.042 | 35% / 34% | NOISY |
| float-path |  |  | type 14 lora transposed | 5.019 | 5.187 | 1.033 | 58% / 43% | NOISY |
| prefill | Q4_K | 128 | a-float-ws | 2188.470 | 2182.430 | 0.997 | 2% / 1% | PASS |
| prefill | Q4_K | 128 | b-float-split4 | 1255.070 | 1232.200 | 0.982 | 5% / 4% | reported |
| prefill | Q4_K | 128 | c-int-scalar | 1488.940 | 1486.950 | 0.999 | 2% / 7% | reported |
| prefill | Q4_K | 128 | d-int-gemm | 266.190 | 266.170 | 1.000 | 11% / 8% | PASS |
| prefill | Q4_K | 741 | a-float-ws | 15387.290 | 14676.150 | 0.954 | 3% / 2% | PASS |
| prefill | Q4_K | 741 | b-float-split4 | 11144.340 | 11109.920 | 0.997 | 2% / 2% | reported |
| prefill | Q4_K | 741 | c-int-scalar | 9834.380 | 9906.880 | 1.007 | 2% / 2% | reported |
| prefill | Q4_K | 741 | d-int-gemm | 1750.920 | 1719.890 | 0.982 | 9% / 9% | PASS |
| prefill | Q5_K | 128 | a-float-ws | 2177.750 | 2190.020 | 1.006 | 4% / 2% | PASS |
| prefill | Q5_K | 128 | d-int-gemm | 267.020 | 263.390 | 0.986 | 9% / 9% | PASS |
| prefill | Q5_K | 741 | a-float-ws | 15536.490 | 14651.480 | 0.943 | 6% / 1% | PASS |
| prefill | Q5_K | 741 | d-int-gemm | 1703.560 | 1649.600 | 0.968 | 12% / 10% | PASS |
| prefill | Q6_K | 128 | a-float-per-row | 4631.210 | 4692.000 | 1.013 | 3% / 2% | PASS |
| prefill | Q6_K | 128 | d-int-gemm | 387.390 | 375.760 | 0.970 | 11% / 11% | PASS |
| prefill | Q6_K | 741 | a-float-per-row | 27017.290 | 27066.550 | 1.002 | 1% / 2% | PASS |
| prefill | Q6_K | 741 | d-int-gemm | 2332.100 | 2273.160 | 0.975 | 4% / 7% | PASS |

scored 89, failed 6, noisy 13 (threshold B/A <= 1.05; spread > 15% is NOISY)
