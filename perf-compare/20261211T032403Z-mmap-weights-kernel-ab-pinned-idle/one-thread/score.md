| Bench | Shape/type | Batch | Variant | A median ms | B median ms | B/A | Spread A / B | Verdict |
|---|---|---|---|---|---|---|---|---|
| decode-batch | Q4_K 11008x2048 | 1 | decode-batch | 6.223 | 6.229 | 1.001 | 2% / 1% | PASS |
| decode-batch | Q4_K 11008x2048 | 1 | gemm | 23.533 | 18.073 | 0.768 | 1% / 1% | PASS |
| decode-batch | Q4_K 11008x2048 | 1 | single-calls | 6.140 | 6.077 | 0.990 | 1% / 3% | PASS |
| decode-batch | Q4_K 11008x2048 | 2 | decode-batch | 12.273 | 12.437 | 1.013 | 2% / 3% | PASS |
| decode-batch | Q4_K 11008x2048 | 2 | gemm | 23.559 | 18.117 | 0.769 | 1% / 1% | PASS |
| decode-batch | Q4_K 11008x2048 | 2 | single-calls | 12.273 | 12.193 | 0.993 | 1% / 2% | PASS |
| decode-batch | Q4_K 11008x2048 | 4 | decode-batch | 24.366 | 24.908 | 1.022 | 3% / 1% | PASS |
| decode-batch | Q4_K 11008x2048 | 4 | gemm | 23.523 | 18.168 | 0.772 | 1% / 1% | PASS |
| decode-batch | Q4_K 11008x2048 | 4 | single-calls | 24.072 | 24.245 | 1.007 | 2% / 2% | PASS |
| decode-batch | Q4_K 11008x2048 | 8 | decode-batch | 49.320 | 50.570 | 1.025 | 3% / 2% | PASS |
| decode-batch | Q4_K 11008x2048 | 8 | gemm | 34.320 | 28.838 | 0.840 | 1% / 4% | PASS |
| decode-batch | Q4_K 11008x2048 | 8 | single-calls | 48.216 | 48.561 | 1.007 | 1% / 1% | PASS |
| decode-batch | Q4_K 2048x2048 | 1 | decode-batch | 1.159 | 1.190 | 1.027 | 3% / 5% | PASS |
| decode-batch | Q4_K 2048x2048 | 1 | gemm | 3.512 | 3.397 | 0.967 | 2% / 4% | PASS |
| decode-batch | Q4_K 2048x2048 | 1 | single-calls | 1.139 | 1.158 | 1.017 | 5% / 2% | PASS |
| decode-batch | Q4_K 2048x2048 | 2 | decode-batch | 2.276 | 2.349 | 1.032 | 3% / 2% | PASS |
| decode-batch | Q4_K 2048x2048 | 2 | gemm | 3.522 | 3.407 | 0.967 | 2% / 4% | PASS |
| decode-batch | Q4_K 2048x2048 | 2 | single-calls | 2.274 | 2.312 | 1.017 | 5% / 3% | PASS |
| decode-batch | Q4_K 2048x2048 | 4 | decode-batch | 4.574 | 4.710 | 1.030 | 3% / 1% | PASS |
| decode-batch | Q4_K 2048x2048 | 4 | gemm | 3.554 | 3.442 | 0.969 | 7% / 4% | PASS |
| decode-batch | Q4_K 2048x2048 | 4 | single-calls | 4.518 | 4.572 | 1.012 | 2% / 2% | PASS |
| decode-batch | Q4_K 2048x2048 | 8 | decode-batch | 9.318 | 9.522 | 1.022 | 2% / 1% | PASS |
| decode-batch | Q4_K 2048x2048 | 8 | gemm | 5.506 | 5.512 | 1.001 | 4% / 2% | PASS |
| decode-batch | Q4_K 2048x2048 | 8 | single-calls | 9.005 | 9.062 | 1.006 | 2% / 4% | PASS |
| decode-batch | Q4_K 5632x2048 | 1 | decode-batch | 3.111 | 3.228 | 1.037 | 1% / 4% | PASS |
| decode-batch | Q4_K 5632x2048 | 1 | gemm | 9.340 | 9.324 | 0.998 | 3% / 2% | PASS |
| decode-batch | Q4_K 5632x2048 | 1 | single-calls | 3.075 | 3.113 | 1.012 | 2% / 4% | PASS |
| decode-batch | Q4_K 5632x2048 | 2 | decode-batch | 6.154 | 6.380 | 1.037 | 1% / 4% | PASS |
| decode-batch | Q4_K 5632x2048 | 2 | gemm | 9.377 | 9.329 | 0.995 | 3% / 2% | PASS |
| decode-batch | Q4_K 5632x2048 | 2 | single-calls | 6.141 | 6.186 | 1.007 | 2% / 2% | PASS |
| decode-batch | Q4_K 5632x2048 | 4 | decode-batch | 12.492 | 12.791 | 1.024 | 1% / 1% | PASS |
| decode-batch | Q4_K 5632x2048 | 4 | gemm | 9.505 | 9.339 | 0.983 | 3% / 1% | PASS |
| decode-batch | Q4_K 5632x2048 | 4 | single-calls | 12.340 | 12.357 | 1.001 | 2% / 1% | PASS |
| decode-batch | Q4_K 5632x2048 | 8 | decode-batch | 25.507 | 25.933 | 1.017 | 2% / 1% | PASS |
| decode-batch | Q4_K 5632x2048 | 8 | gemm | 15.001 | 14.915 | 0.994 | 3% / 2% | PASS |
| decode-batch | Q4_K 5632x2048 | 8 | single-calls | 24.616 | 24.700 | 1.003 | 3% / 3% | PASS |
| decode-batch | Q5_K 2048x2048 | 1 | decode-batch | 3.187 | 3.073 | 0.964 | 2% / 2% | PASS |
| decode-batch | Q5_K 2048x2048 | 1 | gemm | 5.316 | 5.299 | 0.997 | 5% / 3% | PASS |
| decode-batch | Q5_K 2048x2048 | 1 | single-calls | 3.185 | 3.070 | 0.964 | 2% / 2% | PASS |
| decode-batch | Q5_K 2048x2048 | 2 | decode-batch | 6.424 | 6.172 | 0.961 | 2% / 2% | PASS |
| decode-batch | Q5_K 2048x2048 | 2 | gemm | 5.414 | 5.293 | 0.978 | 4% / 3% | PASS |
| decode-batch | Q5_K 2048x2048 | 2 | single-calls | 6.379 | 6.068 | 0.951 | 2% / 2% | PASS |
| decode-batch | Q5_K 2048x2048 | 4 | decode-batch | 12.672 | 12.196 | 0.962 | 1% / 2% | PASS |
| decode-batch | Q5_K 2048x2048 | 4 | gemm | 5.389 | 5.320 | 0.987 | 4% / 2% | PASS |
| decode-batch | Q5_K 2048x2048 | 4 | single-calls | 12.663 | 12.158 | 0.960 | 2% / 3% | PASS |
| decode-batch | Q5_K 2048x2048 | 8 | decode-batch | 25.331 | 24.456 | 0.965 | 2% / 2% | PASS |
| decode-batch | Q5_K 2048x2048 | 8 | gemm | 7.419 | 7.346 | 0.990 | 5% / 2% | PASS |
| decode-batch | Q5_K 2048x2048 | 8 | single-calls | 25.189 | 24.331 | 0.966 | 2% / 2% | PASS |
| decode-batch | Q6_K 2048x11008 | 1 | decode-batch | 14.292 | 14.511 | 1.015 | 2% / 5% | PASS |
| decode-batch | Q6_K 2048x11008 | 1 | gemm | 29.935 | 27.244 | 0.910 | 2% / 2% | PASS |
| decode-batch | Q6_K 2048x11008 | 1 | single-calls | 13.437 | 14.017 | 1.043 | 1% / 4% | PASS |
| decode-batch | Q6_K 2048x11008 | 2 | decode-batch | 28.603 | 28.935 | 1.012 | 4% / 9% | PASS |
| decode-batch | Q6_K 2048x11008 | 2 | gemm | 30.245 | 38.287 | 1.266 | 2% / 2% | FAIL |
| decode-batch | Q6_K 2048x11008 | 2 | single-calls | 27.148 | 28.311 | 1.043 | 2% / 4% | PASS |
| decode-batch | Q6_K 2048x11008 | 4 | decode-batch | 56.254 | 59.238 | 1.053 | 3% / 9% | FAIL |
| decode-batch | Q6_K 2048x11008 | 4 | gemm | 30.323 | 38.657 | 1.275 | 2% / 2% | FAIL |
| decode-batch | Q6_K 2048x11008 | 4 | single-calls | 53.804 | 57.051 | 1.060 | 1% / 5% | FAIL |
| decode-batch | Q6_K 2048x11008 | 8 | decode-batch | 112.391 | 116.335 | 1.035 | 3% / 5% | PASS |
| decode-batch | Q6_K 2048x11008 | 8 | gemm | 52.914 | 44.090 | 0.833 | 4% / 2% | PASS |
| decode-batch | Q6_K 2048x11008 | 8 | single-calls | 107.708 | 114.400 | 1.062 | 1% / 4% | FAIL |
| decode-batch | Q6_K 2048x5632 | 1 | decode-batch | 7.308 | 7.677 | 1.051 | 4% / 10% | FAIL |
| decode-batch | Q6_K 2048x5632 | 1 | gemm | 15.050 | 14.415 | 0.958 | 5% / 3% | PASS |
| decode-batch | Q6_K 2048x5632 | 1 | single-calls | 6.849 | 7.295 | 1.065 | 3% / 5% | FAIL |
| decode-batch | Q6_K 2048x5632 | 2 | decode-batch | 14.267 | 14.844 | 1.040 | 4% / 7% | PASS |
| decode-batch | Q6_K 2048x5632 | 2 | gemm | 14.919 | 14.490 | 0.971 | 4% / 3% | PASS |
| decode-batch | Q6_K 2048x5632 | 2 | single-calls | 13.663 | 14.380 | 1.053 | 3% / 3% | FAIL |
| decode-batch | Q6_K 2048x5632 | 4 | decode-batch | 28.494 | 30.177 | 1.059 | 4% / 6% | FAIL |
| decode-batch | Q6_K 2048x5632 | 4 | gemm | 15.148 | 14.653 | 0.967 | 3% / 2% | PASS |
| decode-batch | Q6_K 2048x5632 | 4 | single-calls | 27.124 | 28.760 | 1.060 | 2% / 4% | FAIL |
| decode-batch | Q6_K 2048x5632 | 8 | decode-batch | 57.274 | 59.130 | 1.032 | 4% / 6% | PASS |
| decode-batch | Q6_K 2048x5632 | 8 | gemm | 23.273 | 23.050 | 0.990 | 3% / 3% | PASS |
| decode-batch | Q6_K 2048x5632 | 8 | single-calls | 54.169 | 57.428 | 1.060 | 3% / 4% | FAIL |
| decode-batch | Q8_0 2048x2048 | 1 | decode-batch | 2.938 | 1.415 | 0.482 | 2% / 2% | PASS |
| decode-batch | Q8_0 2048x2048 | 1 | gemm | 5.255 | 4.304 | 0.819 | 1% / 3% | PASS |
| decode-batch | Q8_0 2048x2048 | 1 | single-calls | 3.083 | 1.417 | 0.459 | 0% / 2% | PASS |
| decode-batch | Q8_0 2048x2048 | 2 | decode-batch | 5.856 | 2.786 | 0.476 | 1% / 2% | PASS |
| decode-batch | Q8_0 2048x2048 | 2 | gemm | 5.268 | 4.286 | 0.814 | 1% / 3% | PASS |
| decode-batch | Q8_0 2048x2048 | 2 | single-calls | 6.161 | 2.792 | 0.453 | 1% / 4% | PASS |
| decode-batch | Q8_0 2048x2048 | 4 | decode-batch | 11.678 | 5.622 | 0.481 | 1% / 3% | PASS |
| decode-batch | Q8_0 2048x2048 | 4 | gemm | 5.349 | 4.329 | 0.809 | 2% / 3% | PASS |
| decode-batch | Q8_0 2048x2048 | 4 | single-calls | 12.322 | 5.557 | 0.451 | 9% / 4% | PASS |
| decode-batch | Q8_0 2048x2048 | 8 | decode-batch | 23.377 | 11.175 | 0.478 | 1% / 3% | PASS |
| decode-batch | Q8_0 2048x2048 | 8 | gemm | 8.402 | 7.355 | 0.875 | 2% / 3% | PASS |
| decode-batch | Q8_0 2048x2048 | 8 | single-calls | 24.303 | 11.136 | 0.458 | 2% / 3% | PASS |
| float-path |  |  | type 12 float activation | 3.073 | 3.167 | 1.031 | 2% / 12% | PASS |
| float-path |  |  | type 12 integer decode | 0.600 | 0.606 | 1.008 | 32% / 33% | NOISY |
| float-path |  |  | type 12 lora transposed | 3.068 | 3.023 | 0.985 | 40% / 17% | NOISY |
| float-path |  |  | type 14 float activation | 4.748 | 4.769 | 1.004 | 1% / 12% | PASS |
| float-path |  |  | type 14 integer decode | 1.289 | 1.328 | 1.030 | 7% / 17% | NOISY |
| float-path |  |  | type 14 lora transposed | 5.229 | 5.233 | 1.001 | 3% / 10% | PASS |
| prefill | Q4_K | 128 | a-float-ws | 2319.500 | 2310.960 | 0.996 | 2% / 1% | PASS |
| prefill | Q4_K | 128 | b-float-split4 | 1325.060 | 1318.640 | 0.995 | 4% / 3% | reported |
| prefill | Q4_K | 128 | c-int-scalar | 1534.560 | 1538.380 | 1.002 | 3% / 2% | reported |
| prefill | Q4_K | 128 | d-int-gemm | 280.370 | 285.200 | 1.017 | 7% / 6% | PASS |
| prefill | Q4_K | 741 | a-float-ws | 15809.290 | 15246.290 | 0.964 | 1% / 2% | PASS |
| prefill | Q4_K | 741 | b-float-split4 | 11080.880 | 11394.420 | 1.028 | 3% / 6% | reported |
| prefill | Q4_K | 741 | c-int-scalar | 10428.930 | 10437.470 | 1.001 | 1% / 1% | reported |
| prefill | Q4_K | 741 | d-int-gemm | 1683.590 | 1639.670 | 0.974 | 2% / 5% | PASS |
| prefill | Q5_K | 128 | a-float-ws | 2324.470 | 2315.010 | 0.996 | 2% / 1% | PASS |
| prefill | Q5_K | 128 | d-int-gemm | 282.690 | 272.870 | 0.965 | 6% / 3% | PASS |
| prefill | Q5_K | 741 | a-float-ws | 15816.610 | 15440.530 | 0.976 | 3% / 3% | PASS |
| prefill | Q5_K | 741 | d-int-gemm | 1641.350 | 1637.130 | 0.997 | 2% / 5% | PASS |
| prefill | Q6_K | 128 | a-float-per-row | 4909.180 | 4918.480 | 1.002 | 1% / 1% | PASS |
| prefill | Q6_K | 128 | d-int-gemm | 408.780 | 391.790 | 0.958 | 2% / 4% | PASS |
| prefill | Q6_K | 741 | a-float-per-row | 28428.300 | 28599.770 | 1.006 | 0% / 2% | PASS |
| prefill | Q6_K | 741 | d-int-gemm | 2375.960 | 2325.010 | 0.979 | 2% / 3% | PASS |

scored 99, failed 11, noisy 3 (threshold B/A <= 1.05; spread > 15% is NOISY)
