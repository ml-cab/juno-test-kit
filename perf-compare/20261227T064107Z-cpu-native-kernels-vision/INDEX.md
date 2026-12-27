# Native CPU kernels (AVX-VNNI): vision against the build before them

**Purpose.** The vision comparison for the change gated in
[`20261227T103924Z-cpu-native-kernels-gate`](../20261227T103924Z-cpu-native-kernels-gate/INDEX.md), same two builds, CPU only.

**Result: PASS.** The same answer in every run, in 0.340x the time with `single` prefill and 0.555x with `batched`.

**Host.** Core i5-1240P (16 threads, AVX2, AVX-VNNI), 15.3 GiB RAM, Linux, JDK 25.0.5.1. **Clocks not pinned.** Sides alternate.

**Builds.** A: juno `b8794885`, 256-bit Java kernels, sha256 `e8f90a591ec0f442`. B: the same commit with the change, sha256
`6587c88c0b655ba4`. Both ran from copies outside a git checkout, so the JSON files read `git_commit: unknown`.

## `compare-vision.sh --cpu`, moondream2 Q5_K

`moondream2-q5_k.llamafile` (sha256 `df6cf6bc97999464`), `fixtures/vision-bench.jpg`, "What is in this image?", 743 prompt tokens, 29 generated.
Two rounds, A B A B; the table gives the mean of the two. Bars: latency <= 1.25x, generation t/s >= 0.80x, a reply that is not empty.

| Prefill | Latency A | Latency B | x | Generation A | Generation B | x |
|---|---:|---:|---:|---:|---:|---:|
| `single` (one token at a time) | 89.6 s | 30.5 s | **0.340** | 8.02 | 20.71 | **2.582** |
| `batched` | 29.9 s | 16.6 s | **0.555** | 8.30 | 19.36 | **2.331** |

The reply is the same text in all 8 runs. The rounds of a side differ by at most 5% in latency and 11% in generation.

**LoRA was not run.** Adapters run the float-activation kernels, which the change does not touch, except parts of each layer on Phi-3
models; no Phi-3 adapter was run.

Files: `vision/<prefill>-<side>-<round>.json`.
