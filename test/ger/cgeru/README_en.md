# aclblasCgeru Test Description

This directory contains the functional, boundary, accuracy, and performance tests of `aclblasCgeru` on Ascend 950PR (arch35) and Atlas A2/A3 (arch22). The CSV tests total 1204 groups, covering positive/negative strides, `lda` padding, zero dimensions, invalid parameters, Inf, NaN, extreme values, complex multiplication cancellation, product overflow, and contiguous and non-contiguous access; additionally there are 5 dedicated GTests, verifying the null handle, quick return, the special-value semantics of a zero `y` column, the no-conjugation semantics, and the narrow tall matrices and row count boundaries of the contiguous Reg path. The latter executes 50 shape combination verifications, covering the execution path boundaries of `4096×9`, non-vector-aligned row counts, and `m=4097`.

```text
test/ger/cgeru/
├── cgeru_golden.h / cgeru_param.h / cgeru_perf_common.h   # Common golden / parameters / performance tools
├── arch22/   # Atlas A2/A3 (910B/910_93, CANN 9.1.0)
└── arch35/   # Ascend 950PR (950)
```

## Build

Execute in the ops-blas repository root directory:

```bash
# Ascend 950PR (arch35)
bash build.sh --soc=ascend950 --ops=cgeru
# Atlas A2/A3 (arch22)
bash build.sh --ops=cgeru
```

## Functional and Accuracy Tests

```bash
./build/test/ger/cgeru/cgeru_test
```

The test uses Netlib CBLAS `cgeru` as the golden, with the real and imaginary parts of Complex64 each compared per the FLOAT32 standard: `rtol=2^-10`, `atol=2^-16`, a match ratio of no less than 0.99, and a maximum absolute error not exceeding `max(1e-2, 32*ULP)`. When all 1209 tests pass, the functional and accuracy acceptance passes.

The arch22 cases are driven by the same-named CSV, additionally covering the row fragment boundaries of `m > 2048`, non-unit/negative strides, and padding columns with `lda > m`; the full 1214 cases (1200 task CSV + 14 dedicated) passing constitutes acceptance.

## Performance Test

```bash
./build/test/ger/cgeru/cgeru_perf \
  ./test/ger/cgeru/arch35/gpu_baseline.csv
# arch22
./build/test/ger/cgeru/cgeru_perf \
  ./test/ger/cgeru/arch22/gpu_baseline.csv
```

The performance program first warms up 10 times per case group, and then measures the mean elapsed time of 100 asynchronous invocations with ACL Events. `gpu_baseline.csv` contains the 200 GPU baselines given by the attachment; a group passes when `GPU mean elapsed time / NPU mean elapsed time >= 0.4` (same for arch22 and arch35). The program outputs the NPU mean elapsed time, the GPU/NPU ratio, and the determination group by group, summarizing the results in stderr; it returns 0 only when all 200 groups pass. The arch22 program additionally prints the task specification's per-invocation upper limit comparison column `target_us` for 910B3, for reference.

The typical thresholds of the task specification are: 512×512 no higher than 8.6075us, 1024×1024 no higher than 12.82us, and 2048×2048 no higher than 44.5275us. Performance tests should be executed on an idle target device.
