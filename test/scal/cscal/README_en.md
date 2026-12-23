# aclblasCscal 950PR Test

This directory tests the public interface `aclblasCscal(handle, n, alpha, x, incx)`. `alpha` is a Host complex64 pointer, and `x` is a Device complex64 vector; the 950PR implementation is located in `blas/scal/arch35/`. Building and running require Ascend 950PR, CANN 9.1.0, and a complete Ascend C/ACL development environment; a CPU stub cannot replace device acceptance.

## Build and Run

Run in the repository root directory:

```bash
source /usr/local/Ascend/cann/set_env.sh
bash build.sh --ops=cscal --soc=ascend950
CSCAL_BIN="$PWD/build/test/scal/cscal/cscal_test"
"$CSCAL_BIN" --gtest_list_tests
"$CSCAL_BIN" --gtest_filter='-*TC_PF*'
"$CSCAL_BIN" --gtest_filter='*TC_PF*'
```

By default, `cscal_test.csv` in the same directory as `cscal_test.cpp` is read. `CSCAL_DEVICE` can set the device ID; `CSCAL_CASES` can specify another CSV of the same format, for example `CSCAL_CASES="$PWD/test/scal/cscal/arch35/cscal_extra.csv" "$CSCAL_BIN"`. `CSCAL_REPORT` can specify the per-case result CSV path. GTest registers one test name ending with `TC_*` per row, making it easy for the official acceptance script to extract case by case; the two filters run the non-performance and performance cases respectively. A GTest return of 0 alone does not mean the performance threshold is passed; per-case re-verification is required using the task specification's GPU baselines and the three primary-point caps.

`CscalPlanTest.*` is a host planning regression test that does not initialize the NPU, covering integer upper bounds with ceiling, floating-point bit-pattern classification, tail-core coverage, and invalid core counts. It can be run separately with `"$CSCAL_BIN" --gtest_filter='CscalPlanTest.*'`; these three items are not counted in the official CSV case count and do not replace device acceptance.

## Cases and Determination

| File | Count | Purpose |
|---|---:|---|
| Non-`TC_PF_` items of `arch35/cscal_test.csv` | 1000 | Official accuracy, special values, no-op, negative parameters |
| `TC_PF_` items of `arch35/cscal_test.csv` | 200 | Official performance and computation correctness |
| `arch35/cscal_extra.csv` | 181 | Independent distributions, tails, strides, offsets, and API boundaries |
| `arch35/gpu_baseline.csv` | 200 | GPU baselines of the task package, not the GPU data of this rerun |

The real and imaginary parts are compared separately against Netlib CBLAS: `atol=2^-16`, `rtol=2^-10`, and a matched ratio of at least 0.99; each finite component must also satisfy an absolute error of no more than 0.01 or an ULP count of no more than 32. Inf compares signs, NaN compares categories, and payload is not compared. The task requires that `alpha=(0,0)` write the selected elements as positive zero, so the test keeps a record of the differences from the original CBLAS special-value behavior. no-op, identity, and negative parameter checks verify status codes and that the original storage bytes are unchanged; sentinels and stride gaps are also checked.

Each performance case warms up 10 times and collects 64 valid ACL timeline samples, taking the mean over all of them. Each time, on the same stream, the inputs are restored from pristine Device buffers before the start event; the output after timing is verified again. This metric is the warm-reset stream interval, not Host wall-clock or pure msprof kernel time. The per-case cap is `gpu_ms * 1000 / 0.4`, and for the three primary points the stricter of it and the task specification cap applies: 13.73, 21.2175, and 43.3075 microseconds. Failed items must not be deleted, and the minimum must not replace the mean.

## Historical Acceptance Records

The 2026-09-15 device retest of the original delivery branch `delivery/cscal950-acceptance` recorded official accuracy 1000/1000, supplementary accuracy 181/181, and performance 200/200. The acceptance revision report (including result summary, build hashes, and retest fluctuation notes) and the source version list have been moved into the official repository's [acceptance record directory](./acceptance/20260915); the complete per-case logs and script outputs are subject to the code repository's binary gate and were not migrated with the repo, remaining in the original delivery archive. These records belong to the delivery baseline at that time and cannot replace the new device retest of this PR based on the latest upstream `master`; HBM/register peaks and dedicated-device sanitizer were not run.
