# aclblasStrsm Test Guide

## Test Scope

`arch35/strsm_test.csv` is a CSV-driven case set, combined with 3 independent negative tests in `arch35/strsm_test.cpp` (`NullHandle` / `NullAlpha` / `NullB`), organized in three layers: L0 / L1 / L2:

- `TC_L0_` functionality and boundaries: side / uplo / trans / diag basic combinations, `m==0` / `n==0` quick-return, minimal shapes, `alpha==0` zeroing, non-square B, negative dimensions and lda.
- `TC_L1_` combinations and negative extensions: UNIT / NON_UNIT full combinations, prime dimensions, special alphas (very large / very small / negative), invalid enums (side / uplo / trans / diag), lda / ldb out of bounds (including 0 and negative), A-side NaN / Inf propagation, and A / B null pointers (including the valid combination of `alpha==0` with `A==nullptr`).
- `TC_L2_` device paths and large shapes: SIMT / blocked dispatch boundaries, RIGHT large-n workspace layouts (the two temp layouts of trans=N and trans=T/C), blocked-path UNIT / NON_UNIT large-m cases, and unaligned lda / ldb padding.

Case fields (CSV columns): `side / uplo / trans / diag / m / n / alpha / a / b / lda / ldb / random_seed / expect_result / mere_threshold / mare_multiplier`. The `a` and `b` columns use the fill syntax of `test/frame/fill.h`; `NULLPTR` denotes a null pointer, and `VALUE_NAN` / `VALUE_INF` denote special-value fills.

## Case Construction Conventions

- The case fixture uniformly adds a boost of `max(5, aDim)` to the A diagonal elements of NON_UNIT cases, and zeroes the unreferenced triangle per uplo; the `RANDOM_ILLCOND` mode does no boost.
- UNIT cases do not read the stored diagonal element, so the boost has no effect on the solve results.
- The large-m cases of the blocked path (`aDim > 128`) use diagonally dominant construction with `RANDOM_NORM_{0.4/aDim}` for A: off-diagonal magnitudes of `±0.4/aDim`, with a column-sum upper bound of about 0.4, away from singular and ill-conditioned regions, ensuring the CPU golden and device results are comparable under the same accuracy framework. Do not use "UNIT large-m with random full-magnitude A" as the passing criterion—unit-diagonal triangular solves have condition numbers growing with m under random full-magnitude inputs, and the differences between golden and implementation are dominated by the problem's ill-conditioning (reproducible MARE at the 1e-2 magnitude), not reflecting operator defects.

## Accuracy Standards

The golden uses `aclblasStrsm_cpu` of `strsm_golden.h` (going through the system BLAS's `cblas_strsm` through `cblas_compat.h`). The validation order is consistent with `aclblasStrsm` / `ValidateStrsmParams` of the operator implementation `blas/trsm/arch35/strsm_host.cpp`: handle → enums and dimensions → alpha → `m==0||n==0` quick-return → B / A → lda / ldb lower bounds.

Accuracy determination uses `MereMareStrategy` (`test/frame/verify.h`): MERE < 2^-13 and MARE < 10 × 2^-13, with thresholds overridable per case through the `mere_threshold` / `mare_multiplier` columns; when the golden and output are both NaN / both Inf, it skips as equal, and one-sided non-finite values count as mismatches; near-zero elements with |golden| below the MERE threshold are skipped in statistics, but outputs exceeding the absolute fallback (default 1e-2) count as violations.

## Environment

- Hardware: Ascend 950PR / Ascend 950DT (strsm has only the arch35 implementation; arch22 SoCs such as Atlas A2 / A3 have no corresponding operator and are skipped automatically at build time; UT must run on a 950 real machine)
- Reference the ctrsm test guide: `test/trsm/ctrsm/README.md`

## Compilation

Run in the ops-blas root directory:

```bash
bash build.sh --soc=ascend950 --ops=strsm
```

Or build the test target directly with CMake (adjust the Netlib paths per the actual environment; the system's `libblas.so.3` may point to OpenBLAS through alternatives):

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DREFBLAS_LIB=/usr/lib/x86_64-linux-gnu/blas/libblas.so.3 \
  -DREFBLAS_INCLUDE_DIR=/usr/include/x86_64-linux-gnu \
  -DSOC_VERSION=ascend950 \
  -DBUILD_TEST=ON \
  -DTEST_NAMES=strsm
cmake --build build --target strsm_test -j2
```

## Running

```bash
export ASCEND_RT_VISIBLE_DEVICES=0

# Full CSV cases + independent negative tests
./build/test/trsm/strsm/strsm_test

# CSV-driven cases only
./build/test/trsm/strsm/strsm_test --gtest_filter='Strsm/StrsmArch35Test.CsvDriven/*'

# Single-case triage (example)
./build/test/trsm/strsm/strsm_test --gtest_filter='*TC_L2_042*'
```

If the device is not logical card 0, change `ASCEND_RT_VISIBLE_DEVICES` to the device number assigned by the acceptance environment.
