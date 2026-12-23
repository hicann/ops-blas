# aclblasCtrsm Test Guide

## Test Scope

`arch35/ctrsm_test.csv` contains 1200 cases:

- 1000 functional, accuracy, and parameter validation cases, covering the 24 combinations of side / uplo / trans / diag, square and rectangular shapes, lda / ldb padding, UNIT / NON_UNIT, special alphas, Inf / NaN, and negative inputs.
- 200 `TC_PF_` performance cases, each individually verified with `GPU/NPU > 0.4`, where `TC_PF_1001`, `TC_PF_1002`, and `TC_PF_1003` correspond to the three examples in the task specification table.
- `CtrsmArch35Test.NullHandle` additionally verifies the null-handle return value.
- `CtrsmRegression` additionally contains 12 regressions: replacing `TC_FL_110/116/117` with the four seeds 7, 42, 20260911, and 20260912, covering extreme A, extreme B, and Inf B. The official CSV stays as-is.
- `CtrsmTailRegression` additionally contains 408 regressions: covering all 32B remainders of 65~71, 255/1025, 257/255, and 255/511, plus dispatch/blocking boundaries 63/32, 64/31, 64/32, 65/33, 127/63, 128/64, and 129/65. Each shape covers all 24 side/uplo/trans/diag combinations, positive/negative complex alphas, and lda+3/ldb+5 padding; the real part, imaginary part, and padding invariance are checked.
- `RejectUnrepresentableBlockedLayout` checks 8 groups of super-large dimensions for both left and right modes, rejecting unrepresentable Matmul row strides / matrix byte sizes before allocating the workspace or launching the kernel.
- `NumericalPathBoundaries` verifies large-number division, zero right-hand sides with Inf coefficients, and alpha=1 with Inf right-hand sides on 5 shapes, 15 input groups in total.
- `ScaledDiagonalAllOperations` verifies 1e20 large numbers and 1e-20 small right-hand sides separately on 14 shapes and 24 combinations, 672 input groups in total, checking real/imaginary parts and padding; the NON_UNIT diagonal is at least order+5, following the task specification's away-from-zero requirement, and the UNIT diagonal and unreferenced triangle use NaN poisoning.
- `NonFiniteAllOperations` verifies positive/negative Inf right-hand sides, NaN right-hand sides, and zero right-hand sides with Inf coefficients on 3 dispatch boundaries, 24 combinations, and two alphas, 576 input groups in total. Non-finite results are compared per Netlib components, and NaN is not automatically treated as passing.
- `OffsetBuffersAndUserWorkspace` verifies A/B offset by one complex element, B front/back sentinels, empty workspace rejection, insufficient space returning ALLOC_FAILED, sufficient user workspace computation, and restoring the default workspace.

The blocked preparation stage checks only valid inputs, without reading the UNIT diagonal and the unreferenced triangle. On detecting non-finite numbers, large magnitudes, or too-small diagonals, the device side uses compensated SIMT solving; other inputs keep the Cube path. This dispatch does not depend on case numbers, and does not read matrices on the Host or add stream synchronization.

The accuracy golden is generated with the task specification's designated Netlib BLAS `cblas_ctrsm`. The real and imaginary parts of COMPLEX64 are verified separately per the FLOAT32 standard: `rtol=2^-10`, `atol=2^-16`, `matched_ratio>=0.99`, while satisfying the maximum absolute error limit. The accuracy checks of performance cases execute outside the timing interval.

OpenBLAS provides the same-named CBLAS interface, but its extreme-value and Inf / NaN results may differ from Netlib's, and it cannot replace this task's acceptance Golden. Also confirm the link path and the actually loaded path at run time; the system default `libblas.so.3` may point to OpenBLAS through alternatives.

## Environment

- Hardware: Ascend 950PR
- Target CANN: 9.1.0
- Currently measured on-device CANN: 9.1.0 official release
- ASC compilation optimization: `-O3`

```bash
# Change CANN_HOME to the directory where set_env.sh resides on the local machine.
CANN_HOME=/usr/local/Ascend/cann-9.1.0
source "$CANN_HOME/set_env.sh"
export EAGER_LIBRARY_PATH="$ASCEND_HOME_PATH/x86_64-linux/lib64"
```

Adjust `EAGER_LIBRARY_PATH` per the actual CANN installation directory. The include path is derived uniformly by the build system from
`ASCEND_CANN_PACKAGE_PATH`, with no manual export needed. The paths above have been verified on the
Ascend 950PR / CANN 9.1.0 official release environment.

## Compilation

Run in the ops-blas root directory:

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DREFBLAS_LIB=/usr/lib/x86_64-linux-gnu/blas/libblas.so.3 \
  -DREFBLAS_INCLUDE_DIR=/usr/include/x86_64-linux-gnu \
  -DSOC_VERSION=ascend950 \
  -DBUILD_TEST=ON \
  -DTEST_NAMES=ctrsm
cmake --build build --target ctrsm_test -j2
```

The example Netlib paths correspond to this x86_64 Ubuntu environment; other environments should specify the actually installed Netlib library and `cblas.h` directory.

Source files are collected automatically by the repository's architecture directory discovery mechanism, and the optimization level follows the build mode. Under Release,
you can confirm in the verbose build log that the compile command of `ctrsm_*kernel.cpp` includes `-O3`, without additionally overriding Debug's optimization level.
The unified kernel source `ctrsm_kernel.cpp` uses source-level `#pragma clang fp contract(off)`, preserving the step-by-step rounding of ordinary multiply-adds in error compensation;
explicit `fmaf` is still used to compute fused residuals. No modification of the top-level CMake or unified compilation options is needed for this operator.

Acceptance uses the complete `Release` build. After configuration, check `build/CMakeCache.txt` for
`CMAKE_BUILD_TYPE:STRING=Release`, and confirm that what is actually loaded is the current build directory's `libops_blas.so`.
Adding `-O3` only for device kernels is not equivalent to full Release verification. To compare against Debug, use a separate
`build_debug` directory with explicit `-DCMAKE_BUILD_TYPE=Debug`, avoiding mixed binaries and logs.

## Running

```bash
export LD_LIBRARY_PATH="$PWD/build:/usr/lib/x86_64-linux-gnu/blas:$ASCEND_HOME_PATH/x86_64-linux/lib64:$LD_LIBRARY_PATH"
export ASCEND_RT_VISIBLE_DEVICES=0

# Confirm that libblas.so.3 points to the Netlib directory and libops_blas.so points to this build directory
ldd ./build/test/trsm/ctrsm/ctrsm_test

# 1000 CSV functional/accuracy cases + 6 independent tests + 12 special-value regressions + 408 tail-block regressions
./build/test/trsm/ctrsm/ctrsm_test --gtest_filter=-\*TC_PF\*

# Reproduce separately the official non-PF set (1001 items) and the new regressions (12 items)
./build/test/trsm/ctrsm/ctrsm_test --gtest_filter='Ctrsm/CtrsmArch35Test.*:CtrsmArch35Test.NullHandle-*TC_PF*'
./build/test/trsm/ctrsm/ctrsm_test --gtest_filter='*TC_REG*'

# Cover all 32B tail-block remainders and sizes like 255×1025, with all side/uplo/trans/diag combinations
./build/test/trsm/ctrsm/ctrsm_test --gtest_filter='*TC_TAIL*:*RejectUnrepresentableBlockedLayout*'

# Numerical boundaries, extremes and Inf of all operation combinations, offsets, and user workspace
./build/test/trsm/ctrsm/ctrsm_test --gtest_filter='CtrsmArch35Test.*'

# Quick triage of the three example cases (cannot replace full performance acceptance)
./build/test/trsm/ctrsm/ctrsm_test \
  --gtest_filter='*TC_PF_1001:*TC_PF_1002:*TC_PF_1003'

# Full 200 performance cases, including CBLAS accuracy checks outside the timing interval
./build/test/trsm/ctrsm/ctrsm_test --gtest_filter='*TC_PF*' > ctrsm_performance.log 2>&1

# Complete all 1626 GTest items at once and verify performance (the independent tests additionally contain the input combinations above)
./build/test/trsm/ctrsm/ctrsm_test > ctrsm_full.log 2>&1
```

All 200 performance cases first perform 10 warmups, then sample 51 times through ACL Runtime Events.
Timing covers the device execution of one complete `aclblasCtrsm` invocation, including the prepare, solve, and writeback kernels,
and excludes the Device-to-Device restoration of input B or the CPU Golden. The whole-test wall-clock time printed by GTest cannot be used as NPU elapsed time.

The GPU baselines come from the task-supplied `arch35/gpu_baseline.csv`, with the raw unit in ms, converted to us before comparison.
Matching is by the complete `(m,n,side,uplo,trans,diag)` parameters; duplicate parameters must have identical baselines.
Each case must satisfy `GPU_us / average_us > 0.4`; equaling 0.4 also fails.
Missing baselines, missing warmups, insufficient samples, accuracy failures, missing results, or ratios below the threshold all cannot determine acceptance as passed.
The following lists only the three example caps in the task specification table; the other 197 cases equally execute the full ratio gate:

| Case | m, n | side / uplo / trans / diag | Cap (us) |
|---|---|---|---:|
| TC_PF_1001 | 256, 256 | LEFT / UPPER / N / NON_UNIT | 266.06 |
| TC_PF_1002 | 512, 512 | LEFT / LOWER / N / NON_UNIT | 558.6 |
| TC_PF_1003 | 1024, 1024 | RIGHT / UPPER / T / NON_UNIT | 1488.72 |

The run results must simultaneously satisfy: functional/accuracy and regression sets `1426/1426 PASSED` (official non-PF 1000 items, special-value regressions 12 items, tail-block regressions 408 items, independent tests 6 items),
the complete PF set `200/200 PASSED`, and a test program exit code of 0.
Check the `[CTRSM_PERF]` records in the logs one by one, confirming that the 200 official PF cases have no missing items,
`warmup=10`, `samples=51`, and `gpu_npu_ratio>0.4`.
A single run of the complete set should be `1626/1626 PASSED`. Each case's real and imaginary part statistics must also pass individually.
If the device is not logical card 0, change `ASCEND_RT_VISIBLE_DEVICES` to the device number assigned by the acceptance environment.
