# aclblasIcamax Test Description

## Test Scope

The formal tests are located in `arch35/`, corresponding to Ascend 950PR:

- `icamax_test.csv`: the first 50 task cases of the full file retained in the original order, for the default CSV-driven test to read;
- `icamax_test_full.csv`: retains the original 1200 task cases, of which 1000 are accuracy and boundary cases and 200 are performance data cases, loaded when `ICAMAX_FULL_CSV=1` is set;
- `icamax_test.cpp`: CSV-driven tests and 2 supplementary tests: null handle, null output address.

The CPU reference actually invokes `cblas_icamax` of the specified library, using its 0-based result plus 1 as the sole golden.
The reference library uses Netlib BLAS, and cannot be replaced by other BLAS implementations with different NaN handling rules.
By default, 50 CSV cases and 2 supplementary tests are registered, totaling 52 items. The full CSV does not participate in the default run.
After setting `ICAMAX_FULL_CSV=1`, all 1200 CSV cases and 2 supplementary tests are registered, totaling 1202 items.
This option is read at test program startup; when unset or the value is not `1`, the first 50 cases are used, without needing to replace files or recompile.
The NPU and golden are determined by exact 1-based integer equality. The 1052 randomly filled cases in the full file are stably partitioned by seed into 526 uniform
and 526 normal distributions, with the real and imaginary parts generated separately.

## Key Semantics

- The complex comparison value is `|Re| + |Im|`.
- Without NaN, multiple maxima return the smallest logical index.
- When `n = 0` or `incx < 1`, 0 is output without reading x.
- Invalid parameters are returned when `n < 0`, x is null in the normal path, or result is null.
- When the comparison value of the first term is NaN, 1 is returned; otherwise subsequent NaNs are ignored, with the result equal to the Netlib reference library.
- Without NaN, the first Inf wins, and subsequent identical Infs do not change the index.

## Build and Run

Execute in the CANN 9.1.0 environment:

```bash
bash build.sh --soc=ascend950 --ops=icamax
export LD_LIBRARY_PATH="$PWD/build:$LD_LIBRARY_PATH"
./build/test/iamax/icamax/icamax_test
```

The test uses the repository common configuration to find the system `libblas`, without setting Icamax-specific reference library options.
The system `libblas` may point to different implementations; when validating per Netlib, specify the Netlib library through the common variable
`REFBLAS_LIB`, and the CBLAS header directory through `REFBLAS_INCLUDE_DIR`.
Also confirm that the same library is loaded at runtime; add its directory to `LD_LIBRARY_PATH` if necessary.
When reconfiguring with a different library, use a new build directory or clear the corresponding configuration cache.
The build mode and compilation options follow the repository unified configuration, without adding optimization options separately for Icamax.

Run the full cases (retaining the preceding environment settings):

```bash
ICAMAX_FULL_CSV=1 ./build/test/iamax/icamax/icamax_test
```

Run only the accuracy and boundary cases in the full file, plus the supplementary tests:

```bash
ICAMAX_FULL_CSV=1 ./build/test/iamax/icamax/icamax_test --gtest_filter='-*TC_PF*'
```

List the registered tests:

```bash
./build/test/iamax/icamax/icamax_test --gtest_list_tests
ICAMAX_FULL_CSV=1 ./build/test/iamax/icamax/icamax_test --gtest_list_tests
```

## arch22 (Atlas A2 / A3)

The `arch22/` directory is the formal test of this operator on Atlas A2 (910B) and Atlas A3 (910_93), registered as the GTest target `icamax_test` with the arch22 branch of
`test/iamax/icamax/CMakeLists.txt`.

Case composition:

- `icamax_test.csv`: 1200 accompanying task cases + 81 `GAUSS_NORM_5_2` normal supplements, totaling 1281;
  of which the 200 `TC_PF_*` are performance cases (all `incx=1`) and need to be excluded in accuracy runs;
- `icamax_test.cpp`: CSV-driven tests + 6 hand-written boundary cases (first/middle/all NaN, Inf, FLT_MAX, ties,
  32-complex grouping, and 4096 tile boundaries).

Dependencies: GoogleTest >= 1.10 (using `SetUpTestSuite` and `INSTANTIATE_TEST_SUITE_P`); the CBLAS golden
must be a Netlib implementation (this task compiles `libcblas.a` + Netlib `libblas.a` with Netlib CBLAS 3.10.0).
OpenBLAS's `cblas_icamax` returns the last index for an all-NaN vector, inconsistent with the task-required Netlib semantics
(result 1 when the first element is NaN), and cannot serve as the golden.

Build and run (A2 uses `ascend910b3`, A3 uses `ascend910_93`):

```bash
bash build.sh --soc=ascend910b3 --ops=icamax
export LD_LIBRARY_PATH="$PWD/build:$LD_LIBRARY_PATH"

# Accuracy: 1081 CSV + 6 hand-written boundaries = 1087 cases
./build/test/iamax/icamax/icamax_test --gtest_filter='-*TC_PF*'

# Performance: 200 TC_PF cases, printing [PERF] case=<name> n=<n> incx=<incx> avg_us=<value> per case
./build/test/iamax/icamax/icamax_test --gtest_filter='*TC_PF*'
```

Expected output: accuracy `[  PASSED  ] 1087 tests.`; performance `[  PASSED  ] 200 tests.`.
The performance criterion is per-case `avg_us <= GPU benchmark * 1.25` (that is, >= 0.8 times the benchmark).
