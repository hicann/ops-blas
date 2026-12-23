# STRMM Test

## Atlas A2/A3 (arch22)

`arch22/strmm_test.csv` keeps the first 25 cases of the September aclblasStrmm task package,
for CI smoke tests. The fixed version of the complete 1200-case CSV (1000 accuracy cases and 200 performance cases)
and its verification information are in [Requirement Issue #525](https://gitcode.com/cann/ops-blas/issues/525).
The test uses the repository CSV/GTest framework, and additionally contains dedicated regressions for triangular reads, unit diagonals, padding, in-place writes, special values,
and finite large-number overflow; the dedicated tests are not affected by CSV slimming.

### Build and Netlib Dependencies

The task specification designates STRMM of the Netlib reference BLAS as the Golden. On some systems, `libblas.so`
actually points to OpenBLAS/BLIS, while openEuler's Netlib library exports only the Fortran `strmm_`,
without a CBLAS wrapper. Therefore, `arch22/strmm_test_netlib.cpp` is kept as the test adapter:
it resolves `strmm_` from an independent library handle, rejects OpenBLAS/BLIS, and checks the triangle Inf and zero-B semantics,
preventing other BLAS in the same process or `LD_PRELOAD` from replacing the Golden.

Dependency validation is placed directly in this directory's existing `CMakeLists.txt`, effective only for arch22, without adding a separate
CMake file or build entry. At the configure stage, the same adapter probes the reference library, setting the actual library path and dynamic loading
link dependencies; this is the test configuration that guarantees the task-designated Golden is usable, not the operator build configuration.
arch35 still uses the original test and build paths.

In the A2/A3 environment with CANN 9.1.0, run from the repository root directory:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export INCLUDE_PATH="$ASCEND_HOME_PATH/include"
export EAGER_LIBRARY_PATH="$ASCEND_HOME_PATH/lib64"
cmake -S . -B build -DSOC_VERSION=ascend910b3 -DBUILD_TEST=ON -DTEST_NAMES=strmm \
  -DREFBLAS_LIB=/usr/lib64/libblas.so -DREFBLAS_INCLUDE_DIR=/usr/include/openblas \
  -DSTRMM_NETLIB_LIB=/usr/lib64/libblas.so
cmake --build build --target strmm_test -j
```

The paths above are openEuler examples; other systems should specify the actual `cblas.h` and the **LP64 Netlib
reference BLAS shared library**. Configuring with an explicitly specified invalid library fails, without falling back to other implementations.
When `STRMM_NETLIB_LIB` is not specified, the common `REFBLAS_LIB` and the compiler's default library directories are checked.
It can also be passed to the repository build entry through environment variables:

```bash
STRMM_NETLIB_LIB=/usr/lib64/libblas.so bash build.sh --ops=strmm --soc=ascend910b3 --device=0
```

The configure log outputs `STRMM Netlib golden: <real path> (sha256=...)`;
the first golden generation at run time outputs `[STRMM golden] Netlib strmm_: <actually loaded path>`.
This validation requires native configuration on the test host, and cross-compiled run probing is not supported.

### Accuracy Tests

The default CSV runs only the first 25 cases and the dedicated tests. Before full accuracy verification or the performance collection in the next section,
obtain the complete CSV from [Requirement Issue #525](https://gitcode.com/cann/ops-blas/issues/525), verify the
SHA-256, replace `test/trmm/strmm/arch22/strmm_test.csv` in the local test workspace, then reconfigure and rebuild.
The complete CSV should not be resubmitted to this PR; the default 25-case CSV does not contain `TC_PF_*` performance cases.

```bash
./build/test/trmm/strmm/strmm_test --gtest_filter='*-*TC_PF*' \
  --gtest_output=xml:build/strmm_accuracy.xml
./build/test/trmm/strmm/strmm_test --gtest_filter='*TC_PF*' \
  --gtest_output=xml:build/strmm_perf_accuracy.xml
```

After restoring the complete CSV, the first command runs the 1000 accuracy cases and dedicated tests, and the second also performs Netlib accuracy comparison
on the 200 performance cases, which takes longer.
Accuracy-only tests can use GTest sharding, with each shard writing independent logs/XML; do not run other NPU tasks in parallel during performance collection.

### Performance Collection

Performance tests are disabled by default; first restore the complete CSV per the previous section, then explicitly run `DISABLED_PerfAll`,
which traverses its 200 performance cases.
Each case executes 5 warmups and a default of 20 valid invocations, without repeating the CPU Golden inside the measurement loop.
Collect in batches using `STRMM_PERF_FIRST` and `STRMM_PERF_COUNT`; the output directory should not yet exist:

```bash
for first in 0 25 50 75 100 125 150 175; do
  STRMM_PERF_SAMPLES=20 STRMM_PERF_FIRST="$first" STRMM_PERF_COUNT=25 \
    msprof op --aic-metrics=BasicInfo --warm-up=5 \
    --launch-skip-before-match=0 --launch-count=5000 \
    --output="build/strmm_basicinfo_${first}" \
    --application='./build/test/trmm/strmm/strmm_test --gtest_filter=*DISABLED_PerfAll --gtest_also_run_disabled_tests'
done
```

For statistics, exclude the first 5 invocations of each case by execution order, sum all necessary kernel elapsed times of one invocation,
then average over the 20 valid invocations; counting only GEMM, discarding high values, or mixing in other NPU tasks is not allowed.
Performance results, verification reports, and personal analysis scripts are not submitted as upstream source content.

The test uses logical device 0 inside the container; confirm the device mapping before running. This document provides reproduction steps and does not mean
A3 real-machine verification or official acceptance has been completed.

## Ascend 950 (arch35)

Continue using `arch35/strmm_test.cpp` and `arch35/strmm_test.csv`,
selecting the corresponding SOC through the repository build entry; it is not affected by arch22's Netlib-specific configuration.
