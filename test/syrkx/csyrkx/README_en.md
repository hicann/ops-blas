# aclblasCsyrkx Test

This directory provides the `aclblasCsyrkx` test for Ascend 950. The test loads parameters from `arch35/csyrkx_test.csv` and computes reference results using the CBLAS of Netlib BLAS 3.10.0. At build time, specify the reference library headers and `libcblas.so` through `REFBLAS_INCLUDE_DIR` and `REFBLAS_LIB`; at run time, also ensure that its dependent Netlib `libblas.so` can be found by the dynamic linker.

Set `NETLIB_INCLUDE_DIR` and `NETLIB_LIB_DIR` to point to Netlib's header directory and library directory respectively, and configure and build the test in the repository root directory:

```bash
cmake -S . -B build -DSOC_VERSION=ascend950 -DBUILD_TEST=ON \
  -DTEST_NAMES=csyrkx -DREFBLAS_INCLUDE_DIR="${NETLIB_INCLUDE_DIR}" \
  -DREFBLAS_LIB="${NETLIB_LIB_DIR}/libcblas.so"
cmake --build build --target csyrkx_test -j4
```

`CSYRKX_TEST_CSV` can specify the complete case CSV; otherwise the test searches in turn beside the executable and in the source directory for the CSV. The device is specified by `BLAS_DEVICE_ID`.

Run the case integrity self-check and the memory check:

```bash
python3 test/syrkx/csyrkx/run_self_test.py \
  --binary build/test/syrkx/csyrkx/csyrkx_test --output output/csyrkx-self-test
python3 test/syrkx/csyrkx/run_memcheck.py \
  --binary build/test/syrkx/csyrkx/csyrkx_test --output output/csyrkx-memcheck
```

The output directories must not exist; `--csv` and `--device` can specify the CSV and device. The self-check runs the accuracy checks of non-performance cases and the execution checks of performance cases separately, with the latter not serving as accuracy or performance acceptance; `--include-pf-golden` can additionally run golden comparison of performance inputs. The memory check requires `mssanitizer` installed that matches the device environment. For more parameters, see each script's `--help`.

The memory check covers parameter validation, direct/ordered/Cube routing, long-K dual partitions, non-contiguous layouts, and the NaN, Inf, magnitude threshold, and raw-C risk fixes. The script starts processes per case, verifies the GTest execution results, the paired instrumentation records of the corresponding kernels, and the complete diagnostic logs, and outputs `memcheck_summary.json`; missing instrumentation records or any memory diagnostics are judged as failure. The self-check outputs `self_test_summary.json`, verifying the CSV, discovered, and executed test names item by item, rejecting failed, skipped, or unexecuted cases.

The cross-shape workspace reuse test can also be checked separately in the same process. The following command uses `MixedOverflowChunkRepair` as an example:

```bash
binary=$(realpath build/test/syrkx/csyrkx/csyrkx_test)
mkdir -p output
mkdir -m 700 output/csyrkx-workspace-memcheck
(
  cd output/csyrkx-workspace-memcheck
  CSYRKX_MODE=accuracy GTEST_FILTER=CsyrkxIndependentTest.MixedOverflowChunkRepair \
    mssanitizer --tool=memcheck --leak-check=yes --log-file="$PWD/memcheck.log" "$binary"
)
```

You can replace the test name with `NonfiniteComplexTermsDespiteFiniteRealPlanes` or `InputRiskThresholdBoundary`; using `--tool=racecheck` runs the race check. When running manually, verify the complete diagnostic logs, the instrumentation start/end records, and the GTest results; the process exit code alone cannot determine passing. The coverage of per-shape and cross-shape memory checks differs.
