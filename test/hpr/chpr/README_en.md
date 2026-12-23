# aclblasChpr Test Description

Ascend 950PR / Ascend 950DT (arch35), CANN 9.1.0, C++17. The accuracy golden must link the `cblas_chpr` of **Netlib BLAS 3.10.0**; explicitly specify the header files and libraries of that version at build time, and retain records of the CMake configuration, dynamic library dependencies, and version sources.

## Test Content

arch35 adopts the arch22 layout of `chpr_test.cpp`, `chpr_npu_wrapper.h`, and `chpr_test.csv`. The shared `chpr_param.h` supports both the old columns `x/ap` and the task package columns `x_fill/ap_fill`, supporting `null` / `NULLPTR` alpha. The test implementation of arch22 remains as is.

`arch35/chpr_test.csv` comes as is from the task package, totaling 1200 rows (1000 accuracy + 200 `TC_PF_`). The test checks row counts and duplicate IDs at loading; the original cases are not regenerated or trimmed. Accuracy categories are TC_L0 4, TC_SQ 46, TC_AB 16, TC_INC 12, TC_FL 12, TC_CV 16, TC_ED 25, TC_EX 869.

Extra GTest unit tests are named independently:

- `HandleAndQuickReturnPrecedence`: a null handle returns the handle error with priority; with a valid handle, it verifies that negative n returns a parameter error, and n=0 with null pointers/invalid attributes still quick-returns success.
- `GmFallbackAndWideStride`: n=4097 with UPPER/incx=+17 and LOWER/incx=-17 covers the GM read path exceeding the UB cache limit; n=1/incx=INT_MAX, and n=2/incx=±65537 cover large-stride address computation. Uses finite moderate values with a fixed seed, the full Netlib golden, and x byte preservation checks.
- `ScalarNonfiniteAndZeroColumns`: alpha is NaN, +Inf, -Inf, with UPPER/incx=+3 and LOWER/incx=-3, and the logical x mixing zero and non-zero complex numbers, verifying the Netlib zero-column skip semantics, non-finite results, and diagonal imaginary part zeroing.
- `SeededUniformNormalAndAsyncStreams`: 8 uniform and 8 normal input groups with a fixed seed, with real/imaginary parts sampled independently and real alpha also 50% each; covering positive/negative strides up to 7, diagonal imaginary part garbage values/NaN, logical x zero elements, exact preservation of alpha=±0, and consecutive asynchronous calls on two independent streams.

All packed outputs are verified separately by real and imaginary parts. The authoritative criteria are rtol=atol=2^-13, finite-component matched_ratio≥0.99, and per-point error≤max(0.01,32×ULP(golden)); non-finite components are counted separately per the task's NaN/NaN, same-sign Inf/Inf, and NaN/Inf equivalence rules. Finite/non-finite mixtures are judged as failures. The updated diagonal imaginary parts must be zero; the entire ap bytes are preserved when alpha=0; the full physical buffer bytes of x are preserved. The CSV MERE/MARE only output supplementary results. Invalid n/incx directly invokes the actual API before allocation to verify return codes.

## Build and Accuracy Reproduction

The following is configured per the isolated Netlib directory layout of Ubuntu x86_64; `NETLIB_ROOT` points to the dependency extraction directory. The example dependencies come from the `3.10.0-2ubuntu1` packages of `libblas3`, `libblas-dev`, and `liblapack3`, downloadable to an independent directory with `apt download`, and then extracted to `NETLIB_ROOT` with `dpkg-deb -x`. Keep the system alternatives configuration. `libblas-dev` provides `cblas-netlib.h`; create the `cblas.h -> cblas-netlib.h` symbolic link in that isolated include directory.

First load the actual CANN 9.1.0 environment script, confirming that `ASCEND_HOME_PATH` is set, then run from the repository root directory:

```bash
export NETLIB_ROOT=/path/to/deps/netlib
export NETLIB_INCLUDE="${NETLIB_ROOT}/usr/include/x86_64-linux-gnu"
export NETLIB_BLAS="${NETLIB_ROOT}/usr/lib/x86_64-linux-gnu/blas"
export NETLIB_LAPACK="${NETLIB_ROOT}/usr/lib/x86_64-linux-gnu/lapack"
test -f "${NETLIB_INCLUDE}/cblas-netlib.h"
test -e "${NETLIB_INCLUDE}/cblas.h" || ln -s cblas-netlib.h "${NETLIB_INCLUDE}/cblas.h"
export EAGER_LIBRARY_PATH="${ASCEND_HOME_PATH}/lib64"
export LD_LIBRARY_PATH="${NETLIB_BLAS}:${NETLIB_LAPACK}:${EAGER_LIBRARY_PATH}:${PWD}/build:${LD_LIBRARY_PATH}"
cmake -S . -B build \
  -DBUILD_TEST=ON -DTEST_NAMES=chpr -DSOC_VERSION=ascend950 \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="${ASCEND_HOME_PATH}/lib64/cmake" \
  -DREFBLAS_INCLUDE_DIR="${NETLIB_INCLUDE}" \
  -DREFBLAS_LIB="${NETLIB_BLAS}/libblas.so.3.10.0" \
  -DREFLAPACK_LIB="${NETLIB_LAPACK}/liblapack.so.3.10.0"
cmake --build build --target chpr_test chpr_bench -j8
ldd build/test/hpr/chpr/chpr_test
export BLAS_DEVICE_ID=0
export CHPR_TEST_CSV="${PWD}/test/hpr/chpr/arch35/chpr_test.csv"
./build/test/hpr/chpr/chpr_test \
  --gtest_filter='*ChprArch35Test.*' \
  --gtest_output=xml:chpr_gtest.xml
```

Check that `libblas.so.3` and `liblapack.so.3` in `ldd` resolve to the preceding isolated directories, and retain that output and the dependency package version records. The preceding filter runs all 1200 CSV cases and the 4 supplementary tests; functional/accuracy can use `--gtest_filter='*ChprArch35Test.*-*TC_PF_*'` (1000+4), and performance case correctness can use `--gtest_filter='*ChprArch35Test.CsvDriven/TC_PF_*'` (200). Check the process exit code, GTest total, failure count, and skip count, and retain the XML, console log, and per-component `CHPR_METRIC` records. Pass the CSV absolute path to the binary through `CHPR_TEST_CSV`, with the device number using the framework's `BLAS_DEVICE_ID`.

## Official Performance Reproduction

`chpr_bench` is an independent application, already registered in this directory's CMake for arch35 as `ops_blas_add_tests(${OPS_BLAS} chpr_bench)`. It reads all 200 PF cases, completing each case's data preparation and H2D in advance, then invokes 5 warmups and 51 samples; each API must return SUCCESS, synchronizing successfully before outputting the `CHPR_BENCH` JSON. The application has no golden computation. `--all` is convenient for ordinary runs; `--case ID` is repeatable, and `--case-list FILE` accepts one ID per line, executing uniformly in the original CSV order.

```bash
./build/test/hpr/chpr/chpr_bench --all
msprof op --help
msprof op --warm-up=5 --launch-count=56 \
  --kernel-name=_Z11chpr_kernelPhS_14ChprTilingData \
  --aic-metrics=BasicInfo --output=/path/to/profile \
  ./build/test/hpr/chpr/chpr_bench \
  --case TC_PF_1001 --warmup 5 --iterations 51
```

Fill `--kernel-name` with the actual CHPR kernel name in the compiled artifact, with `Op Name` being `chpr_kernel` in the CSV. The example collects 56 invocations of a single case, excluding the application's first 5, and separately counts the `Task Duration(us)` of the first 10 and all 51 subsequent invocations in `OpBasicInfo.csv`. The profiler's own 5 replay warmups are not counted as application samples. Determine all 200 performance cases separately by GPU_us/NPU_us≥0.4 against the GPU benchmarks of the task specification and task attachment, retaining the actual commands, application logs, and raw profiler data; the GTest walltime is not used for performance determination.

Tool behavior basis: [official msOpProf parameter documentation](https://github.com/Ascend/msopprof/blob/master/docs/en/user_guide/msopprof_user_guide.md), [official OpBasicInfo field definitions](https://github.com/Ascend/msopprof/blob/master/docs/en/user_guide/msopprof_performance_data.md). The default kernel replay clears L2; retain the `--help` and collection parameters of the actually installed tool, noting that mode in the report.
