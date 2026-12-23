# aclblasCherkEx Self-Test

Load the CANN environment at the repository root directory, selecting Ascend 950PR. The reference library uses the
`libcblas` and `libblas` of Netlib 3.10.0, with the library paths used by the test program confirmable via `ldd`.
The following example runs on device 0.

```bash
# NETLIB points to the Netlib BLAS 3.10.0 installation directory, containing include/cblas.h and lib/libcblas.so.
export LD_LIBRARY_PATH="$NETLIB/lib:$LD_LIBRARY_PATH"
cmake -S . -B build -DSOC_VERSION=ascend950 -DBUILD_TEST=ON -DTEST_NAMES=cherk_ex \
  -DCMAKE_BUILD_TYPE=Release -DASCEND_CANN_PACKAGE_PATH="$ASCEND_HOME_PATH" \
  -DOPS_BLAS_REFBLAS_MODE=system -DREFBLAS_INCLUDE_DIR="$NETLIB/include" \
  -DREFBLAS_LIB="$NETLIB/lib/libcblas.so" -DREFLAPACK_LIB:STRING=
cmake --build build --target cherk_ex_test -j4
export BLAS_DEVICE_ID=0
bin=./build/test/herk/cherk_ex/cherk_ex_test
"$bin" --gtest_filter='*-*TC_PF_*'
"$bin" --gtest_filter='*TC_PF_*'
```

The [official cases](arch35/cherk_ex_test.csv) contain 1000 accuracy and parameter cases, and 200 performance cases.
The accuracy reference is the column-major `cblas_cherk`. The two signed components of complex-int8 are converted separately
to FP32. The mixed errors of the real and imaginary parts are counted separately, with both absolute and relative thresholds being $2^{-13}$, a pass ratio
of at least 99%, and the error of each component not exceeding $\max(0.01,32\,\mathrm{ULP})$.
The test also checks the other triangle and column padding byte by byte. Setting `CHERK_EX_FREEZE_DIR` can export the inputs and reference outputs per case.

Performance tests warm up 5 times, then execute 10 times. The `[PERF]` printed by the test program comes from ACL events, for regression use.
Formal performance acceptance uses the kernel task duration of `msprof op` on 950PR.
If one invocation launches multiple kernels, the sum of each kernel's duration is that invocation's elapsed time.

```bash
python3 test/herk/cherk_ex/profile_cases.py --binary "$bin" --library build/libops_blas.so \
  --device 0 --output ./prof_cherk_ex
```

The script invokes `msprof op --aic-metrics=BasicInfo`. Each group retains the raw GTest log and
`OpBasicInfo*.csv`, matching each invocation by kernel name and launch sequence number, and then summing the per-core elapsed times
of invocations 6 to 15. Results are written into `performance.csv`. Using the original commands on the same build can continue the previous collection.
For single-case re-verification, add `--select TC_PF_1145`, in which case the collector first skips the five warm-ups and saves only the subsequent ten.

Compare after unifying units with the `gpu_ms` of the [official GPU baseline](arch35/gpu_baseline.csv).
The NPU elapsed time of each case must be no more than 2.5 times the GPU's,
and the arithmetic mean of the GPU/NPU elapsed time ratios of all cases must be at least 0.5.

## Frozen Data Re-verification

After extracting the frozen data of the acceptance package, `CHERK_EX_CASEPACK` points to the directory containing `inputs/` and `golden/`.
The following targets read the frozen A, initial C, and Netlib reference C case by case, using the same
component thresholds and triangular write-protection checks as the regular accuracy tests.

```bash
cmake --build build --target cherk_ex_frozen_test -j4
export CHERK_EX_CASEPACK=/path/to/aclblasCherkEx-data
export CHERK_EX_CASE_CSV="$PWD/test/herk/cherk_ex/arch35/cherk_ex_test.csv"
build/test/herk/cherk_ex/cherk_ex_frozen_test
```
