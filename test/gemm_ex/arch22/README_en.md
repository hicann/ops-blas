# GemmEx / SgemmEx / CgemmEx arch22 Self-Verification

## Test Entries of the Three APIs

The task specification §5 unifies the test code of the three APIs in `test/gemm_ex/`. The arch22 tests share `../gemm_ex_param.h` and `../gemm_ex_contract_test.h`, loading cases from the three CSVs respectively and invoking their respective public APIs; there is no need to duplicate a set of same-content parameter and wrapper files per API.

| API | Test Driver and CSV Prefix | Shared Contract Entry | Actual Public API |
|---|---|---|---|
| GemmEx | `gemm_ex_test` | `Run<0>` / `Invoke<0>` | `aclblasGemmEx` (19 params) |
| SgemmEx | `sgemm_ex_test` | `Run<1>` / `Invoke<1>` | `aclblasSgemmEx` (17 params) |
| CgemmEx | `cgemm_ex_test` | `Run<2>` / `Invoke<2>` | `aclblasCgemmEx` (17 params) |

The device invocations, copies, and numerical checks of arch22 are completed by the shared contract tests, without using `arch35/*_npu_wrapper.h`. When checking the completeness of the entry points, verify along the preceding include relationships and template instantiations; searching only by independent file names such as `sgemm_ex_param.h` or `cgemm_ex_npu_wrapper.h` cannot conclude that arch22 lacks a test implementation.

## Cases and Criteria

The `test/gemm_ex/arch22/*_test.csv` and `*_gpu_baseline.csv` of the three APIs keep the original bytes of the task attachments (the GPU table only adds the API name prefix). Each API has 1000 formal accuracy/boundary cases and 200 performance cases, with the three APIs totaling 3000 formal accuracy and 600 performance cases. Inputs are jointly determined by the CSV's fill, scalars, dimensions, leading dimensions, random seeds, and the in-repository generators, with no separate model or media data preparation needed.

The main paths of GemmEx/SgemmEx are FLOAT32; CgemmEx is COMPLEX64, with the real and imaginary parts compared separately. The illegal dtype value 999 returns INVALID_VALUE, and legal but unsupported dtypes or combinations return NOT_SUPPORTED; mixed precision beyond the task self-verification scope is not extended.

The golden must be Netlib BLAS/CBLAS 3.10.0, with `cblas_sgemm` for real numbers and `cblas_cgemm` for complex numbers; substitution by a same-named OpenBLAS library is not allowed. Per the task standard, use rtol=atol=2^-13, matched_ratio>=0.99, and max_abs_error<=max(0.01,32*ULP(g_low)), where g_low is the FP32 golden at the maximum error position. Non-finite values are judged separately per the task equivalence rules; the scaling path of alpha=0 is compared with EXACT, and the padding of C must not be rewritten.

Performance is timed by the NPU TaskDuration of msprof op, using kernel replay to clear L2 by default. Each of the three APIs executes one round of 200 cases, with each case actually performing 5 warm-ups and 64 formal invocations and taking the arithmetic mean; kernel replay additionally sets the tool warm-up=5, and the application supplementary comparison is set to 0, with both recorded separately. All necessary kernels of each invocation are associated by stream/last-task ID, and their elapsed times are summed; the millisecond values in the GTest log are execution times including profiler overhead, not used as performance values. The GPU table ms is converted to us; the larger GPU/NPU is, the faster, with the official threshold >=0.8; this task's self-verification convention requires the per-case 64-sample mean ratio to be strictly >0.8, without describing a single round as three additional independent batches.

The replay method must be recorded together with the results: kernel replay clears the L2 cache, and application replay retains the L2 state of preceding kernels; the elapsed times of the two modes cannot be directly compared as the same cache conditions. The tool version, replay method, extra warm-up count, and application warm-up count are all subject to the actual commands.

Kernel replay uses the common default stream, so that the CANN 9.1 replay snapshot restoration executes in order with the invocation under test; regular accuracy tests use the fixture-built stream. The complete kernel sequence is collected, associating invocations by the stream ID and last-task ID in the application's `GEMMEX_SAMPLE` output. When missed captures, truncation, or unattributable records are found, the raw data is retained and the collection is judged incomplete; a pass conclusion cannot be drawn from this.

The performance path also performs the same Netlib golden and accuracy assertions on the final output after all timed invocations, including TC_PF cases. Golden computation does not enter the NPU timing window; 64 performance samples do not equal 64 independent golden checks.

## Environment and Build

Use the task-specified CANN 9.1.0, explicitly loading the `set_env.sh` of the actual installation path, while recording `npu-smi info`, the driver, tool versions, and the `ldd` actually loaded paths. The SOC of A2 is set to `ascend910b3`, logical device 0; A3 architecture support is recorded separately from the actually measured devices, and only the devices listed in the final report have measured conclusions.

Prepare the CBLAS and GTest of Reference-LAPACK v3.10.0, with the CBLAS header files located in the `CBLAS/include` of that version. Reuse the repository's common CBLAS configuration, explicitly specifying Netlib through `REFBLAS_LIB` and `REFBLAS_INCLUDE_DIR`; the version cannot be judged by the `libblas.so` name alone. Record the reference library source commit, the actual compiler/flags, and the dynamic library hash, without additionally disabling FMA or enabling fast-math.

Configure from the ops-blas repository root directory, replacing the dependency paths below with the corresponding version directories prepared on the local machine:

```bash
source /path/to/cann-9.1.0/set_env.sh
export EAGER_LIBRARY_PATH="${ASCEND_HOME_PATH}/lib64"
cmake -S . -B build -DSOC_VERSION=ascend910b3 \
  -DBUILD_TEST=ON '-DTEST_NAMES=gemm_ex;sgemm_ex;cgemm_ex' \
  -DCMAKE_BUILD_TYPE=Release -DTEST_DEVICE_ID=0 \
  -DREFBLAS_LIB=/path/to/netlib-build/lib/libcblas.so \
  -DREFBLAS_INCLUDE_DIR=/path/to/lapack-3.10.0/CBLAS/include \
  -DREFLAPACK_LIB= \
  -DGTEST_LIB=/path/to/gtest-build/lib/libgtest.a \
  -DGTEST_INCLUDE_DIR=/path/to/googletest/googletest/include
cmake --build build --target gemm_ex_test sgemm_ex_test cgemm_ex_test -j6
```

CATLASS is pinned to `14d5536bb59cb5822ea3f3e2090b0917d7a4e7b4`, fetched by the build module by default or verified against an existing cache; it does not depend on absolute include paths of the development device. Offline builds add `-DOPS_BLAS_CATLASS_SOURCE_DIR=/path/to/pinned/catlass -DOPS_BLAS_CATLASS_OFFLINE=ON` at configuration. Header file or license inconsistency with the locked version reports errors; do not skip the verification. Other in-repository dependencies follow the pinned versions and caching mechanism of the top-level project.

## Serial Execution and Collection

Execute from the repository root directory, creating a new evidence directory, ensuring that there are no other tests or performance collections on the device. First check `ldd build/test/gemm_ex/gemm_ex_test` against the actual output paths, confirming that the `libops_blas.so` compiled this time and the specified Netlib libraries are loaded.

```bash
export LD_LIBRARY_PATH="$(pwd)/build:/path/to/netlib-build/lib:${LD_LIBRARY_PATH}"
mkdir /path/to/new_results
# Use the actual build output directory; each API should execute exactly 1000 cases after excluding TC_PF.
./build/test/gemm_ex/gemm_ex_test --gtest_filter='-*/TC_PF_*' \
  --gtest_output=xml:/path/to/new_results/gemm_ex_accuracy.xml
./build/test/gemm_ex/sgemm_ex_test --gtest_filter='-*/TC_PF_*' \
  --gtest_output=xml:/path/to/new_results/sgemm_ex_accuracy.xml
./build/test/gemm_ex/cgemm_ex_test --gtest_filter='-*/TC_PF_*' \
  --gtest_output=xml:/path/to/new_results/cgemm_ex_accuracy.xml
```

Save both the standard output and error output simultaneously, checking the actual case set, failure/error/skipped, and end status in the XML; you cannot rely only on the process exit code. The CPU golden invokes the same Netlib function per independent output column, without changing the single dot-product accumulation order; `GEMMEX_CHECK_GOLDEN_SPLIT=1` can additionally compare the byte consistency of the serial CBLAS.

Collect the 200 TC_PF cases of each API case by case. Only one GemmEx case is shown below; use the locally installed `msprof op --help` to verify the parameters of that tool version. The binary path under test should avoid whitespace characters, and the output directory must not be reused.

```bash
export GEMMEX_PROFILE=1 GEMMEX_DEFAULT_STREAM=1
export GTEST_FILTER='*/TC_PF_1001'
export GTEST_OUTPUT='xml:/path/to/new_results/gemm_ex_1001.xml'
msprof op --application=/absolute/path/to/gemm_ex_test \
  --output=/path/to/new_results/gemm_ex_1001 \
  --replay-mode=kernel --warm-up=5 --aic-metrics=BasicInfo
unset GEMMEX_PROFILE GEMMEX_DEFAULT_STREAM GTEST_FILTER GTEST_OUTPUT
```

`GEMMEX_PROFILE` makes the test execute 5 warm-ups + 64 formal invocations, restoring the initial C each time, and checking the final output against the same Netlib standard after the last invocation ends. The `GEMMEX_SAMPLE` timestamp is used to associate collection records, and is **not pure NPU elapsed time**. Excluding the first 5 application invocations, sum the TaskDuration of all necessary kernels per invocation and take the arithmetic mean of 64, comparing with the corresponding GPU table in the same directory; fully including input conversion, computation, reduction, and output restoration. The tool's own warm-up and the application warm-ups are recorded separately, without substituting the single kernel elapsed time in the tool summary for the whole-API elapsed time.

Reserve sufficient collection resources for long cases like 4096³ and confirm the records are complete; NO_KERNEL, missing tail output steps, or unfinished numerical checks should be recorded as incomplete collection. Tool errors should retain the original command, version, environment, and logs; silently switching to application replay or discarding slower records is not allowed. If application replay is additionally measured, save the results and cache conditions separately.

The historical acceptance collector, raw timeline parser, and container diagnostic tools are saved in the corresponding acceptance materials, and are not build dependencies of the operator library. New code should pin the new source and library hashes, verify the actual kernel sequence, and re-collect; old reports only cover the versions they recorded. This directory retains the formal tests, CSVs, GPU baselines, and directly invocable public API test entries.
