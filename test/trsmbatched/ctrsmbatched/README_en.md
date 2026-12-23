# aclblasCtrsmBatched Accuracy and Performance Test

The test adopts the repository GTest + CSV framework, sharing the `test/frame/test_main.cpp` entry.
`arch35/ctrsmbatched_test.cpp` contains device invocation, CBLAS golden, accuracy comparison, and ACL event timing,
`ctrsmbatched_param.h` parses case parameters, and `CMakeLists.txt` registers the test target.

The operator implementation is maintained in six files of `blas/trsmbatched/arch35`: Host, the main device entry, UNIT,
Cube, and the square-matrix pipeline—five `.cpp` files plus one shared header. The entry sources are collected automatically by the repository's existing CMake rules,
without generating wrapper files, excluding individual source files, or setting dedicated compile options. The UNIT and square entries reuse
private templates from the main entry, keeping independent UB allocation between entries.
The test entry is split into independent functions for input preparation, per-batch CBLAS reference, real/imaginary comparison, and event timing.

## Cases and Acceptance Requirements

| File | Purpose |
| --- | --- |
| `arch35/ctrsmbatched_test.csv` | Original cases of the task attachments: 1000 accuracy and boundary cases, 200 performance cases |
| `arch35/gpu_baseline.csv` | Task-attachment GPU benchmarks for all 200 performance cases |
| `arch35/ctrsmbatched_contract.csv` | An independent set of 165 parameter, path, and memory contract cases; it does not replace the official original cases |

The official CSV keeps all original parameters, random seeds, and expected return codes, including the zero-dimension matrices and lda/ldb=0 of
TC_ED_180 and TC_ED_182; cases are not modified to fit the implementation. Performance case numbers are TC_PF_1001～1200,
with benchmarks matched by original row numbers and seven matrix parameters verified; matching by shape alone is not allowed.

Real and imaginary parts are compared separately, with atol=2^-16, rtol=2^-10, and matched ratio >= 0.99; each component is also limited to
an absolute error <= max(0.01,32×ULP(golden)). The positions, categories, and Inf signs of NaN/Inf must be consistent.
Cases where the reference solution itself overflows output `CTRSM_REFERENCE_OVERFLOW`, and the report should list these records separately;
the original random distributions must not be narrowed or such cases replaced by other inputs.

The test also checks that A stays read-only, B padding is unmodified, and the UNIT diagonal and unreferenced triangle are not read;
no A matrix is allocated when alpha=0. The A/B device pointer arrays contain the independently allocated matrix addresses of each batch.
Each batch's B output stays at its original address, and the A/B pointer arrays remain unchanged item by item. The `NOACCESS_UNIT` cases set
the address of the order-1 UNIT A element to the inaccessible address `0x1`, passing only when the result is correct and synchronization succeeds;
general UNIT cases fill the diagonal and unused triangle with NaN, verifying separately that these values do not participate in the computation.

## Review Contract Cases

`ctrsmbatched_contract.csv` uses independent, deterministic seeds and contains 24 combinations of
LEFT/RIGHT × UPPER/LOWER × N/T/C × UNIT/NON_UNIT. Each combination includes an order-8 square matrix,
an order-17 rectangle, an order-193 rectangle, and a wide-RHS matrix, for 96 finite-value accuracy cases in total, covering square matrices, small matrices,
UNIT, and the Cube/vector paths. It also contains 24 alpha=0 + null A + NaN B cases, 24 order-1 UNIT
inaccessible-A cases, 6 zero-dimension cases, and 15 invalid parameter cases. Each valid matrix case has 3 independent batches,
non-compact lda/ldb, real/imaginary compared separately with CBLAS, and checks of A, B padding, and the pointer arrays.

First run with the normal workspace, then repeat the run with a user workspace of only 16 bytes.
The second round also asserts that the workspace address, capacity, and 16-byte sentinel are unchanged, proving successful fallback when space is insufficient
and no out-of-bounds use of the user buffer. The Cube candidate matrices have sufficient workspace in the first round.
Both rounds should fully execute 165/165; supplementary case passes cannot substitute for the official 1000+200 case acceptance.

Both the official and contract cases run the GTest binary directly, with commands in the complete test steps below.

## Environment and Build

The device is Atlas 950PR, with CANN / asc-devkit >= 9.1. Initialize submodules, install GTest and CBLAS/LAPACK dependencies, and load the CANN environment per the repository root's instructions. `CANN_3RD_LIB_PATH` points to
the prepared repository third-party dependency directory. The following commands run in the repository root directory, with paths replaced per the actual installation locations.

The acceptance reference configuration is OpenBLAS 0.3.25 / Cooperlake / SINGLE_THREADED.
The test calls `cblas_ctrsm` per batch to generate the golden; rounding orders may differ across kernels,
and reproduction should verify `openblas_get_config()`, `openblas_get_corename()`, and the thread count.
The development-side reference library `libopenblas-r0.3.25.so` has SHA-256
`bee7c8d09de00a3e52998a65578804a0e4c933e2d9501a8a2a07b4466c5439a8`.
CPUs using Cooperlake kernels need AVX-512; the test program uses Release, without fast-math.

```bash
export OPENBLAS_CORETYPE=Cooperlake
export OPENBLAS_NUM_THREADS=1
cmake -S . -B build -DSOC_VERSION=ascend950 -DBUILD_TEST=ON \
  -DTEST_NAMES=ctrsmbatched -DCMAKE_BUILD_TYPE=Release \
  -DCANN_3RD_LIB_PATH=/absolute/path/to/deps \
  -DREFBLAS_INCLUDE_DIR=/absolute/path/to/include \
  -DREFBLAS_LIB=/absolute/path/to/libopenblas-r0.3.25.so \
  -DREFLAPACK_LIB=/absolute/path/to/libopenblas-r0.3.25.so
cmake --build build --target ctrsmbatched_test -j8
export LD_LIBRARY_PATH="$PWD/build:/absolute/path/to/reference:$LD_LIBRARY_PATH"
ldd build/test/trsmbatched/ctrsmbatched/ctrsmbatched_test
```

After changing reference dependencies, reconfigure CMake and check `REFBLAS_LIB` in `CMakeCache.txt`.
Before running, confirm the actually loaded operator and reference library paths with `ldd`, and record both SHA-256 values.
If the reference library needs a newer glibc, you can unpack a compatible glibc separately and wrap the test program with a script like the following,
setting `CTRSM_TEST_BINARY` to that wrapper's absolute path in the test steps below:

```bash
#!/bin/sh
exec /absolute/path/to/glibc/ld-linux-x86-64.so.2 \
  --library-path /absolute/path/to/glibc:/absolute/path/to/build:$LD_LIBRARY_PATH \
  --preload /absolute/path/to/libopenblas-r0.3.25.so \
  /absolute/path/to/ctrsmbatched_test "$@"
```

This loader configuration is only for the test process and does not replace the system libc.

Performance tests should also record CPU affinity and the NPU's NUMA node, reducing scheduling fluctuations when microsecond-level invocations are enqueued.
On this x86_64 server, the NPU is in NUMA 1, and the retest pins the test process to that node's physical CPUs
`64-127`. Other servers should select local CPUs based on `lscpu`, the NPU PCI address's
`/sys/bus/pci/devices/<PCI address>/numa_node` and `local_cpulist`, and cannot directly reuse these numbers. You can prepend `taskset -c 64-127` to the test program command below;
all cases must still be fully executed with each case's 60 event samples kept, and failed samples must not be deleted.

## Complete Test Steps

Accuracy and performance must use the operator dynamic library of the same build; the following Bash commands run in the repository root directory.
First clear leftover case filters, shards, sample counts, and workspace settings, and explicitly specify the official inputs;
the output directories must be new directories; if same-named directories exist, choose different names.

```bash
set -euo pipefail
unset BLAS_TEST_CASES GTEST_FILTER GTEST_SHARD_INDEX GTEST_TOTAL_SHARDS GTEST_REPEAT
unset CTRSM_BATCHED_BENCH_SAMPLES CTRSM_BATCHED_WORKSPACE_BYTES
export CTRSM_BATCHED_CSV="$PWD/test/trsmbatched/ctrsmbatched/arch35/ctrsmbatched_test.csv"
export CTRSM_BATCHED_GPU_BASELINE="$PWD/test/trsmbatched/ctrsmbatched/arch35/gpu_baseline.csv"
CTRSM_TEST_BINARY="$PWD/build/test/trsmbatched/ctrsmbatched/ctrsmbatched_test"
mkdir -p results
mkdir results/ctrsm_accuracy results/ctrsm_performance
"$CTRSM_TEST_BINARY" --gtest_color=no --gtest_filter='*-*TC_PF_*' \
  --gtest_output="xml:$PWD/results/ctrsm_accuracy/gtest.xml" \
  2>&1 | tee results/ctrsm_accuracy/run.log
"$CTRSM_TEST_BINARY" --gtest_color=no --gtest_filter='*TC_PF_*' \
  --gtest_output="xml:$PWD/results/ctrsm_performance/gtest.xml" \
  2>&1 | tee results/ctrsm_performance/run.log
```

Verify the GTest logs and XML: accuracy should execute and pass 1000/1000, and performance should execute and pass 200/200;
case names should correspond one-to-one with the official CSV. Missing, skipped, failed, or duplicated items cannot serve as passing acceptance results.
Performance cases check accuracy first, then warm up 5 times and sample 60 times; each time restores the original B,
with restoration and CPU reference computation outside the event timing range. ACL events record a single
invocation on the same stream and convert to us. Every case must satisfy `gpu_ms*1000/avg_us > 0.4`; equaling 0.4 also fails.
The GTest process's total run time cannot substitute for the operator elapsed time. The test CPP reads all GPU benchmarks directly,
verifies numbers and matrix parameters, and asserts the thresholds case by case; it does not depend on extra Python scripts for performance determination.

Then run the two rounds of contract cases, keeping the environment above, the same test binary, and the dynamic library:

```bash
mkdir results/ctrsm_contract results/ctrsm_contract_workspace16B
CTRSM_BATCHED_CSV="$PWD/test/trsmbatched/ctrsmbatched/arch35/ctrsmbatched_contract.csv" \
"$CTRSM_TEST_BINARY" --gtest_color=no --gtest_filter='*' \
  --gtest_output="xml:$PWD/results/ctrsm_contract/gtest.xml" \
  2>&1 | tee results/ctrsm_contract/run.log
CTRSM_BATCHED_CSV="$PWD/test/trsmbatched/ctrsmbatched/arch35/ctrsmbatched_contract.csv" \
CTRSM_BATCHED_WORKSPACE_BYTES=16 \
"$CTRSM_TEST_BINARY" --gtest_color=no --gtest_filter='*' \
  --gtest_output="xml:$PWD/results/ctrsm_contract_workspace16B/gtest.xml" \
  2>&1 | tee results/ctrsm_contract_workspace16B/run.log
```

Each round of contract cases should execute and pass 165/165, likewise checking for missing, skipped, or duplicated items.
`set -o pipefail` ensures the failed test's exit status is preserved when saving logs with `tee`.

`gtest.xml` and `run.log` keep per-case results and raw data. In the logs, the `CTRSM_ACCURACY` lines contain
per-batch real/imaginary matched ratios, maximum errors, and non-finite component counts; the `CTRSM_PERF` lines record in order
the case name, event mean (us), sample count, bytes allocated for matrices and pointer arrays, and the active handle workspace
capacity. The sample count must be 60, and the memory fields mean explicitly allocated amounts and active capacity, not measured device peaks.
The acceptance report can be organized from these raw records, but cannot replace the full execution results and the performance assertions above.

## arch22 Test Gates

After configuring the CANN environment, build only this operator:

```bash
source <CANN installation directory>/set_env.sh
bash build.sh --ops=ctrsmbatched --soc=ascend910b3
```

On the corresponding A3 device, replace `--soc` with that device's supported `ascend910_93` model.
The test target is `ctrsmbatched_test`. The official CSV is saved in `test/trsmbatched/ctrsmbatched/arch22/`.
Accuracy tests use the official non-PF cases, and performance tests use `TC_PF_*`; the two run separately.
Performance uses `msprof op`'s `BasicInfo` sampling. All kernel elapsed times of each invocation are summed, with the first 5 warmups and the mean over the following 3 valid samples.
Memory checks use an independent build with `--cce-enable-sanitizer`, executed by the corresponding version's mssanitizer.

### Self-Check and Memory Check

`CtrsmBatchedCsvCoverage.CsvCaseCount` asserts that the official CSV has 1200 cases in total, with 1000 accuracy cases and
200 `TC_PF_*`. The two Python entries are only for arch22, using the Python 3 standard library.
Run from the repository root directory; first configure test dependencies and confirm that `LD_LIBRARY_PATH` points to the current operator and reference library:

```bash
python3 test/trsmbatched/ctrsmbatched/run_self_test.py \
  --device 0 --output-dir <new self-check output directory>
# For representative verification only, cases must be explicitly listed; the summary is marked selected and does not mean full passing.
python3 test/trsmbatched/ctrsmbatched/run_self_test.py \
  --device 0 --cases TC_L0_002 TC_AB_075 --output-dir <new representative verification directory>
```

The self-check verifies the CSV's unique case numbers, the 1200 official GTest registrations, and the actual XML results.
By default it executes the count assertion and all 1200 official cases, 1201 items in total; with `--cases` specified, the complete registrations are still verified,
but only the count assertion and the selected cases execute. Missed runs, duplicates, skips, failures, and non-zero exits all fail.
`self_test_summary.json` records the scope, counts, failure counts, and exit code.
Among them, a performance case's success only means the invocation succeeded; performance compliance still must be determined with `msprof op` as above.

The memory check uses an independent build directory, keeping the Release build. Configure the same third-party dependencies per the repository environment,
adding instrumentation parameters and line-number information to the original CMake configuration parameters:

```bash
cmake -S . -B build-memcheck -DSOC_VERSION=ascend910b3 \
  -DBUILD_TEST=ON -DTEST_NAMES=ctrsmbatched -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_ASC_FLAGS='--cce-enable-sanitizer -gline-tables-only'
cmake --build build-memcheck --target ctrsmbatched_test -j8
export LD_LIBRARY_PATH="$PWD/build-memcheck:$LD_LIBRARY_PATH"
python3 test/trsmbatched/ctrsmbatched/run_memcheck.py \
  --binary build-memcheck/test/trsmbatched/ctrsmbatched/ctrsmbatched_test \
  --device 0 --output-dir <new memory check output directory>
```

Load the current CANN's `set_env.sh` so that `mssanitizer` comes from the same version.
By default it covers the official `TC_ED_*`, `TC_L0_*`, and `TC_AB_075` (alpha=0 zeroing);
representative cases can be explicitly selected with `--cases`. The script executes `mssanitizer --tool=memcheck`,
first verifying with `ldd` that the actually loaded `libops_blas.so` contains the CANN instrumentation marker; failing instrumentation fails directly.
It then verifies the GTest results, non-zero kernel scans, and scan completion records, summarizing `WARNING/WARN/ERROR/FATAL`.
Any warning, error, incomplete scan, or test failure returns non-zero, without filtering register recovery or tool warnings.
`memcheck_summary.json` saves all diagnostics and scan counts; selected-case passes must not be written as full memory check passes.

Both entries use `ASCEND_RT_VISIBLE_DEVICES` to expose only the specified physical cards, with logical device 0 used in-process.
The output directories must be new; they hold run logs, GTest XML, and JSON summaries, none of which are committed to the source repository.
