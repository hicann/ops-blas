# aclblasHgemmStridedBatched Test

Applicable to Ascend 950PR and CANN 9.1.0. The test invokes the public API through the repository CSV/GTest framework, with FP16 input and output, comparing the FP32 `cblas_sgemm` golden of Netlib BLAS 3.10.0 for the full matrices of each batch, judged after RNE conversion to FP16.

| File | Purpose |
| --- | --- |
| `hgemmStridedBatched_param.h` | CSV parameter parsing and reproducible input generation |
| `hgemmStridedBatched_golden.h` | Netlib golden, task accuracy configuration, and common Verifier invocation |
| `arch35/hgemmStridedBatched_npu_wrapper.h` | Device invocation, workspace, buffer sentinels, and input/output replay |
| `arch35/hgemmStridedBatched_test.cpp` | CSV/GTest registration and test flow |
| `arch35/hgemmStridedBatched_test.csv` | Original 1200 cases: 1000 functional/accuracy, 200 performance; performance cases can also execute golden checks |
| `arch35/hgemmStridedBatched_supplement.csv` | 880 cases: 663 parameter/layout boundaries, 180 grouped pipelines, 37 output overlap boundaries |
| `gpu_baseline.csv` | 200 original H100 baselines, with `gpu_ms` in ms |
| `run_self_test.py` | Builds and executes the selected CSV, checking exit codes, timeouts, XML, and the actual case set |
| `run_memcheck.py` | Runs mssanitizer in groups, checking actual device kernel detection, warnings, leaks, and GTest results |
| `reference/build_reference.py`, `reference/sources.json` | Downloads or reads offline Netlib inputs, verifying by the fixed-version byte counts and SHA-256 before compiling |
| `reference_parallel.h`, `reference/reference_worker.py`, `reference/reference_environment.c` | Column splitting, shared memory, and floating-point environment restoration for the CPU reference of large matrices |

## Preparation and Build

Requires CMake≥3.16, GCC/G++, gfortran, Python3, and GTest; prepare CANN and common dependencies per the repository instructions. All commands are executed at the ops-blas repository root, and the output directories below must not exist beforehand.

```bash
# Change CANN_HOME to the directory containing set_env.sh on your machine.
CANN_HOME=/usr/local/Ascend/cann-9.1.0
source "$CANN_HOME/set_env.sh"
TEST=test/gemm/hgemmStridedBatched
python3 "$TEST/run_self_test.py" --filter 'TC_L0_*' --device 0 --output /tmp/hgemm-l0
```

The entry first compiles the fixed Netlib sources into `build/reference/libnetlib_sgemm.so`, then configures `SOC_VERSION=ascend950`, `BUILD_TEST=ON`, and `TEST_NAMES=hgemmStridedBatched`, explicitly setting `REFBLAS_LIB` and `REFBLAS_INCLUDE_DIR` and building `hgemmStridedBatched_test`. System OpenBLAS is not used as a substitute for the task-required Netlib. The reference sources use `-fno-fast-math -ffp-contract=off`; the large-matrix worker loads the same dynamic library actually linked by the test program.

Without a network, place the raw files listed in `reference/sources.json` (including the license) into the same input directory, and then set `export HGEMM_REFERENCE_INPUTS=/absolute/path/to/netlib-inputs`. Verification is still enforced, failing on missing files or hash mismatch. You can also prepare the reference library independently first:

```bash
python3 "$TEST/reference/build_reference.py" build/reference
```

The binary is located at `build/test/gemm/hgemmStridedBatched/hgemmStridedBatched_test`. High-bandwidth Device memory is applied for by default, with the allocation policy recorded by the log `[MEMORY]` and `summary.json`; `--device-memory normal` is only an ordinary-page comparison, and accuracy pre-checks and performance collection must use the same configuration.

## Full Accuracy and Supplementary Tests

```bash
python3 "$TEST/run_self_test.py" --skip-build --device 0 --workers 16 \
  --timeout 43200 --output /tmp/hgemm-original
python3 "$TEST/run_self_test.py" --skip-build --device 0 --workers 4 \
  --csv "$TEST/arch35/hgemmStridedBatched_supplement.csv" --dump \
  --output /tmp/hgemm-supplement
```

By default, all 1200 cases are executed, including the correctness of the performance category; the supplementary CSV executes 880 cases separately. Options like `--filter 'TC_OV_*'` can select a single category. The original CSV is not changed by the supplementary cases. Any failure, skip, missing item, duplicate, non-zero exit, or timeout is judged as failing; you cannot rely only on the terminal's "0 failures". `--workers` is used only for correctness process sharding, and performance collection must be serial.

Inputs are generated per the CSV seed and fill, with A/B/C using seed, seed+100, and seed+200; the C++ standard library version needs to be recorded to reproduce the normal distribution. The golden uses the inputs actually quantized to FP16 this time. For each batch, it is checked separately that the proportion of finite elements satisfying `abs(actual-golden) <= 2^-10*(1+abs(golden))` is ≥0.99, and the maximum absolute error ≤`max(0.1,32*ULP(g_low))`, where `g_low` is the FP16 golden at the maximum error position. NaN/Inf are checked separately per the task equivalence rules; C padding, batch gaps, and sentinels must not be rewritten.

Each run saves `cases.json`, `accuracy.log`, `gtest.xml`, `batches.jsonl`, and `summary.json`. `--dump` additionally saves this run's actual `A.f16.bin`, `B.f16.bin`, `C_input.f16.bin`, and `C_actual.f16.bin`; using `--input-attachments /path/to/attachments` with the same CSV can read the actual inputs for rerunning, with the old C_actual for comparison only. Do not export data for all large matrices indiscriminately.

The CPU reference parallelizes over independent output columns on large matrices, preserving the full K reduction and the same Netlib computation. `HGEMM_REFERENCE_WORKERS=1` can verify the serial path; `HGEMM_REFERENCE_MIN_VOLUME=0 HGEMM_REFERENCE_WORKERS=4` can cover the parallel path on small cases. These variables affect only the CPU golden, not the NPU algorithm or performance timing.

## Memory Check

After loading CANN in the 950 environment, use `mssanitizer --help` to verify the tool installation. Build the memory check version with `--sanitizer -g` separately, retaining the normal build for accuracy and performance; the check version is launched only through mssanitizer. The following commands are executed at the repository root, with the offline Netlib input configuration as above:

```bash
# Change CANN_HOME to the directory containing set_env.sh on your machine.
CANN_HOME=/usr/local/Ascend/cann-9.1.0
source "$CANN_HOME/set_env.sh"
TEST=test/gemm/hgemmStridedBatched
python3 "$TEST/reference/build_reference.py" build-memcheck/reference
export EAGER_LIBRARY_PATH="$ASCEND_HOME_PATH/lib64"
cmake -S . -B build-memcheck -DSOC_VERSION=ascend950 -DCMAKE_BUILD_TYPE=Release \
  -DASCEND_CANN_PACKAGE_PATH="$ASCEND_HOME_PATH" \
  -DCMAKE_PREFIX_PATH="$ASCEND_HOME_PATH/lib64/cmake" \
  -DCMAKE_ASC_FLAGS='--sanitizer -g' \
  -DBUILD_TEST=ON -DTEST_NAMES=hgemmStridedBatched \
  -DREFBLAS_INCLUDE_DIR="$PWD/build-memcheck/reference" \
  -DREFBLAS_LIB="$PWD/build-memcheck/reference/libnetlib_sgemm.so" \
  -DREFLAPACK_LIB="$PWD/build-memcheck/reference/libnetlib_sgemm.so"
cmake --build build-memcheck --target hgemmStridedBatched_test -j8
python3 "$TEST/run_memcheck.py" --device 0 --output /tmp/hgemm-memcheck
```

The default binary is `build-memcheck/test/gemm/hgemmStridedBatched/hgemmStridedBatched_test`; `--binary` and `--tool` can specify the actual path, and `--timeout` is the per-group timeout in seconds. `--dry-run` only saves the plan, with `passed` always false. Missing tools or binaries, timeouts, and detection failures return non-zero, and the output directory must not exist.

The entry runs serially in the order of contracts, direct, workspace, grouped, and scale, with each group using `mssanitizer --tool=memcheck --leak-check=yes` separately, retaining the tool's default warn level, and log directories created with 0750 permissions. contracts reuse all negative and no-op cases of the two CSVs; success samples cover the nine N/T/C combinations, 65/127/129/255 tail blocks, lda/ldb/ldc padding and batch gaps, unaligned C, the 7+2-column strip of the 65×9 output-limited workspace, the group reuse of 2+1 batches, and scale-only. Compact 8/16/32/64 square matrices use 257 batches, covering 8-slot ring reuse, delayed Fixpipe, and tail groups of fewer than 4 batches on the 28 Cube cores of this task. All success samples still execute the Netlib golden and padding checks, without enabling the profiling skip branch.

The output `plan.json` saves the complete input and source CSV hashes; each group saves `cases.csv`, `command.json`, `process.log`, `sanitizer.log`, `gtest.xml`, `batches.jsonl` (when there is golden output), and `summary.json`. The top-level `summary.json` summarizes the pass status and untested groups. All must be satisfied simultaneously: the process succeeds, the GTest case set is complete with no failures/skips, no sanitizer warnings or errors/leaks, and the start and error-free finish counts of all kernels are paired by name; the required `hgemm_*` kernel detection counts of each success group must be at least the case count of that group. Only the independent sanitizer logs are counted to avoid duplicate stdout records; empty logs, zero actual kernels, or incomplete detections of success sample groups cannot be judged as successful. contracts should not launch kernels, and an empty report file is allowed when there are no warnings, but the report file must exist, and the 49 GTest contract cases must pass completely; this cannot substitute for the four groups of device detection. On failure, subsequent groups are stopped and explicitly recorded as untested.

## Performance Collection

First complete the correctness check of the corresponding cases, and then collect the 200 `TC_PF_*` serially. Use the local `msprof op --help` to verify the tool parameters; the following is the single-case entry:

```bash
export HGEMM_CSV="$(pwd)/$TEST/arch35/hgemmStridedBatched_test.csv"
export HGEMM_DEVICE_MEMORY=high-bandwidth
export HGEMM_PROFILE_REPEATS=10
export BLAS_DEVICE_ID=0
msprof op --application="$(pwd)/build/test/gemm/hgemmStridedBatched/hgemmStridedBatched_test --gtest_filter=*/*/TC_PF_1001" \
  --output=/tmp/hgemm-profile-1001
unset HGEMM_PROFILE_REPEATS HGEMM_CSV HGEMM_DEVICE_MEMORY BLAS_DEVICE_ID
```

The profiling branch first performs one preparation invocation with synchronization, and then launches the specified number of times; this branch skips the golden and cannot substitute for the preceding correctness tests. Excluding the preparation invocation and tool warm-ups, all necessary kernels of each API invocation (including temporary results and merging) are associated and summed by the actual Task Duration(us); the GTest wall-time, a single fastest kernel, or empty samples cannot be taken as the API elapsed time. The tool version, complete command, raw samples, association rules, and valid entry counts are saved, with missing items, NA, zero elapsed time, or parse failures recorded as collection failures.

Task specification §3.3 requires 5 msprof warm-ups and 10 valid samples, with per-case GPU/NPU≥0.4 and the arithmetic mean of the 200-case ratios ≥0.5; §7.4 and the test guide additionally contain higher sample counts/performance rules, which must be recorded separately and executed per the actual acceptance requirements. The GPU table ms is converted to us before comparison. Task-level sampling orchestration, report generation, and acceptance packaging tools are provided independently with the reproduction materials, and are not build dependencies of this test project.

Accuracy verification reuses the `Verifier` of `frame/verify.h`, explicitly setting the task-required rtol=atol=2^-10; non-finite values are counted and judged separately per the task, finite values compute the match rate separately, and the hard limit at the maximum error anchor is retained. The strideA/strideB/strideC of the public API use `int64_t`, consistent with the same-family strided batched APIs.
