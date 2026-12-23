# aclblasCgemmBatched Real-Device Test

This directory contains the CSV-driven accuracy tests,
boundary regressions, and fixed performance contracts of `aclblasCgemmBatched` (complex64 batched matrix multiplication, column-major), organized into directories by architecture:

- `arch35/`: Ascend 950PR / 950DT
- `arch22/`: Atlas A2 training/inference series (Atlas 800T A2, Atlas 800I A2/A3, measured on 910B3).
  For the complete reproduction description (environment/build/accuracy/performance/result checking/FAQ), see the reproduction and acceptance description in the MR description

The two architectures share `cgemm_batched_param.h` / `cgemm_batched_golden.h` and the same CSV format,
with 1,200 cases each: the first 1,000 functional/accuracy cases cover basic transposition combinations, size scans, scalars, batches,
leading dimensions, input distributions (including Inf/NaN), boundary negatives, and extended combinations; the last 200 `TC_PF`
rows retain the task performance inputs. At build time, CMake automatically selects the test sources in the arch directory per the `SOC_ARCH_DIRS` corresponding to `--soc`
(`ascend910b3` → `arch22`, `ascend950` → `arch35`).

| Accuracy Category | Count |
|---|---:|
| `TC_L0` basic transposition combinations | 18 |
| `TC_SQ` size scan | 23 |
| `TC_AB` alpha/beta | 72 |
| `TC_BC` batch scan | 13 |
| `TC_LD` leading dimension/padding | 12 |
| `TC_FL` input distributions and Inf/NaN | 6 |
| `TC_CV` medium shape coverage | 72 |
| `TC_ED` boundaries and negatives | 29 |
| `TC_EX` extended combinations | 755 |
| Total | 1,000 |

## Build

In the CANN 9.1 environment, use the build script at the repository root directory (recommended, automatically setting the toolchain and compiling the operator and tests):

```bash
# Atlas A2/A3 (arch22)
bash build.sh --soc=ascend910b3 --ops=cgemm_batched
# Ascend 950PR (arch35)
bash build.sh --soc=ascend950 --ops=cgemm_batched
```

The test program is located at:

```text
build/test/gemm_batched/cgemm_batched/cgemm_batched_test
```

## CI Smoke and Full Acceptance (arch22)

Referring to the default smoke and explicit full mechanism of `csyr2k`, A2/A3 loads 245 basic CSV cases and all
669 dedicated regressions by default, retaining transposition, scalar, stride, negative, Inf/NaN, and historical defect coverage.
The 755 `TC_EX` extended combinations and 200 `TC_PF` inputs are loaded only in full mode, reducing the CPU golden
computation and memory overhead of CI. The original CSV, golden, and accuracy thresholds are unchanged; passing the smoke test cannot replace full acceptance.

Set `CGEMM_BATCHED_FULL_CSV=1` to restore all 1,869 CSV inputs.
`CGEMM_BATCHED_RUN_ALL_PERF=1` also loads the full set, preventing performance tests from being truncated.
This adjustment does not affect arch35.

## Correctness and Re-test (arch22, 910B3)

```bash
# Original non-PF inputs, 669 supplementary regressions, and 5 dedicated tests (not executing CsvPerformance)
CGEMM_BATCHED_FULL_CSV=1 ./build/test/gemm_batched/cgemm_batched/cgemm_batched_test \
  --gtest_filter='*CsvDriven/*:CgemmBatchedTest.NullHandle:CgemmBatchedTest.KZeroIgnoresNonFiniteAlpha:CgemmBatchedTest.OffsetPointersAndStreamOrdering:CgemmBatchedTest.FusedMultiplyAddReference:CgemmBatchedTest.ConcurrentStreamsIndependentWorkspaces-*TC_PF*'

# Element-by-element correctness of the last 200 TC_PF inputs (CPU golden, time-consuming)
CGEMM_BATCHED_FULL_CSV=1 ./build/test/gemm_batched/cgemm_batched/cgemm_batched_test \
  --gtest_filter='CgemmBatched/CgemmBatchedTest.CsvDriven/*TC_PF_*'
```

The two commands together cover the original 1,200 CSV inputs, 669 supplementary regressions, and 5 dedicated tests, totaling 1,874 items. The golden is generated batch by batch by cblas (the Netlib BLAS complex implementation
`cblas_cgemm`); verification aggregates all logical outputs of one batched invocation, applying the 99% mixed tolerance separately to the real and imaginary parts (atol=2⁻¹⁶, rtol=2⁻¹⁰ ecosystem standard rule), with the `ldc` padding checked bitwise separately;
cases with `alpha = (0,0)` go through the `C[i] = beta*C[i]` exact path with bitwise comparison. The GTest elapsed time of `TC_PF` includes
input generation, CPU golden, and element-by-element comparison, used for correctness only, not as NPU kernel performance evidence.

### Special-Value Reference Semantics

The non-zero product path adopts the infinite recovery rules of full complex multiplication, consistent with `ctrsv` / `cgbmv`.
`FusedMultiplyAddReference` also checks 28,561 boundary combinations against the compiler `__mulsc3`.
Different BLAS builds may handle Inf/NaN differently: some limited-range builds keep infinities that should have been recovered as
NaN; the accumulation order of OpenBLAS may also differ. When reproducing CI, use the same reference BLAS as CI, recording its
path and version; you cannot declare CI passing based only on the results of a different local reference library. The test still invokes the original `cblas_cgemm`,
without relaxing special-value checks or accuracy thresholds.

## NPU Performance (arch22, 910B3)

```bash
CGEMM_BATCHED_FULL_CSV=1 ./build/test/gemm_batched/cgemm_batched/cgemm_batched_test \
  --gtest_filter='CgemmBatchedTest.TC_PF_PerformanceContract'
```

Each shape is warmed up 5 times and timed 60 times, outputting `average_us` after device stream synchronization. The acceptance upper limits are the benchmark elapsed times of the task specification §3.3
(COMPLEX64, Avg time):

| Case | Benchmark Elapsed Time (Upper Limit) |
|---|---:|
| 256x256x256, batch=32, NN | 342.44 us |
| 512x512x512, batch=16, NN | 1462.32 us |
| 1024x1024x1024, batch=8, NN | 5018.64 us |
| 2048x2048x2048, batch=4, NN | 18032.75 us |

The CSV performance scan of `TC_PF_*` (more shapes and transposition combinations) is skipped by default; set
`CGEMM_BATCHED_RUN_ALL_PERF=1` to enable it when needed. Performance cases fail when exceeding the benchmark, which is the expected contract
behavior; CPU, simulator, or mock results cannot serve as performance evidence.

## arch22 Strict Acceptance and Supplementary Regressions

For the build and re-verification steps, see the reproduction and acceptance description in the MR description.
The 1,200 rows of the task's original CSV remain unchanged, plus the
669 regressions of `arch22/cgemm_batched_regression.csv`, covering nine transpositions, different plane sizes, cross-K=8192 blocking, k=0 with non-finite alpha,
beta=0 with NaN old C, beta=1 preserving the original values, bit-exact scaling of subnormal numbers, and 90 cases each of uniform/normal distributions with corresponding complex scalars.
The newly added 235 regressions cover 4864-element merge segment boundaries, long rows, multiple segments, Inf/NaN of the nine transpositions, finite number overflow, non-zero beta, and K=8193, and cover reference intermediate overflow caused by non-unit alpha and extreme finite A/B.
`OffsetPointersAndStreamOrdering` checks 8/16/24-byte offset matrix addresses, out-of-order batch addresses,
two consecutive stream submissions, input invariance, C before/after protected regions and padding, and the user workspace forced 2+1 rounds.

The real and imaginary parts of all batches are traversed and compared, with the 99% mixed tolerance summarized per case; the minimum match rate of each batch
is output separately for troubleshooting, with the absolute error upper limit checked element by element. NaN matches only NaN, and Inf must have the same sign;
finite results of alpha=0/k=0 are compared bitwise (including positive and negative zeros), with the NaN payload not constrained across platforms.
C padding is all checked bitwise. The CPU golden uses Netlib CBLAS, executed in parallel over non-overlapping output columns
to reduce large-case time, with the reduction order of each element unchanged.

Accuracy and performance are executed directly using the GTest program in this directory, with commands in the preceding text and the
reproduction and acceptance description in the MR description. The self-test collection and summary tools are saved outside the repository and not committed with the source code.
The accompanying `arch22/gpu_baseline.csv` retains the 200 GPU baselines provided by the task, associated by
transA/transB/m/n/k/batchCount, with per-item determination by `gpu_ms*1000/0.8` as the reference elapsed time upper limit.
The four task specification thresholds and the comparison against all 200 extended references are reported separately, and GTest execution success cannot substitute for performance compliance.

## msprof Kernel Performance Supplementary Statistics

The task package test guide allows using msprof to collect precise kernel elapsed times. The preceding `average_us` is the wall-clock mean of consecutive submissions and final synchronization, and cannot be mixed with kernel execution time. The two rules are retained separately, without changing the GPU reference values.

Use an out-of-repository tool to verify the XML, host submission/synchronization groups, and all device tasks of the complete 200 items, excluding 5 warm-ups and averaging over 60 invocations. Single kernels use Task Duration; fixed multi-kernel sequences use the span from the first kernel start to the last kernel end, including intra-invocation gaps. Multi-stream or unattributable data reports errors, without omitting computation phases.

The means of the 6th–15th and 11th–60th invocations are also counted, corresponding to the review main window and the steady-state window.
All three windows of each round must pass; the median cannot cover the failure of a certain round.
After the GTest warm-up there is one synchronization, and the key shapes still need independent probe verification of consecutive submissions.
For the complete rule and environment requirements, see the reproduction and acceptance description in the MR description.

## Multi-Seed Random Input Re-verification (arch22)

Performance buffers are now generated per the CSV's `a_fill/b_fill/c_fill` (all 200 items being real/imaginary independently uniform over [-5,5]).
The historical P100 and earlier `CsvPerformance` used all-zero buffers, with results representing only the zero-input comparison;
`CsvDriven` accuracy tests have always generated inputs per the CSV. Random number construction, input fingerprints, and H2D all occur before warm-up and timing.

`CGEMM_BATCHED_TEST_SEED_OFFSET` is a decimal uint32, defaulting to 0; each base seed plus the offset wraps per uint32,
and then retains the +0/+1/+2 and imaginary +7919 rules of the A/B/C of each batch. The fill semantics of fixed values, Inf/NaN, and negative cases are unchanged.
The seed offset also applies to the pointer/concurrency regressions invoking the shared generator; dedicated cases with fixed hand-constructed data are unaffected.
Each performance case records the FNV-1a 64-bit fingerprint of the whole A/B/C input, with the accuracy XML recording the base seed and offset.

For multi-seed re-verification, set `CGEMM_BATCHED_TEST_SEED_OFFSET` and run GTest directly per the reproduction instructions.
Performance collection uses `--task-time=on --ai-core=off`, and simultaneous collection perturbs the pipeline counts of small kernels.
Check the input fingerprints, binary, and all warm-up/formal invocations round by round, without removing slow samples, subtracting launch constants, or taking the fastest round.
Keep the device exclusive, and do not run the performance phase in parallel with accuracy, compilation, or other NPU tasks.

Run results, logs, XML, and profiler raw data are saved in out-of-repository directories, not committed to the code branch.
The acceptance results of A2 and A3 are saved separately, and the passing result of one device cannot substitute for the re-verification of the other.

### Completeness and Memory Check Gate

The main CSV of `arch22` is fixed at 1200 items (245 basic, 755 extended, 200 performance shapes),
and the regression CSV is fixed at 669 items, with both globally unique in name. `CsvCaseCount` checks the complete input before filtering.
The following scripts require a new output directory; any failure, skip, or executed name/count mismatch returns non-zero.

```bash
python test/gemm_batched/cgemm_batched/run_self_test.py --binary build/test/gemm_batched/cgemm_batched/cgemm_batched_test --output /tmp/cgemm-full
# Add --smoke to run the basic and regression queues; full by default also checks the accuracy of all extended and performance shapes.
```

The memory check must use an independent build directory, passing
`-DCMAKE_ASC_FLAGS="-g --cce-enable-sanitizer"` in addition to the normal CANN build parameters, and then execute:

```bash
python test/gemm_batched/cgemm_batched/run_memcheck.py --binary build-sanitize/test/gemm_batched/cgemm_batched/cgemm_batched_test --output /tmp/cgemm-memcheck
```

The queue includes invalid parameters, zero K, large alpha, offset/non-contiguous pointers, and restricted workspace multi-round reuse,
as well as the blocked accumulation of long K 8193. The check logs must contain positive and paired kernel check records;
missing instrumentation, tool warnings, accuracy failures, or incomplete execution cannot pass.
Results are written to `self_test_summary.json` and `memcheck_summary.json` respectively.
