# aclblasCgbmv Test Project

Accuracy and performance tests of `aclblasCgbmv` (single-precision complex banded matrix-vector multiplication, `y = alpha * op(A) * x + beta * y`) on Ascend 950PR (arch35).

## Files

| File | Description |
| --- | --- |
| `CMakeLists.txt` | Registers `cgbmv_test` (accuracy) and `cgbmv_benchmark` (performance) under ascend950 |
| `cgbmv_param.h` | CSV parameter parsing: trans supports enum names and integers; a null pointer is passed when `alpha_real`/`beta_real` is `null`; the fill string supports the `GAUSS_<μ>_<σ>` normal distribution; optional columns are described below |
| `cgbmv_golden.h` | Netlib reference BLAS `cblas_cgbmv` golden, with parameter checks consistent with the operator |
| `arch35/cgbmv_npu_wrapper.h` | Host↔Device transfer (optional alpha/beta placed on Device, A/x/y address offsets), invocation, synchronization, and readback |
| `arch35/cgbmv_test.cpp` | 17 `TEST_F` cases (16 interface/scalar/exception-result regressions and 1 T/C final addition overflow case), 2 host-side checkers `TEST`, and the CSV-driven `TEST_P` |
| `arch35/cgbmv_test.csv` | Task-supplied cases: 1000 accuracy + 200 performance (`TC_PF_` prefix). Kept as-is except for the `expect_result` cell of `TC_ED_241`; see "Changes to the Task-Supplied CSV" |
| `arch35/cgbmv_test_supplement.csv` | 1065 supplementary cases: 36 with normally distributed data, 30 with purely imaginary or large alpha/beta, 18 with aligned A/x/y offsets, and 981 normal-distribution mirrors of task cases |
| `arch35/cgbmv_benchmark.cpp` | Performance program: reads `TC_PF_` cases and, after warmup, uses event timing to take the average |

## Compilation and Run

```bash
source /usr/local/Ascend/cann/set_env.sh
bash build.sh --soc=ascend950 --ops=cgbmv

# Accuracy: task 1000 cases + supplement 1065 cases + 17 TEST_F cases + 2 checker TEST cases (2084 in total); all are expected to pass with exit code 0
./build/test/gbmv/cgbmv/cgbmv_test '--gtest_filter=-*TC_PF_*'
# Run only the supplementary cases
./build/test/gbmv/cgbmv/cgbmv_test --gtest_filter="CgbmvSup/*"
# 200 performance cases with golden-based correctness verification
./build/test/gbmv/cgbmv/cgbmv_test --gtest_filter=*TC_PF_*

# Performance: outputs [CGBMV_PERF] case=... avg_us=...
./build/test/gbmv/cgbmv/cgbmv_benchmark
CGBMV_BENCHMARK_CASE=TC_PF_1001 ./build/test/gbmv/cgbmv/cgbmv_benchmark   # Filter by case-name substring
```

`CGBMV_BENCH_WARMUP` (>= 0, default 10) and `CGBMV_BENCH_REPEATS` (> 0, default 100) can override the warmup and timing counts.

The task-supplied `verify_performance.py` times the millisecond-level overall duration of a single GTest case (including data generation, H2D/D2H, CPU golden, and comparison), and outputs FAIL/NO_REF on this operator, which does not represent operator performance; performance is determined by the event timing of `cgbmv_benchmark` (msprof can be used for cross-validation).

## Accuracy Determination

The real and imaginary parts are judged separately per FLOAT32 (reusing the in-repo `MIXED_TOLERANCE`): rtol = 2⁻¹⁰, atol = 2⁻¹⁶, matched_ratio >= 0.99, and per-element absolute error capped at max(1e-2, 32·ULP). A component whose golden is NaN requires the output to be NaN, and a component whose golden is Inf requires the output to be Inf of the same sign; the `mere_threshold` / `mare_multiplier` columns in the CSV do not participate in the determination.

Positions in the inputs that should not be read (out-of-band triangles, lda padding rows, x stride holes) are filled with NaN, and the y stride holes are filled with sentinel values and verified bit by bit to remain unchanged, in order to detect out-of-bounds access.

When a case is judged as failed, the test additionally uses the double-precision `cblas_zgbmv` to compute a high-precision reference on the same input, and prints how far the NPU result and the golden each deviate from that reference (as multiples converted by the tolerance max(1e-2, 32·ULP), and as ULP counts on elements with |reference| >= 1), without changing the determination; when the environment variable `CGBMV_FP64_STATS=1` is set, this comparison is printed for every CSV case. Diagnostics additionally list the finite comparison count, non-finite reference count, count of references beyond the FP32 range, non-finite mismatch count, and the matched count and representable-reference count; zero error cannot be interpreted as passing without these counts.

`TCFinalAdditionOverflow` covers eight sub-scenarios: T/C × beta=1/general complex × incx=1/-2, with band width 65 and incy=-3, where the dot product and beta·y are each finite and only the final addition overflows, while also verifying that the y stride holes are not overwritten; all eight sub-scenarios match the golden.

```bash
CGBMV_FP64_STATS=1 ./build/test/gbmv/cgbmv/cgbmv_test '--gtest_filter=-*TC_PF_*' | grep "FP64 reference"
```

## Changes to the Task-Supplied CSV

`cgbmv_test.csv` differs from the original distributed with the task specification in exactly one place: the
`expect_result` of `TC_ED_241` (`invalid_trans`, trans=999) is changed from `ACLBLAS_STATUS_INVALID_ENUM` to `ACLBLAS_STATUS_INVALID_VALUE`.

The reason is that `aclblasSgbmv` in the same directory returns `ACLBLAS_STATUS_INVALID_VALUE`
for the same invalid `trans` (`blas/gbmv/arch35/sgbmv_host.cpp`), and the two gbmv operators should be consistent on identical input errors. Per the review comments,
`aclblasCgbmv` was unified to `ACLBLAS_STATUS_INVALID_VALUE`, and the expected value of this case was updated accordingly.

The `expect_result` column is parsed by `parseStatus` in `test/frame/csv_loader.h` and asserted case by case, so this cell
must be synchronized with the implementation; otherwise `TC_ED_241` will fail. The remaining 1200 rows of the task-supplied CSV,
as well as the 14 negative cases that already expected `ACLBLAS_STATUS_INVALID_VALUE`, were not changed.

## Filtered Cases

The task-supplied test guidance allows filtering cases that cause abnormal behavior of the benchmark, provided explanations are given. The following 7 cases were not included in the test project because the FP32 Netlib golden itself is unreliable:

| Case | Filtering Reason |
| --- | --- |
| Supplementary cases `TC_SUP_NM_EX_0744/0802/0918/0944` (normal-distribution mirrors of task cases `TC_EX_0744/0802/0918/0944`) | FP32 golden drift under long same-sign accumulation. Relative to the double-precision `cblas_zgbmv` reference, some golden components of 0918 and 0944 already exceed the per-element cap (1.05~1.15x), and the goldens of 0744 and 0802 are close to the cap (0.982x and 0.998x); the operator error does not exceed 0.151x of the cap |
| Fixed inputs `N/T/CGoldenPrefixOverflow` | The serial golden overflows to Inf/NaN during intermediate accumulation while the correct result is finite; the operator output is finite and consistent with the double-precision reference |

The corresponding original task-supplied cases `TC_EX_0744/0802/0918/0944` remain in `cgbmv_test.csv` and are judged and pass per the criteria above.

## Optional Columns of the Supplement CSV

| Column | Default | Meaning |
| --- | --- | --- |
| `a_align_offset` / `x_align_offset` / `y_align_offset` | 0 | Number of complex elements by which the Device pointer is offset relative to the allocation start (the offset prefix is filled with 0xFF and the y prefix is verified to be unwritten) |

The large-value alpha/beta in the supplementary cases have a modulus of about 1e2~1.5e2, and the output length is >= 224; all cases are judged as-is per the criteria above.
