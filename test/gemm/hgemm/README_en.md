# aclblasHgemm Test Description (Ascend 950PR / arch35)

> **Adapted hardware**: Ascend 950PR (arch35)
> **CANN version**: CANN 9.1.0 (asc-devkit >= 9.1)
> **Data type**: FLOAT16 (`aclblasHalf`, IEEE 754 binary16 bit patterns)

## Directory Structure

```text
test/gemm/hgemm/
├── CMakeLists.txt           # Registers the hgemm_test target
├── hgemm_param.h            # CSV case parameter parsing (task specification §3.5 column format)
├── hgemm_golden.h           # FLOAT32 reference (cblas_sgemm) + §3.2 mixed tolerance determination
├── run_self_test.py         # Full accuracy regression: CSV row/execution count check + summary.json
├── run_memcheck.py          # mssanitizer memcheck grouped check (contracts/negative/success paths)
└── arch35/
    ├── hgemm_npu_wrapper.h  # Device memory transfer + aclblasHgemm invocation wrapper
    ├── hgemm_test.cpp       # GTest: accuracy cases + TC_PF performance measurement + dedicated assertions
    └── hgemm_test.csv       # 1200 CSV cases (1000 accuracy + 200 performance)
```

## Environment Preparation

```bash
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh   # Or an equivalent environment script
# Dependencies: gtest, Netlib cblas (libblas / libopenblas)
```

## Build

```bash
bash build.sh --soc=ascend950 --ops=hgemm
```

Artifact: `build/test/gemm/hgemm/hgemm_test` (the CSV is copied automatically by CMake to the executable directory, and read from the source directory at runtime).

## Accuracy Verification (1000 CSV cases + 2 dedicated assertions, excluding TC_PF)

```bash
./build/test/gemm/hgemm/hgemm_test --gtest_filter='-*TC_PF*'
```

- **Case composition**: 1000 accuracy cases = 980 success paths (element-by-element golden comparison) + 20 negative validations
  (parameter validation return code assertions); plus 2 dedicated TEST_F (`CsvCompositionAssert` case count integrity assertion,
  `ZeroingOrderedAfterInFlightGemm` stream order regression), totaling 1002 executions

- **Golden rule** (task specification §3.1/§3.2/§3.5): inputs are quantized to FLOAT16 and then computed in FLOAT32 (Netlib `cblas_sgemm`)
  `C = alpha*op(A)*op(B) + beta*C`, with the result converted back to FLOAT16 by IEEE 754 round-to-nearest, comparing the full `ldc*n` buffer element by element
  (leading dimension padding rows asserted as "not rewritten by the operator")
- **Determination standard** (FLOAT16 tier): rtol = atol = 2^-10, matched_ratio >= 0.99, max_abs_error <= max(1e-1, 32*ULP);
  Inf/NaN equivalence rules: both NaN, same-sign Inf, or one NaN with the other ±Inf are judged equivalent, with non-finite values not counted in the ratio statistics
- Coverage: full transposition combinations (L0), size scan 1→2048 including primes/powers of 2 ±1 (MN), scalar special values (AB), leading dimension padding (LD),
  Inf/NaN fill (FL), medium coverage (CV), boundary negatives (ED: m/n=0 no-op, k=0, null pointers, invalid enumerations, negative dimensions,
  beta=0 with NaN C, etc.), extended sampling (EX)
- Expectation: `[  PASSED  ] 1002 tests.` (the CSV case count is hard-asserted by `CsvCompositionAssert` as a fallback: 1200 total rows,
  980 success, 20 negative, 200 TC_PF, with case_name unique)

## Self-Check Scripts

```bash
python3 test/gemm/hgemm/run_self_test.py --output /tmp/hgemm_selftest
#   Full accuracy regression + CSV row/execution count check, outputting summary.json (accuracy_cases/max_abs_error, etc.)
python3 test/gemm/hgemm/run_memcheck.py --binary build/test/gemm/hgemm/hgemm_test --output /tmp/hgemm_memcheck
#   mssanitizer --tool=memcheck --leak-check=yes:
#   contracts (dedicated assertions) and csv (negative validation) each as one process, with the 84 success-path cases of smoke
#   (nine transposition combinations, LD padding, alpha=0/beta=0 degenerate branches, K tail sizes, and alpha/beta workspace
#   staging) each executed in an independent process—the workspace of the aclblas handle is process-level shared, and independent processes
#   ensure that the heap block records of the sanitizer correspond to a single launch, avoiding cross-case reuse noise;
#   requires all three kernel types to be instrumented with zero warnings, outputting summary.json
```

## Performance Verification (200 TC_PF)

```bash
./build/test/gemm/hgemm/hgemm_test --gtest_filter='*TC_PF*' | grep PERFORMANCE_SUMMARY
```

- Per case: device-resident buffers, averaged over 50 valid NPU event samples after 5 warm-ups, outputting
  `PERFORMANCE_SUMMARY_JSON={...,"avg_us":...}` (kernel-side elapsed time)
- Comparison baseline: the task-provided `gpu_baseline.csv` (H100 locked-frequency measurements, with the first 4 consistent with the typical cases of the task specification §3.3)
- Criterion: the per-case ratio (gpu_ms / npu_ms) >= 0.4; the mean ratio of all TC_PF >= 0.5 (L3 operator requirement)

## Official Rule Sampling (msprof)

Task specification §3.3 uses msprof to collect single-operator task duration as the authority (warmup 5 + mean of 10 valid samples):

```bash
msprof --application="./build/test/gemm/hgemm/hgemm_test --gtest_filter=*TC_PF_1001*:*TC_PF_1002*:*TC_PF_1003*:*TC_PF_1004*" \
       --output=/tmp/msprof_hgemm
# Parse the Task Duration(us) column of mindstudio_profiler_output/op_summary_*.csv (sorted by Task Start Time,
# with 55 dispatches per case, removing the first 5 warm-ups and taking the median)
```

## Case CSV Column Format

```text
case_name,description,transA,transB,m,n,k,alpha,a_fill,lda,b_fill,ldb,beta,c_fill,ldc,
expect_result,mere_threshold,mare_multiplier,random_seed
```

- `alpha`/`beta` written as `null` denote null pointer probing; `a_fill`/`b_fill`/`c_fill` written as `NULLPTR` denote null device pointers
- Empty `lda/ldb/ldc` are derived as the minimum legal value `max(1, physical row count)`
- Invalid `transA/transB` enumerations are written as `999` (passed through to the parameter layer to trigger `ACLBLAS_STATUS_INVALID_ENUM`)
