# csyr ST Test Project (test/syr/csyr)

A CSV-driven GTest test project for `aclblasCsyr` (complex symmetric rank-1 update, direct kernel invocation).
The ground-truth source of the test design is this README (17-column CSV structure, fill token table, G1-G4 placement, pre-execution annotations).

## 1. Project Structure

```text
test/syr/csyr/
├── CMakeLists.txt              # ops_blas_add_gtest_tests(csyr_test csyr_ut)
├── csyr_param.h                # 17-column CSV parameter parsing
├── csyr_golden.h               # Self-implemented golden (no conjugation, diagonal as ordinary complex, only the uplo triangle;
│                               #   streaming column-wise API for large-n cases to compute and compare on the fly)
├── csyr_fill_ext.h             # Fill extensions (RANDOM_GAUSS_5_2 / VALUE_NEG_ZERO /
│                               #   INJECT_NAN_ONE_ELEMENT / SINGLE_POS_INF); the rest delegates to test/frame/fill.h
├── csyr_verify_ext.h           # Dual-gate accuracy accumulators (spec gate + CSV MERE/MARE gate, real/imag judged separately, NaN==NaN equality)
│                               #   + G3 snapshot/whole-storage bitwise comparator (decoupled from gtest, independently reusable)
├── README.md                   # This file (the G4 convention is described in §4)
└── arch22/
    ├── csyr_test.cpp           # 4 CSV-driven suites (unified INSTANTIATE prefix Csyr): CsyrL0Test(18)/CsyrL1Test(68)/CsyrL2Test(40) + regression CsyrFullTest (first 50 rows of csyr_test.csv smoke)
    ├── csyr_ut.cpp             # host/tiling unit tests (independent gtest binary)
    ├── csyr_npu_wrapper.h      # H2D/D2H wrapper (host pointer pass-through rules and x_len short-buffer support)
    ├── csyr_l0_test_cases.csv  # L0 case table
    ├── csyr_l1_test_cases.csv
    ├── csyr_l2_test_cases.csv
    └── csyr_test.csv           # Regression table (smoke version: first 50 rows of the task case pool, sharing the PreSmoke pool convention)
```

## 2. Reproduction Steps

Environment: an NPU machine with CANN 9.1.0 installed (host or container both work); the NPU card number is specified by `build.sh --device=N`
(which compiles `-DTEST_DEVICE_ID=N` into the test binary; card 0 by default).

```bash
# Compile (ops-blas repository root directory)
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh && \
  bash build.sh --ops=csyr --soc=ascend910b3 --device=0
```

Run gtest (executed by level; `--device` is also passed through to build.sh):

```bash
./build/test/syr/csyr/csyr_test --gtest_filter='*/CsyrL0Test.*'            # L0: 18 cases
./build/test/syr/csyr/csyr_test --gtest_filter='*/CsyrL1Test.*:*/CsyrL2Test.*'      # L1+L2: 108 cases
./build/test/syr/csyr/csyr_test --gtest_filter='*/CsyrFullTest.*'          # Regression: first 50 rows of csyr_test.csv smoke
./build/test/syr/csyr/csyr_test --gtest_filter='*/CsyrFullTest.*-*TC_PF*'  # Regression non-performance part

# The pure kernel elapsed time of the 4 benchmark cases is collected with msprof (average over >50 valid samples after warmup):
#   msprof --application ./build/test/syr/csyr/csyr_test \
#          --gtest_filter=**/L2_034:...
```

## 3. CSV Column Structure and Fill Tokens

17 columns (csyr_test.csv is a 14-column subset; the three missing columns take the parsing defaults): `case_name, description, uplo, n, alpha_real, alpha_imag, x, incx, a, lda,
x_len, handle, untouched_check, expect_result, mere_threshold, mare_multiplier, random_seed`.

| Column | Semantics |
|---|---|
| x_len | Empty=default n; a number overrides the logical length of x (physical buffer 1+(x_len-1)·\|incx\|, for K-dimension mismatch scenarios) |
| handle | VALID (default) / NULLPTR (invoked with a nullptr handle, expecting 9) |
| untouched_check | TRUE: snapshots the unreferenced triangle (including padding rows) before execution, and compares element by element **bitwise** for equality after execution |
| expect_result | ACLBLAS_STATUS_{SUCCESS(0), INVALID_VALUE(3), HANDLE_IS_NULLPTR(9), INVALID_ENUM(10)} |
| mere_threshold / mare_multiplier | 2⁻¹³ / 10.0, the project's MERE/MARE dual gates (judged together with the spec gate) |

Fill tokens: `RANDOM_NORM_5_5` (uniform [-5,5]), `RANDOM_GAUSS_5_2` (normal, μ~U(-5,5),
σ~U(0.1,2), real/imaginary independent), `VALUE_NORM_0/INF/NAN`, `VALUE_NEG_ZERO` (bit-level -0.0,
exposed by the G3 mask sign flip), `RANDOM_ALTER`, `RANDOM_EXTREME`, `INJECT_NAN_ONE_ELEMENT`,
`SINGLE_POS_INF`, `NULLPTR`.

A-side fill note: the full storage of A is filled per token (the unreferenced triangle holds non-trivial values, strengthening G3 detection power);
the accuracy comparison covers only the uplo triangle (including the diagonal), and the unreferenced triangle/padding is locked as "no read no write" by the snapshot assertion.
`alpha_real=null` denotes a negative case with a null alpha pointer; negative values of n/lda/incx are passed through literally (no clamping).

## 4. G4: Unified Convention for the n Upper Bound (Must Read)

**This operator uniformly supports the upper bound n ≤ 4864**. In the current build (S=3 triple buffering), the decisive layout at B=1 is the interleaved
slim-slot domain: `4·nPad + S·(2·nPad+64) + 32 ≤ 49152 floats` (that is, `10·nPad + 224`, S=3;
nPad ≤ 4892 all fit, and the quota keeps 4864). With S=3, the SoA fallback layout only accommodates nPad ≤ 4032,
and dispatch degrades dynamically (csyr_host.cpp batchCols budget).

- `n = 4864` (L2_018) and `n = 4863` (L2_020, non-64-multiple tail block) are valid inputs returning SUCCESS;
- **`n > 4864` (L2_019, n=4865) returns `ACLBLAS_STATUS_INVALID_VALUE`—inputs beyond the supported upper bound
  are rejected as invalid parameters; the convention is per the UB budget derivation above, hereby noted**;
- Code location: the `CSYR_MAX_N = 4864` check in `blas/syr/arch22/csyr_host.cpp` (step 3 of the validation order).
- **lda/|incx| upper bounds**: the element-level GM offset spans
  `(n-1)·lda + n` (A) and `(n-1)·|incx| + 1` (x) must be ≤ 2^31; out of bounds returns
  `ACLBLAS_STATUS_INVALID_VALUE` (the n==0 quick return is unaffected; the contract is in the
  aclblasCsyr API description of blas/syr/README.md).

## 5. Implementation Notes

1. **Large-n memory (L2_018/020)**: at n=4864, A≈189MB per copy. The project uses **streaming golden**
   (`ComputeGoldenCsyrColumn` computes and compares column by column on the fly, without materializing the whole golden matrix), so the host peak
   ≈ the input snapshot + two copies of actual ≈ 380MB + one device-side copy of A, within the single-case budget.
2. **Golden association order alignment**: like the NPU kernel, the golden folds α into the column scalar
   `t_j = α·x(j)`, then aligns at the kernel's muls+fused axpy (vmla single-rounding) granularity:
   `Δre = fmaf(x(i).im, −t_j.im, x(i).re·t_j.re)`,
   `Δim = fmaf(x(i).im, t_j.re, x(i).re·t_j.im)` (multiply-add association order aligned; fmaf is an explicit library call, and `-ffp-contract=off` only constrains other expressions).
   A two-stage rounding reference implementation (rounding once for the product and once for the addition) would leak half an ULP (8.0) of the large product term
   (~1.8e8) as absolute error on the near-cancellation elements of α=1e6, touching the per-element gate max(1e-2, 32·ULP);
   after fma alignment, the kernel and the golden are bitwise identical across all α magnitudes.
3. **K-dimension mismatch (L2_005/006)**: the CSV registers expect=INVALID_VALUE (the spec models
   raises_error). The C interface has no way to sense the physical length of x (the host validation order does not include it, by implementation design ruling),
   and the pre-execution note is: if the implementation cannot detect it, these two cases degrade to
   "the process does not crash + no out-of-bounds write dispatched (corroborated by the G3 snapshot)" and are recorded in the report. The project has allocated
   short buffers per the x_len column and invoked with the declared n, so either conclusion can be carried.
4. **Quick return (n=0 / α=(0,0))**: besides returning SUCCESS, it asserts that the full storage of A is bitwise unchanged; when n=0 the storage is empty and is satisfied naturally.
5. **NaN equality**: when actual and golden are both NaN, it counts as matched (±Inf with equal bits also counts as matched);
   NaN payload / ±0 sign differences are reported only in the G3 snapshot (bitwise).
6. **Determinism (L1_085/086)**: 3 consecutive runs with the same parameters, each judged against the golden by the dual tolerance gates, and run_i is further
   compared with run_1 by the same gates (bit-exact is not required; spec determinism.required=false).
7. **Performance cases**: `pf_smoke*` (L0, warmup 5 + sampling 10) only verifies the pipeline and does not judge compliance;
   `pf_*`/`TC_PF*` (L2, warmup 10 + sampling 60) output
   `[PERF] <case> n=<n> uplo=<U|L> incx=<i> avg_time=<x> us (...)`; formal compliance determination follows the
   pure kernel elapsed time of msprof.
8. **Known sensitivity**: large-value cases like α=1e6 have cancellation points in float32 (intermediate quantities of α·x(i)·x(j)
   ~1e7, with results possibly near zero), and any ULP-level association order difference may touch the max_abs_error gate
   (max(1e-2, 32·ULP)). The golden has been aligned to the kernel association order to minimize this difference; if such
   cases still fail, it is a genuine accuracy finding, recorded per the specification convention, without relaxing the cases.
