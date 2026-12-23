# aclblasStbsv arch22 Test Description

Applicable environment: Ascend 910B3, CANN 9.1.0, Linux aarch64. The historical acceptance version da2b134 passed full accuracy 1786/1786 and all 200 performance items; subsequent code changes require a new complete re-verification of the actually built version, and old results cannot be reused as passing conclusions for the new version.

## Accuracy Cases

- Original task CSV: `stbsv_test.csv`, 1200 items, including accuracy checks of the 200 performance parameters; the file and generation rules are unchanged.
- RAW supplement: 576 items, without strengthening the diagonal and without conditioning the inputs. Uniform [-5,5] and the specified normal distribution each account for half, covering 12 uplo/trans/diag combinations, positive/negative strides, padding, k>=n, and the n=32769 fallback path.
- Independent GTests: 11 items, covering the null handle, INT_MIN invalid stride, UNIT diagonal Inf/NaN ignoring, tiny numbers, exponent boundaries, NaN propagation with zero band coefficients, exact FMA midpoints, and scaled buffer switching; internal sub-checks are not additionally counted as GTests. INT_MIN covers n=0/1/2/16 and all uplo/trans/diag combinations with real non-empty A/x buffers, uniformly requiring INVALID_VALUE; the CSV's INT_MIN cases also allocate minimal non-empty x buffers, preventing null-pointer validation from masking stride errors.
- golden: cblas_stbsv of Netlib BLAS 3.12.0, not replaced by OpenBLAS or an independent approximate solver.
- FLOAT32 determination: rtol=atol=2^-13, matched_ratio>=0.99, and per-element error <= max(0.01,32×golden element ULP). Negative tests verify status codes, and numerical tests keep padding checks.

Keep the complete run logs and the actually loaded library paths; the full accuracy test should be 1787 items passed, 0 failed. Internal sub-checks of independent tests are not counted again as GTests.

The narrow-band window boundary adds 4 shape groups of n/k at 3001/8, 4096/8, 4097/15, and 15873/8, combined with 3 lda values, upper/lower triangles, N/T/C, positive/negative strides, and the two original distributions, for 288 internal checks in total, covering window rebuilding, tail blocks, and UB capacity boundaries; the original CSV, the 576 RAW items, or the GTest totals are not changed.

## Reference Semantics of Zero Values and Abnormal Diagonals

Netlib 3.12.0's `stbsv.f` first checks `X(J).NE.ZERO` under NO_TRANS, and performs the NON_UNIT diagonal division only within that branch; the upper/lower triangle and non-unit stride branches are consistent. The T/C path performs the NON_UNIT division even for a zero pivot. Therefore, when `b=0` and the diagonal is zero or NaN, NO_TRANS can keep zero, and T/C can yield NaN; this is consistent with the reference implementation, without forcibly unifying the abnormal value results of the two transpose modes, and without adding singularity detection.

Reference: [Netlib 3.12.0 original implementation](https://github.com/Reference-LAPACK/lapack/blob/v3.12.0/BLAS/SRC/stbsv.f#L268-L332). NO_TRANS's zero-value check wraps the division and subsequent updates; it cannot be changed to dividing first and then skipping the update based on whether the quotient is zero.

`ZeroPivotSpecialDiagonalMatchesNetlib` adds 480 internal check groups, covering ±0 right-hand sides, zero/NaN diagonals, UNIT/NON_UNIT, upper/lower triangles, N/T/C, positive/negative strides, and padding. The shapes are 1/0, 17/1, 1024/256, 3001/8, and 32769/1 (n/k), covering under the queried budget of 910B3 the tiny global path, cache, multi-core owned, narrow window, and over-budget global fallback respectively. Each group first calls the real Netlib golden and explicitly confirms the zero/NaN classification above, then verifies the device results element by element; the matching ratio is not used to let special-value differences pass.

## Performance Cases

TC_PF_1001 through TC_PF_1200, 200 items in total, keep the original task parameters; each item runs an independent msprof op with warm-up=5, and the arithmetic mean is taken over all 15 valid samples, for 3000 samples in total. GTest wall time, device event timing, minimum values, or filtered samples are not used for formal determination.

The caps of all 200 items are the GPU baselines gpu_ms×1000/0.8 microseconds; the first five items additionally take the stricter of that and 198, 379.8, 659.5, 1725, and 2365 microseconds. The input right-hand side b is restored each time, and the previous solution is not used as new input. Only when the tested version has all 200 items compliant, with no missing items and no NO_REF, can the version be declared as passing.

Keep all raw OpBasicInfo CSVs and application collection logs for each item, and associate the GPU benchmarks with the original parameters. Verify the Op Name, the actual 15 positive finite samples, and the full mean; any missing item, collection failure, or over-limit item fails.

## Files and Project Relations

`stbsv_test.cpp` is the CSV-driven GTest and supplementary tests, directly calling the public `aclblasStbsv` interface. The test reuses the parent directory's `stbsv_param.h` and `stbsv_golden.h` and the ops-blas framework. The development-period fused/non-fused order reference has been deleted, and the formal golden is still Netlib.

The code snapshot needs to be combined with the complete ops-blas project; the build target is stbsv_test, the SOC is ascend910b3, and the reference library selection is Netlib BLAS. The complete project and its standard test entry follow the personal repository's commit branch.

## Test Steps

With a complete project already configured with CANN 9.1.0 and the Netlib reference library, you can use the following entry:

```bash
bash build.sh --soc=ascend910b3 --ops=stbsv
cmake -S . -B build -DREFBLAS_LIB=/usr/local/lib/libblas_netlib.so \
  -DREFBLAS_INCLUDE_DIR=/usr/local/include
cmake --build build --target stbsv_test -j8
./build/test/tbsv/stbsv/stbsv_test > stbsv-precision.log 2>&1
```

Adjust the reference library path per the actual Netlib installation location. Check ldd and `[STBSV-LOADED-LIB]` to ensure that the operator library and Netlib of this build are loaded. Formal performance can be run in the source root directory within the same Shell:

```bash
set -euo pipefail
runtime=$(mktemp -d)
cp build/libops_blas.so build/test/tbsv/stbsv/stbsv_test "$runtime/"
export LD_LIBRARY_PATH="$runtime:${LD_LIBRARY_PATH:-}"
export STBSV_EXPECTED_LIBRARY="$runtime/libops_blas.so"
readelf -d "$runtime/stbsv_test" > "$runtime/dynamic-tags.txt"
grep -q '(RUNPATH)' "$runtime/dynamic-tags.txt"
! grep -q '(RPATH)' "$runtime/dynamic-tags.txt"
ldd "$runtime/stbsv_test" > "$runtime/ldd.txt"
"$runtime/stbsv_test" > "$runtime/precision.log" 2>&1
grep -Fq '[  PASSED  ] 1787 tests.' "$runtime/precision.log"
! grep -Fq '[  FAILED  ]' "$runtime/precision.log"
output=$(mktemp -d)
for number in $(seq 1001 1200); do
  case="TC_PF_$number"
  STBSV_EVENT_PERF=1 msprof op --aic-metrics=BasicInfo --warm-up=5 --launch-count=15 \
    --output="$output/$case" \
    --application="$runtime/stbsv_test --gtest_filter=*$case" \
    > "$output/$case.log" 2>&1
  grep -Fq "[STBSV-LOADED-LIB] $STBSV_EXPECTED_LIBRARY" "$output/$case.log"
  grep -Fq '[  PASSED  ] 1 test.' "$output/$case.log"
  ! grep -Eq '\[ERROR\]|\[  FAILED  \]' "$output/$case.log"
done
cmp build/libops_blas.so "$runtime/libops_blas.so"
cmp build/test/tbsv/stbsv/stbsv_test "$runtime/stbsv_test"
```

Keep the source path for CSV loading; do not rebuild or run other NPU jobs in parallel during sampling. `STBSV_EXPECTED_LIBRARY` rejects mixed libraries; use the same frozen runtime library for accuracy and all performance sampling. msprof warms up 5 times itself, and `STBSV_EVENT_PERF=1` keeps the extra calls that restore the original b and optional event diagnostics; event values are marked NOT_FORMAL_ACCEPTANCE and are not formal acceptance.

Verify the actual raw sample count and full mean of each item, rather than deriving them from the launch-count parameter or the GTest total duration. HDC failures, 0 success, empty CSV, or 0 us are not passes. The test README independently gives the steps, without depending on acceptance material directories not submitted with the code PR.
