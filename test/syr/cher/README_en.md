# aclblasCher Self-Test Description

## Directory

| Path | Description |
|------|------|
| `cher_param.h` / `cher_golden.h` | CSV parameter parsing and handwritten CPU reference implementation (including negative incx) |
| `arch35/cher_npu_wrapper.h` | NPU invocation wrapper |
| `arch35/cher_test.cpp` / `cher_test.csv` | GTest + 1200-case table |
| `run_self_test.py` | CSV case count + all-green GTest self-check (outputs `self_test_summary.json`) |
| `run_memcheck.py` | mssanitizer memcheck gate (`starts>0` prevents fake green, outputs `memcheck_summary.json`) |
| `test_validation.py` | Host-only unit tests that actually import the two scripts above (BL-34) |

## Environment

- Hardware: Ascend 950PR (soc=`ascend950`, arch35)
- CANN: consistent with the requirements of the ops-blas main repository

## Compilation and Run

In the repository root directory:

```bash
bash build.sh --ops=cher --soc=ascend950 --run --device=0
# Explicit Release is recommended (consistent with the performance gate of the task specification)
# Ensure -DCMAKE_BUILD_TYPE=Release through CMAKE_OPTIONS or inside build.sh
```

The expected output includes:

```text
[  PASSED  ] 120N tests.
```

(1200 CSV parameterized cases + fixed contract cases: `NullHandle` / `CsvCaseCount` / Host·Device alpha, and so on)

## Two-Script Gates (Merged Review Convention)

```bash
# Host-only: CSV / memcheck determination logic (no NPU dependency)
python3 test/syr/cher/test_validation.py

# Case count + all-green GTest self-check (outputs self_test_summary.json)
python3 test/syr/cher/run_self_test.py --binary ./build/test/syr/cher/cher_test

# mssanitizer memory safety (requires CANN mssanitizer installed; exit code 3=SKIP when the tool is missing)
python3 test/syr/cher/run_memcheck.py --binary ./build/test/syr/cher/cher_test
```

## Case Classification (CSV)

- Accuracy / functionality: basic sizes, uplo combinations, alpha special values, strides, lda padding, fill patterns, boundary and negative cases (including `n=0`, `alpha=0`, invalid enums, `INT_MIN` incx), Inf/NaN
- Performance: `TC_PF_*` prefix cases in the CSV (run through ST in the same batch as accuracy; for formal perf sampling, follow the task specification msprof op process)

## Accuracy Standards

The real / imaginary parts are verified separately per the **mixed tolerance** (matched_ratio + max_abs_error) of ops-blas / opbase; the diagonal imaginary parts must be close to 0; the non-uplo / padding regions remain unchanged (NaN-aware).
