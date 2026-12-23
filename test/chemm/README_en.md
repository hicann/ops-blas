# aclblasChemm Test Description

This directory provides the CSV-driven tests of `aclblasChemm`; `arch22` corresponds to the Atlas A2 / A3 series products.

## Directory Structure

```text
test/chemm/
├── CMakeLists.txt
├── README.md
├── chemm_golden.h            # CPU reference implementation (invokes CBLAS to compute the golden)
├── chemm_param.h             # Parsing from CSV rows to case parameters
└── arch22/
    ├── chemm_npu_wrapper.h   # Device-side operator invocation wrapper
    ├── chemm_test.cpp        # GTest case entry
    ├── chemm_test.csv        # CI actual-run set (header + the first 50 accuracy cases)
    └── chemm_test_full.csv   # Full set (1000 accuracy + 200 performance)
```

## CSV Case Set

The task ships a total of 1200 cases: 1000 accuracy/API cases and 200 performance cases, with the complete set saved in
`chemm_test_full.csv`. Accuracy cases cover LEFT/RIGHT, UPPER/LOWER, unaligned sizes, leading dimensions,
complex scalars, Inf/NaN, zero-dimension quick returns, and invalid parameters, with uniform and normal distributions each accounting for about half; performance
cases use compact leading dimensions, corresponding point by point to the GPU baseline provided by the task.

To fit the time/memory budget of the PreSmoke shared test pool, the actually-run `chemm_test.csv` of the test code retains only
the header and the first 50 accuracy cases (`chemm_test.cpp` reads the same-named `.csv` through `ReplaceFileExtension2Csv(__FILE__)`,
so that file name is fixed). For a local full regression, overwrite `chemm_test.csv` with `chemm_test_full.csv` and rerun.

## Build and Run

```bash
bash build.sh --soc=ascend910b3 --ops=chemm
bash build.sh --soc=ascend910b3 --ops=chemm --run
```

## Determination Standards

Accuracy verifies the real and imaginary parts of COMPLEX64 separately: `rtol=2^-10` and `atol=2^-16`, with a match rate of no less than
99%, and a maximum absolute error not exceeding the upper limit specified by the ecosystem FLOAT32 standard.

Performance cases are skipped by default and require setting `CBLAS3_PERF_MODE=1` before running: warm up 5 times first, then sample the mean device Event elapsed time 60 times; the three mandatory cases of the task specification §3.3 must satisfy their absolute elapsed-time thresholds.
