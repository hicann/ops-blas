# aclblasCsyr2k Test Description

This directory provides a CSV-driven GTest covering both the Ascend 950PR/950DT (arch35) and Atlas A2/A3 (arch22) platforms. The test calls `aclblasCsyr2k` in the formal library, and generates the CPU golden with `cblas_csyr2k` of Netlib CBLAS. `ACLBLAS_OP_C` is verified with the non-conjugated `ACLBLAS_OP_T` semantics.

The test sources of the two platforms are compiled in isolation by architecture directory (see `ops_blas_get_test_target_sources` of `cmake/test.cmake`): `--soc=ascend950` compiles only `arch35/`, and `--soc=ascend910b3` / `ascend910b4` compile only `arch22/`, so the wrappers on both sides are independent yet behave consistently.

## Directory Structure

```text
csyr2k/
├── CMakeLists.txt
├── README.md
├── csyr2k_golden.h
├── csyr2k_param.h
├── arch22/
│   ├── csyr2k_npu_wrapper.h
│   ├── csyr2k_test.cpp
│   └── csyr2k_test.csv
└── arch35/
    ├── csyr2k_npu_wrapper.h
    ├── csyr2k_test.cpp
    ├── csyr2k_test.csv
    └── csyr2k_test_smoke.csv
```

## Cases and Determination

- `arch35/csyr2k_test.csv` is the official 1200-case list shipped with the task: 1000 functional/accuracy cases and 200 performance cases.
- `arch35/csyr2k_test_smoke.csv` keeps the first 50 data rows of the complete case file and is loaded by GTest by default, to shorten the smoke pipeline run time. Setting `CSYR2K_FULL_CSV=1` switches back to the complete 1200 cases.
- The official fixed seeds must remain unchanged, where `TC_EX_0431` is `20260431` and `TC_EX_0539` is `20260539`.
- The real and imaginary parts of the specified triangle are judged separately per the FLOAT32 standard: `rtol=2^-10`, `atol=2^-16`, matched ratio no lower than 99%, and satisfying the maximum absolute error limit.
- The unspecified triangle and input C are compared bit by bit to ensure they remain unchanged.
- Coverage includes `N/T/C`, `UPPER/LOWER`, complex alpha/beta, leading-dimension padding, zero dimensions and quick returns, invalid parameters, Inf/NaN, and the task specification performance sizes.

## arch22 Cases and Determination

`arch22/csyr2k_test.csv` contains the 79 cases of Atlas A2/A3, covering `N/T/C` × `UPPER/LOWER`, square sizes of 1..256 (including the 127/128/129 Cube tile boundaries), rectangles with `k != n`, complex alpha/beta, degenerate paths of `alpha=0` and `k=0`, the bit-exact no-op of `alpha=0,beta=1`, leading-dimension padding, segmented accumulation of `k` beyond the kernel's compile-time singleK (8192), and invalid parameter return codes.

Besides the CSV, `arch22/csyr2k_test.cpp` also contains several independent cases: null handle, validation preceding the `n==0` quick return, negative dimensions and invalid leading dimension, null matrix pointers, the `n=0` no-op, host-side alpha/beta (without device copies), and bit-level invariance of the unspecified triangle (including NaN/Inf).

## Compilation and Run

First configure the CANN 9.1.0 environment, then use the repository's unified build entry:

```bash
cd /path/to/ops-blas
source "${ASCEND_HOME_PATH}/set_env.sh"

# Compile the formal ops_blas and csyr2k_test
bash build.sh --ops=csyr2k --soc=ascend950

# Run the first 50 CSV cases and independent tests by default
bash build.sh --ops=csyr2k --soc=ascend950 --run --device=0

# Atlas A2/A3 (arch22)
bash build.sh --ops=csyr2k --soc=ascend910b3
bash build.sh --ops=csyr2k --soc=ascend910b3 --run --device=0

# For full acceptance, explicitly run all 1200 CSV cases
CSYR2K_FULL_CSV=1 bash build.sh --ops=csyr2k --soc=ascend950 --run --device=0

# Atlas A2/A3 (arch22)
bash build.sh --ops=csyr2k --soc=ascend910b3
bash build.sh --ops=csyr2k --soc=ascend910b3 --run --device=0
```

If you need to filter cases, you can run the test program directly after building:

```bash
# Exclude performance cases and run functional and accuracy regressions
CSYR2K_FULL_CSV=1 ASCEND_DEVICE_ID=0 build/test/syr2k/csyr2k/csyr2k_test \
  '--gtest_filter=*-Csyr2k/Csyr2kArch35Test.CsvDriven/TC_PF_*'

# Run the three performance cases of the task specification; the test warms up internally first, then samples 51 times
CSYR2K_RUN_PERF=1 ASCEND_DEVICE_ID=0 \
  build/test/syr2k/csyr2k/csyr2k_test \
  --gtest_filter=Csyr2kArch35Test.PerformanceRequiredCases \
  --gtest_color=no
```

Performance acceptance must use Ascend device code compiled with `-O3`; results of explicit `-DCMAKE_BUILD_TYPE=Debug` (`-O0`) cannot serve as task specification performance conclusions. When the repository does not specify a build type, Release is the default (the convention after the #363 fix, with the outdated wording here corrected in sync by #831).
