# aclblasCher2k (Ascend 950PR) Test Description

## 1. Environment Requirements

| Item | Requirement |
|---|---|
| Hardware | Ascend 950PR (arch35 / DAV_3510) |
| CANN | asc-devkit >= 9.1 (`ASC_DEVKIT_MAJOR >= 9 && ASC_DEVKIT_MINOR >= 1`; on earlier versions this operator is skipped automatically during compilation and running) |
| Tools | cmake >= 3.16, bisheng/ccec (installed with the CANN toolchain) |

## 2. File Structure

```text
test/her2k/cher2k/
├── README.md                     # This document (arch35-side test description)
├── CMakeLists.txt                # Mounting of ops_blas_add_gtest_tests(${OPS_BLAS} cher2k_test) (dual SOC of arch22/arch35)
├── cher2k_golden.h               # CPU golden: double main criterion (upgraded-precision cblas_zher2k) + float cross-check + parameter mirror check (shared by arch22/arch35)
├── cher2k_param.h                # CSV column parsing (alpha_real/alpha_imag/beta/nullA/B/C, etc., shared by arch22/arch35)
├── arch22/                       # arch22 (Atlas A2)-side tests; see arch22/VALIDATION.md for the verification flow
│   ├── cher2k_npu_wrapper.h
│   ├── cher2k_scalar_regression.h
│   ├── cher2k_test.cpp           # CSV-driven GTest (accuracy + scalar regression)
│   ├── cher2k_test.csv           # Default 50 cases
│   ├── cher2k_test_full.csv      # Full 1214 cases (CHER2K_FULL_REGRESSION=1)
│   ├── run_validation.sh
│   └── VALIDATION.md
└── arch35/                       # arch35 (Ascend 950PR)-side tests (described in this document)
    ├── cher2k_npu_wrapper.h      # Device load/sync/read-back wrapper
    ├── cher2k_perf.h             # TC_PF performance branch (aclrtEvent timing)
    ├── cher2k_test.cpp           # CSV-driven GTest (accuracy + performance + Host unit tests)
    ├── cher2k_test.csv           # Main CSV 1000 cases (accuracy + API cases)
    ├── cher2k_wb.csv             # White-box locked 3 cases (loaded when CHER2K_FULL_REGRESSION=1)
    └── cher2k_perf.csv           # Performance 200 cases (loaded when CHER2K_FULL_REGRESSION=1)
```

## 3. Build

> Note: when the local/target machine is Ascend 950PR (arch35), **`--soc=ascend950` must be specified explicitly** (the default SOC of build.sh is ascend910b3, which would build the arch22-side tests rather than the arch35 cases described in this document); the `--ops` name is the operator name `cher2k` (without the `_test` suffix; CMake locates it through the family nested directory `test/her2k/cher2k/`).

```bash
# Full repository build (library + all tests)
bash build.sh --soc=ascend950

# Compile only cher2k and its tests
bash build.sh --ops=cher2k --soc=ascend950
```

Build artifacts: `build/test/her2k/cher2k/cher2k_test` (GTest binary); the library is installed at `out/lib64/libops_blas.so`.

## 4. Running the Tests

### 4.1 Method 1: Run directly with build.sh

```bash
bash build.sh --ops=cher2k --soc=ascend950 --run              # Device 0
bash build.sh --ops=cher2k --soc=ascend950 --run --device=1   # Specify the device
```

### 4.2 Method 2: Task verify scripts (recommended, consistent with the self-test report rule)

The scripts are located in the task package's `test_cases/` directory (the CSV has been installed into this directory, and the scripts connect automatically):

```bash
# Full accuracy regression (automatically excluding TC_PF performance cases)
python verify_accuracy.py --repo /path/to/ops-blas --soc ascend950

# Run only one category of cases (such as smoke)
python verify_accuracy.py --repo /path/to/ops-blas --soc ascend950 --filter TC_L0

# Performance collection and benchmarking (selecting TC_PF cases, aclrtEvent timing)
python verify_performance.py --repo /path/to/ops-blas --soc ascend950

# Skip recompilation / specify the device
python verify_accuracy.py --repo /path/to/ops-blas --soc ascend950 --skip-build --device 1
```

### 4.3 Method 3: Execute GTest directly (filtered cases)

```bash
./build/test/her2k/cher2k/cher2k_test                                      # All
./build/test/her2k/cher2k/cher2k_test --gtest_filter='*TC_L0*'                # Smoke 8 cases
./build/test/her2k/cher2k/cher2k_test --gtest_filter='-*TC_PF*'               # Exclude performance
./build/test/her2k/cher2k/cher2k_test --gtest_filter='*TC_PF_1001*'           # A single performance case
```

## 5. Case Description and Determination Rules

### 5.1 Case List (per task specification §4 item 2: accuracy and performance cases in separate columns)

**Accuracy test cases (1000, main CSV `cher2k_test.csv`)**

| Prefix | Count | Content |
|---|---|---|
| TC_L0 | 8 | Smoke: uplo×trans four combinations × n=4/8 |
| TC_SQ | 92 | Size scan 1→2048 (including odd/2^n±1/unaligned) × 4 combinations |
| TC_AB | 32 | alpha/beta special values (0/1/negative/complex/purely imaginary/large) |
| TC_TK / TC_BK | 24 | k≪n low-rank (N) / k≫n (C) |
| TC_LD | 6 | Leading dimension padding |
| TC_FL | 6 | Fill modes (rand/zero/alter/extreme/Inf/NaN) |
| TC_CV | 32 | Medium size coverage |
| TC_ED | 23 | Boundaries/negatives: quick return, null pointers, invalid enumerations, OP_T, invalid ld, negative dimensions |
| TC_EX | 777 | Extended accuracy sampling (size pool×combinations×scalars×pad) |
| **Subtotal** | **1000** | All are accuracy cases, judged by golden=cblas_zher2k (double main criterion, with the float cblas_cher2k chain as cross-check) |

**Performance test cases (200, independent CSV `cher2k_perf.csv`, loaded when `CHER2K_FULL_REGRESSION=1`)**

| Prefix | Count | Content |
|---|---|---|
| TC_PF | 200 | 4 task-typical cases (UPPER/N/1024, UPPER/N/2048, LOWER/C/1024, LOWER/C/2048) + small sizes + square scan + k grid + low-rank large n + in-budget mixtures; determination thresholds taken from `gpu_ms / 0.4` of `gpu_baseline.csv` |

**White-box locked cases (3, independent CSV `cher2k_wb.csv`, loaded when `CHER2K_FULL_REGRESSION=1`, introduced with a5ecd9e)**

| Prefix | Count | Content |
|---|---|---|
| TC_WB | 3 | K4 SIMT path (n≤8) β=0 behavior lock: when β=0, the operator skips the C_old read and writes zeros directly, with the NaN/Inf (VALUE_NORM_NAN / VALUE_NORM_INF) pre-planted in C forbidden from propagating into the output uplo triangle, and the diagonal imaginary parts compared per the set-to-0 rule; determination rule same as accuracy cases |

In total, the arch35 side has 1203 cases = **main CSV accuracy 1000 + `cher2k_wb` white-box locked 3 + `cher2k_perf` performance 200** (fixed random seeds, reproducible; ST executes only the main CSV by default, with the white-box and performance cases added when `CHER2K_FULL_REGRESSION=1`).

### 5.2 Accuracy Determination (golden = cblas_zher2k double-precision main chain, comparing only the uplo triangle including the diagonal)

- The real and imaginary parts are each judged per FLOAT32: `|actual - golden| ≤ atol + rtol × |golden|`
- rtol = atol = 2^-13 (1.22e-4, the current rule of the framework verify.h FLOAT32 tier), matched_ratio ≥ 0.99, max_abs_error ≤ 1e-2 or 32 ULP
- The diagonal imaginary parts participate in the comparison per the forced set-to-0 rule; the non-uplo triangle and ldc padding use EXACT (bitwise unchanged) checks
- Return code assertions: negative cases assert item by item per the parameter validation order table (INVALID_ENUM / INVALID_VALUE / HANDLE_IS_NULLPTR)

### 5.3 Performance Determination (aclrtEvent event timing, not GTest host wall time)

- Warm up 5 times first, then take the average of 60 valid samples (>50); acceptance is based on the event mean
- Threshold: NPU mean per-invocation elapsed time ≤ the corresponding `gpu_ms / 0.4` of `gpu_baseline.csv` (= the benchmarks of the four cases in task specification §3.3)
- The four benchmark cases: UPPER/N/1024 ≤ 641.43us; UPPER/N/2048 ≤ 4157.94us; LOWER/C/1024 ≤ 680.47us; LOWER/C/2048 ≤ 4258.12us

## 6. Expected Results (measured on the final-state code of 2026-09-20)

| Item | Result |
|---|---|
| Accuracy·main table (the task's 1000 accuracy cases) | **984/984 = 100% PASS** (the remaining 16 are negative/quick-return cases with no tensor rows, gtest OK listed separately as SKIP-OK, not counted in the accuracy denominator) |
| Performance·4 task benchmarks | **4/4 compliant**: 427.21 / 3140.06 / 426.11 / 3150.77 us (benchmarks 641.43 / 4157.94 / 680.47 / 4258.12, margins +33.4% / +24.5% / +37.4% / +26.0%) |
| Performance·reference 200 cases | **200/200 PASS** (determined by `gpu_ms / npu_ms ≥ 0.4`; the tightest margin is TC_PF_1093 = 0.4111) |
| Memory·Host peak RSS | n=1024 ≈190 MiB; n=2048 ≈301 MiB (N/C paths comparable) |

- Artifacts: `cher2k_verify_results.csv` (per-case per-tensor accuracy details, with the output directory specifiable by `CHER2K_RESULT_DIR`)
  and `cher2k_perf_results.csv` (per-case performance details); both are the data sources of the self-test report and can be re-checked item by item
- The accuracy regression automatically excludes the `TC_PF` prefix (performance cases do not participate in the accuracy determination)

## 7. FAQ

| Symptom | Handling |
|---|---|
| cher2k is skipped during compilation | Check that the asc-devkit version is >= 9.1 (see §1); confirm that CHER2K is registered in `cmake/asc_devkit_version.cmake` |
| Abnormal MERE statistics of TC_FL NaN cases | The difference between the NaN input golden and the NPU reduction order is expected; the framework skips per nan-equal; filter that case and note it in the report if necessary |
| Inter-batch fluctuation of the 2048-tier performance | A known monitored item (range ~4%, median margin 7%+); re-testing is recommended with ≥3 batches×5 rounds taking the median |
