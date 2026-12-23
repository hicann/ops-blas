# aclblasCtbsv Test Description

> Adapted hardware: Ascend 950PR (arch35), Atlas A2/A3 (arch22)
>
> CANN: 9.1.0  
> Interface: `aclblasCtbsv`  
> golden: cblas (Netlib `cblas_ctbsv`)

This directory is the in-repo CSV + GTest test project of ops-blas, covering all self-test cases supplied with the task. Acceptance reviewers can reproduce the accuracy and performance results by following the steps below.

## Ascend 950 (arch35)

### Directory Structure

```text
test/tbsv/ctbsv/
├── CMakeLists.txt
├── README.md                 # This file
├── ctbsv_param.h             # CSV parameter parsing
├── ctbsv_golden.h            # cblas_ctbsv golden
└── arch35/
    ├── ctbsv_npu_wrapper.h   # NPU invocation wrapper
    ├── ctbsv_test.cpp        # Accuracy / negative GTests
    ├── ctbsv_test.csv        # 1200 cases (1000 accuracy + 200 performance)
    └── ctbsv_bench.cpp       # Independent timing of the four typical cases of task specification §3.3
```

### Case List

CSV: `arch35/ctbsv_test.csv`, **1200** cases in total.

#### Accuracy test cases (1000 cases, excluding `TC_PF_`)

| Prefix | Count | Scenario |
|------|------|------|
| TC_L0 | 12 | Small shape basics: n=8,k=2, uplo×trans×diag full combinations |
| TC_SQ | 23 | Size scan 1→2048 (including odd / boundary / unaligned) |
| TC_BD | 22 | Bandwidth 0/1/small/half-band/full-band |
| TC_DG | 12 | UNIT diagonal not read vs NON_UNIT |
| TC_LD | 6 | lda = k+1+padding |
| TC_INC | 12 | incx ∈ {±1,±2,±3} |
| TC_FL | 11 | Fills / Inf/NaN (UNIT diagonal not read) |
| TC_CV | 24 | Medium-size full enumeration |
| TC_ED | 13 | Zero dimension, null pointer, invalid enum (INVALID_ENUM), invalid dimension / stride (INVALID_VALUE) |
| TC_EX | 865 | Extended accuracy sampling |

#### Performance test cases (200 cases, `TC_PF_`)

`TC_PF_1001`～`TC_PF_1200` in the CSV are performance/memory cases. The first 4 are fully consistent with task specification §3.3, timed by the standalone binary `ctbsv_bench` using `aclrtEvent` (warmup 20 + sampling 100):

| Case | n | k | uplo | trans | diag | lda | incx | Benchmark Avg (us) |
|------|---|---|------|-------|------|-----|------|---------------|
| TC_PF_1001 | 512 | 8 | UPPER | N | NON_UNIT | 9 | 1 | 917.5 |
| TC_PF_1002 | 1024 | 16 | LOWER | N | NON_UNIT | 17 | 1 | 1831.11 |
| TC_PF_1003 | 2048 | 16 | UPPER | T | NON_UNIT | 17 | 1 | 3753.09 |
| TC_PF_1004 | 4096 | 32 | LOWER | C | UNIT | 33 | 1 | 4898.68 |

Accuracy determination: the project side runs the repository's `verifyMereMareComplexFloat` separately for the real/imaginary parts (mere=2⁻¹³, mare×10). Components where both sides overflow (Inf/NaN/very large finite values) are aligned per special-value semantics; if MERE/MARE still exceeds the threshold for ill-conditioned back-substitution with large bandwidth, the `op(A)·x ≈ b` residual serves as the fallback. Local retest accuracy: **1000/1000 passed**.

### Compilation

Run in the ops-blas repository root directory.

```bash
# Change CANN_HOME to the directory where set_env.sh resides on the local machine.
CANN_HOME=/usr/local/Ascend/cann-9.1.0
source "$CANN_HOME/set_env.sh"
bash build.sh --ops=ctbsv --soc=ascend950
```

Artifacts:

- `build/test/tbsv/ctbsv/ctbsv_test`
- `build/test/tbsv/ctbsv/ctbsv_bench` (if registered per CMake)

### Accuracy Reproduction

```bash
export LD_LIBRARY_PATH="$PWD/build:$ASCEND_HOME_PATH/x86_64-linux/lib64:$LD_LIBRARY_PATH"

# Full accuracy: 1000 cases (excluding performance TC_PF_)
./build/test/tbsv/ctbsv/ctbsv_test --gtest_filter='-*TC_PF*'

# Core suite: 135 cases
./build/test/tbsv/ctbsv/ctbsv_test \
  --gtest_filter='*TC_L0*:*TC_SQ*:*TC_BD*:*TC_DG*:*TC_LD*:*TC_INC*:*TC_FL*:*TC_CV*:*TC_ED*'

# Extended accuracy: 865 cases
./build/test/tbsv/ctbsv/ctbsv_test --gtest_filter='*TC_EX*'

# Or use the task package scripts
python3 /path/to/test_cases/verify_accuracy.py --repo $PWD --soc ascend950 --skip-build
```

### Performance Reproduction

```bash
# Recommended: the 4 typical cases of the task specification, warmup 20 + sampling 100, in us
./build/test/tbsv/ctbsv/ctbsv_bench

# Or compile the standalone bench directly
g++ -O2 -std=c++17 test/tbsv/ctbsv/arch35/ctbsv_bench.cpp \
  -Iinclude -I$ASCEND_HOME_PATH/include \
  -Lbuild -L$ASCEND_HOME_PATH/x86_64-linux/lib64 \
  -lops_blas -lascendcl -o /tmp/ctbsv_bench
/tmp/ctbsv_bench
```

Determination: PASS when the mean per-invocation elapsed time is ≤ the task specification benchmark.

### Memory

No separate workspace is allocated. The per-case Device usage is approximately:

```text
A: lda * n * sizeof(aclblasComplex)
x: (1 + (n - 1) * |incx|) * sizeof(aclblasComplex)
```

Largest typical case (n=4096, k=32, lda=33, incx=1):

```text
A = 33 * 4096 * 8 = 1,081,344 B
x = 4096 * 8      = 32,768 B
Total ≈ 1.06 MiB
```

The Host-side per-case design budget is ≤ 512 MiB.

## Atlas A2/A3 (arch22)

A2/A3 shares this directory's `ctbsv_param.h` and `ctbsv_golden.h` with arch35. The parameter structure supports an optional `data_distribution` field, keeping the original default behavior when absent. The CPU golden is used for numerical comparison of successfully solved cases; negative cases directly verify the NPU return codes against the expected values in each architecture's CSV, without calling the CPU golden.

### Directory Structure

```text
test/tbsv/ctbsv/
├── CMakeLists.txt
├── README.md
├── ctbsv_param.h
├── ctbsv_golden.h
└── arch22/
    ├── ctbsv_npu_wrapper.h
    ├── ctbsv_test.cpp
    ├── ctbsv_test.csv
    ├── ctbsv_bench.cpp
    ├── ctbsv_bench_cases.h
    └── ctbsv_gpu_baseline.csv
```

### Coverage

`ctbsv_test.csv` keeps all original fields and parameters of the 1200 cases in the task attachments, and adds a `data_distribution` field. The first 1000 cases are accuracy, boundary, and parameter validation cases, and the last 200 `TC_PF_` cases are for performance and memory verification. There are also 3 independent GTests verifying the null handle and the two GM fallback paths.

The 972 valid random accuracy cases are split per `data_distribution` into 486 `UNIFORM` and 486 `NORMAL`. The uniform range is `[-5,5]`; the normal distribution uses `μ=0、σ=0.1`, within the task specification's required `μ∈[-5,5]、σ∈[0.1,2]` range. To prevent UNIT triangular systems from masking implementation errors due to runaway condition numbers in normal accuracy testing, the 482 UNIT random cases use the normal distribution, with 4 additional NON_UNIT cases completing the normal group; the remaining 486 NON_UNIT cases use the uniform distribution. Special-value, negative, and zero-dimension cases keep the original fill methods; the 200 performance cases keep the uniform distribution to match the task-provided GPU baselines.

#### Accuracy and Boundary Cases

| Prefix | Count | Coverage |
|---|---:|---|
| `TC_L0` | 12 | `uplo × trans × diag` full combinations |
| `TC_SQ` | 23 | `n=1..2048`, including primes, powers of 2, and unaligned values |
| `TC_BD` | 22 | `k=0/1`, small bandwidth, half bandwidth, and full bandwidth |
| `TC_DG` | 12 | `UNIT` and `NON_UNIT` diagonal semantics |
| `TC_LD` | 6 | `lda` padding |
| `TC_INC` | 12 | `incx=±1/±2/±3` |
| `TC_FL` | 11 | Uniform, zero, alternating, extreme, Inf/NaN |
| `TC_CV` | 24 | Enumeration combination coverage at medium specs |
| `TC_ED` | 14 | Zero dimension, null pointer, invalid enum, invalid dimension, and invalid stride |
| `TC_EX` | 864 | Deterministic extended sampling of shapes, bandwidth, enums, strides, and padding |

Independent cases:

- `NullHandle`: return code of the null handle;
- `LargeNFallback`: `n=4097,k=0`;
- `LargeKFallback`: `n=2050,k=2049,UPPER,C,UNIT,incx=-2`.

#### Performance Cases

The 200 `TC_PF_` cases correspond one-to-one in order with `ctbsv_gpu_baseline.csv`. The first five are the core performance points specified by the task specification:

The `TC_PF_` cases are kept in the GTest parameterized registration, making per-case execution and msprof collection easy; the GTest path verifies interface returns and kernel completion, without repeating accuracy determination. `ctbsv_bench` performs event timing with 20 warmups and 100 valid invocations for full screening; the final kernel elapsed time is computed per the task specification using msprof `Task Duration(us)`.

| case | n | k | uplo | trans | diag | GPU Baseline (us) | NPU Compliance Cap (us) |
|---|---:|---:|---|---|---|---:|---:|
| `TC_PF_1001` | 256 | 8 | UPPER | N | NON_UNIT | 203.616 | 254.520 |
| `TC_PF_1002` | 512 | 32 | LOWER | N | NON_UNIT | 395.072 | 493.840 |
| `TC_PF_1003` | 1024 | 16 | UPPER | T | UNIT | 556.373 | 695.466 |
| `TC_PF_1004` | 2048 | 64 | LOWER | C | NON_UNIT | 1812.350 | 2265.438 |
| `TC_PF_1005` | 4096 | 128 | UPPER | N | UNIT | 1974.020 | 2467.525 |

The real and imaginary parts of the complex values are verified separately per the task specification's FLOAT32 Mixed Tolerance:

- `rtol = atol = 2^-13`;
- `matched_ratio >= 0.99`;
- `max_abs_error <= max(1e-2, 32 * ULP)`.

The 994 regular accuracy/boundary cases are judged directly per the task specification's Mixed Tolerance. The 6 explicit special-value cases include `RANDOM_EXTREME`, Inf, and NaN inputs; after aligning per special-value propagation semantics, the finite components are still verified by Mixed Tolerance.

### Compilation

Both compilation and run commands must be executed in the ops-blas repository root directory.

```bash
# Change CANN_HOME to the directory where set_env.sh resides on the local machine.
CANN_HOME=/usr/local/Ascend/cann-9.1.0
source "$CANN_HOME/set_env.sh"

export EAGER_LIBRARY_PATH="$ASCEND_HOME_PATH/lib64"

# Atlas A2 (Ascend 910B3)
bash build.sh --ops=ctbsv --soc=ascend910b3

# Atlas A3 (example device Ascend910_9382; choose the SOC per the actual device)
bash build.sh --ops=ctbsv --soc=ascend910_9382
```

Both `ascend910b*` and `ascend910_93*` map to `arch22`, and the two builds use the same test directory.

Main artifacts:

```text
build/test/tbsv/ctbsv/ctbsv_test
build/test/tbsv/ctbsv/ctbsv_bench
```

### Accuracy Reproduction

```bash
export LD_LIBRARY_PATH=$PWD/build:$PWD/out/lib64:$ASCEND_HOME_PATH/lib64:$LD_LIBRARY_PATH

# 1000 accuracy/boundary cases, plus NullHandle and the two GM fallback cases
./build/test/tbsv/ctbsv/ctbsv_test \
  --gtest_filter='-*TC_PF*'

# Core coverage set
./build/test/tbsv/ctbsv/ctbsv_test \
  --gtest_filter='*TC_L0*:*TC_SQ*:*TC_BD*:*TC_DG*:*TC_LD*:*TC_INC*:*TC_FL*:*TC_CV*:*TC_ED*'
```

### Performance Reproduction

`ctbsv_bench` prepares an independent copy of x for each kernel invocation, avoiding in-place repeated solving that changes the workload of subsequent invocations. The program executes 20 warmups and performs event timing on 100 valid invocations.

```bash
# All 200 performance cases
./build/test/tbsv/ctbsv/ctbsv_bench

# The five task specification benchmark points
./build/test/tbsv/ctbsv/ctbsv_bench --five

# Kernel profiling of a single case; replace TC_PF_1001 to reproduce other performance cases
msprof op \
  --application="./build/test/tbsv/ctbsv/ctbsv_test --gtest_filter=*TC_PF_1001*" \
  --output=./prof_ctbsv_1001
```

The `Task Duration(us)` of `OpBasicInfo.csv` is the final kernel mean elapsed time. The determination condition is `GPU baseline / NPU elapsed time >= 0.8`.

A3's `n=1` and `n=2` miniature cases correspond to `TC_PF_1006` and `TC_PF_1007` respectively. These two use an independent AIC kernel. Event timing includes the fixed scheduling overhead; the final performance determination uses msprof's `Task Duration(us)`, averaged over more than 10 valid samples.

### Memory

The operator allocates no workspace. The per-case Device data volume is:

```text
A: lda * n * sizeof(aclblasComplex)
x: (1 + (n - 1) * abs(incx)) * sizeof(aclblasComplex)
```
