# aclblasChemv Test Description (Atlas A2 / A3)

This directory contains the GTest test project and CSV case set of the single-precision complex Hermitian matrix-vector multiplication operator `aclblasChemv` on the Atlas A2 / A3 (`arch22`) platform.

## Directory Structure

```text
test/symv/chemv/
├── CMakeLists.txt                     # Test build registration (arch22 / arch35 register GTest)
├── README.md                          # This test description document
├── chemv_param.h                      # CSV parameter parsing structures
├── chemv_check.h                      # FLOAT32 mixed tolerance and Inf/NaN equivalence checker
└── arch22/
    ├── chemv_npu_wrapper.h            # Device buffers and scalar wrapper with front/back sentinels
    ├── chemv_test.cpp                 # GTest main test program (accuracy + performance + boundary unit tests)
    ├── chemv_test.csv                 # 1200 cases shipped with the package (1000 accuracy + 200 performance TC_PF_*)
    ├── chemv_gauss_supplement.csv     # 200 supplementary GAUSS_NORM_5_2 normal-distribution accuracy cases (TC_GS_*)
    └── gpu_baseline.csv               # NVIDIA A100 measured performance benchmark data (200 items)
```

## Environment Preparation

1. Load the CANN 9.1.0 environment variables:

   ```bash
   source /home/developer/Ascend/cann/set_env.sh
   ```

2. Ensure that Netlib CBLAS/LAPACK (`libblas-dev`, `liblapack-dev`) and GoogleTest (`libgtest-dev`) are installed in the system.

## Compilation Method

Run in the `ops-blas` repository root directory:

```bash
# Atlas A2 series (such as Atlas 800T A2 / Ascend 910B3)
bash build.sh --soc=ascend910b --ops=chemv

# Atlas A3 series
bash build.sh --soc=ascend910_93 --ops=chemv
```

The compilation artifacts are located in `./build/test/symv/chemv/chemv_test`.

## Running Accuracy Tests

1. Directly execute all non-performance cases (including the 1000 accuracy cases of `chemv_test.csv`, the 200 `TC_GS_*` normal-distribution supplementary cases, and 4 dedicated unit tests):

   ```bash
   ./build/test/symv/chemv/chemv_test --gtest_filter=-*TC_PF*
   ```

2. Or verify with the acceptance script shipped with the task package:

   ```bash
   python3 verify_accuracy.py --repo /path/to/ops-blas --soc ascend910b --skip-build
   ```

## Running Performance Tests

1. Use the performance acceptance script shipped with the package (collecting the mean `aclrtEvent` elapsed time of consecutive dispatches after 5 warmups and comparing with `gpu_baseline.csv` at `>= 0.8x`):

   ```bash
   python3 verify_performance.py --repo /path/to/ops-blas --soc ascend910b --skip-build
   ```

2. Use `msprof op` to collect the exact single-operator `Task Duration(us)` (when `CHEMV_MSPROF_PURE=1` is set, the pre-check kernel is skipped, strictly performing 5 warmups + 10 valid samples):

   ```bash
   CHEMV_MSPROF_PURE=1 msprof op \
     --application="./build/test/symv/chemv/chemv_test --gtest_filter=*TC_PF_1001*" \
     --output=./prof_chemv
   ```

   After collection, skip the first 5 warmup records in `./prof_chemv/OPPROF_*/OpBasicInfo.csv` and take the arithmetic mean of the `Task Duration(us)` of the remaining 10 valid samples.
