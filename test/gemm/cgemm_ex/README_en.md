# aclblasCgemmEx Test Description

## Build and Run

Run the following commands in the ops-blas repository root directory.

```bash
# Change CANN_HOME to the directory containing set_env.sh on your machine.
CANN_HOME=/usr/local/Ascend/cann-9.1.0
source "$CANN_HOME/set_env.sh"
bash build.sh --soc=ascend950 --ops=cgemm_ex --run --device=0
```

Device number: `npu-smi` displays NPU 0; if `aclrtSetDevice(0)` fails, change to `--device=5`.

## Accuracy

```bash
./build/test/gemm/cgemm_ex/cgemm_ex_test --gtest_filter='-:*TC_PF*'
./build/test/gemm/cgemm_ex/cgemm_ex_test --gtest_filter='*TC_HX*'
```

## Self-Test Report (item-by-item tables)

Accuracy item by item: the `--gtest_filter='-:*TC_PF*'` log is parsed into `tc_acc_results.csv` (1019 rows).
Performance item by item: `docs/bench_tc_pf.cpp` in the delivery package performs aclrtEvent timing on the 200 entries of `gpu_baseline.csv`
(warmup 8 + 50 valid samples), outputting `tc_pf_results.csv`.
Summary xlsx: `docs/aclblasCgemmEx算子自验证报告.xlsx` in the delivery package (worksheets "Accuracy Details" and "Performance Details").

## Performance

The first 4 benchmarks of the task specification §3.3 (Avg time, us):

1. 1024 NN C_32: 415.95
2. 2048 NN C_32: 3243.65
3. 1024 TN C_32: 411.27
4. 2048 NN R_32: 851.86

Average over more than 50 valid samples after warm-up.
