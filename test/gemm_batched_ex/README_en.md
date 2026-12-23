# GemmBatchedEx Test

## Atlas A2/A3 (arch22)

The main test retains the upstream 2393 cases of `arch22/gemm_batched_ex_test.csv`, and keeps the supplementary CSVs of fixed scalars, random scalars, and special values. The eight `GemmBatchedExContractTest` dedicated supplements cover TT/TN strips of short K, padding, beta=0, in-stream Device scalar updates, long reductions, alpha=0/k=0, fixed workspace, and mixed batch precision path selection. The dedicated tests and the upstream CSV use independent GTest suites, with the case selection and counts of the original self-test script kept consistent.

### Build

Load the CANN 9.1.0 environment, and prepare ops-tensor, tensor_api, GTest, and Netlib BLAS 3.10.0 per the repository dependency instructions. Specify the Netlib header files and `libblas.so.3.10.0`:

```bash
source <cann>/set_env.sh
cmake -S . -B <build> -DBUILD_TEST=ON -DTEST_NAMES=gemm_batched_ex \
  -DSOC_VERSION=ascend910b3 -DCANN_3RD_LIB_PATH=<dependencies> \
  -DCMAKE_PREFIX_PATH=<cann>/aarch64-linux/lib64/cmake \
  -DREFBLAS_INCLUDE_DIR=<netlib-include> \
  -DREFBLAS_LIB="<netlib-lib>/libcblas.so.3.10.0;<netlib-lib>/libblas.so.3.10.0"
cmake --build <build> --target gemm_batched_ex_test -j8
```

### Accuracy

Use the mapped logical device of the running environment. A single-card container uses `BLAS_DEVICE_ID=0`. Enter the directory of the test program, confirming that the CSV can be read.

```bash
export BLAS_DEVICE_ID=0
GEMM_PHASE=precision ./gemm_batched_ex_test --gtest_output=xml:<accuracy.xml>
```

For the full accuracy and memory check of the upstream CSV, see the [arch22 test description](arch22/README_en.md). The eight dedicated tests can be executed separately with `--gtest_filter=GemmBatchedExContractTest.*`.

The golden uses Netlib 3.10.0 `cblas_sgemm`, checking the full matrices batch by batch. FLOAT32 uses atol=rtol=2^-13, matched_ratio≥0.99, and max_abs_error≤max(0.01,32ULP). Non-finite values are judged separately per the task specification; scaling paths are compared bitwise. The padding of C must remain unchanged.

### Performance

After setting `GEMM_PHASE=profile`, each `TC_PF_*` case invokes `aclblasGemmBatchedEx` only once, confirming that SUCCESS is returned and synchronizing the stream. Collect with the warm-up parameters of `msprof op`; `GEMM_PHASE=performance` retains the original extended timing mode.

The process uses the mapped logical device 0. `msopprof` is an independent entry of `msprof op`. The following command collects one valid sample of one case:

```bash
source <cann-9.1.0>/set_env.sh
export BLAS_DEVICE_ID=0
export GEMM_PHASE=profile
msopprof --warm-up=5 --launch-count=5000 --aic-metrics=BasicInfo --output=<sample>/profile \
  <binary> --gtest_filter='*/TC_PF_1064' --gtest_output=xml:<sample>/gtest.xml
```

Per the task specification §3.3, collect each case 10 times consecutively, using an independent output directory each time. The 5 warm-ups are not counted as samples. Each sample accumulates the `Task Duration(us)` of all kernels of that API invocation, covering input organization, matrix multiplication, and write-back; the MIX root task does not double-count AIC/AIV subtasks. The arithmetic mean of the 10 valid samples yields the Avg time (us).

`--launch-count` is the upper limit of the collected kernel count, not the API invocation count or sample count. After collection, check the complete launch sequence and the valid record count. Place the output directory outside the source repository, saving the command, logs, GTest XML, and raw CSV. Abnormal samples record the reason; no acceptance determination is made when there are fewer than 10 valid samples.

Verify the 200 performance cases one by one with the same method. Compared with the attachment `gpu_baseline.csv`, the Avg time must be no higher than 1.25 times the GPU elapsed time. Golden accuracy is verified by the independent tests of the preceding section.
