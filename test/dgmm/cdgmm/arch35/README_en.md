# aclblasCdgmm arch35 Test

The target environment is Ascend 950PR and CANN 9.1.0. All commands below are run from the ops-blas repository root directory.

## Build and Accuracy

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
bash build.sh --soc=ascend950 --ops=cdgmm
export LD_LIBRARY_PATH="$PWD/build:${LD_LIBRARY_PATH:-}"
BLAS_DEVICE_ID=0 ./build/test/dgmm/cdgmm/cdgmm_test \
    --gtest_filter='-*TC_PF*' \
    --gtest_output=json:./accuracy.json
```

The CSV is in the same directory as `cdgmm_test.cpp`, located by `__FILE__`. 1000 accuracy + 200 performance cases keep the task attachment list unchanged. Missing required CSV columns, null values, illegal numbers, and duplicate names report errors immediately; mode parses both the LEFT/RIGHT text and illegal enumeration values.

The golden is the task-attachment-provided `cdgmm_golden.h`, with the function `aclblasCdgmm_cpu`, adopting column-major order, float64 intermediate results, LEFT/RIGHT, and positive/negative strides. The reference computation logic follows the task attachment, with the layout following the repository conventions.

The real and imaginary parts each adopt the task-required `atol=rtol=2^-13`, with a match rate >=0.99, and check the `max(1e-2,32*ULP)` hard error bound. All non-finite values are checked item by item per the task rules. The two old MERE/MARE columns of the CSV are read explicitly, with the actual determination using the preceding task standards.

Distribution: A and x select independent uniform or normal fills; the real and imaginary parts use seed and seed+1000 respectively. The normal has μ∈[-5,5] and σ∈[0.1,2], with samples truncated to [-5,5], retaining the attachment definition, which differs from the N(0,1) truncated distribution. Complex buffers are generated directly, avoiding extra whole-matrix real/imaginary temporary arrays.

The test checks all logical elements, output padding sentinels, input A/x read-only, and determinism. In-place scenarios cover both modes with incx=1,2,-1,-2, restoring the original inputs before rerunning.

## Functional Verification of Performance Shapes

```bash
BLAS_DEVICE_ID=0 CDGMM_VERIFY_PERF=1 ./build/test/dgmm/cdgmm/cdgmm_test \
    --gtest_filter='*TC_PF*' \
    --gtest_output=json:./performance_shapes.json
```

This phase checks the outputs and protected regions of the 200 original performance shapes and 2 supplementary scenarios.

## Formal Performance Collection

Each TC_PF launches the kernel 10 times in the application, checking API success and synchronizing each time; `msprof op` performs 5 warm-ups on the captured launches. `--launch-count=10` is the upper limit of the capture count, not turning one application launch into 10 independent samples. Collect each case separately, requiring at least 10 valid Task Duration records to be exported:

```bash
unset CDGMM_VERIFY_PERF
BLAS_DEVICE_ID=0 msprof op \
    --warm-up=5 \
    --launch-count=10 \
    --kernel-name=cdgmm_aiv_kernel \
    --aic-metrics=BasicInfo \
    --output=./prof_cdgmm \
    ./build/test/dgmm/cdgmm/cdgmm_test \
    '--gtest_filter=*CsvDriven/TC_PF_1001'
```

The actual case names are in the CSV or `--gtest_list_tests`. Read the `Task Duration(us)` of `OpBasicInfo*.csv`, computing NPU_us by the arithmetic mean of the valid samples per case. The attachment baseline is `gpu_baseline.csv` in this directory; first convert gpu_ms to us, and then compute H100_us/NPU_us. The per-case ratio of the 200 original performance cases should be ≥0.4, with the arithmetic mean ≥0.5.

There are also two manual performance scenarios, `TC_PF_EXTRA_LEFT` / `TC_PF_EXTRA_RIGHT`, covering incx>1 and different leading dimension padding; these two cases require H100 measured data of the same parameters to compute the ratio.
