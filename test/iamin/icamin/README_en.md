# aclblasIcamin Self-Verification

## A2/A3 Build and Accuracy

Execute at the ops-blas repository root directory, first loading the target machine's CANN 9.1.0 environment.

```bash
source /usr/local/Ascend/cann-9.1.0/set_env.sh
bash build.sh --ops=icamin --soc=ascend910b3
export BLAS_DEVICE_ID=0 ASCEND_DEVICE_ID=0 OPENBLAS_NUM_THREADS=1
export LD_LIBRARY_PATH="$PWD/build:$LD_LIBRARY_PATH"
./build/test/iamin/icamin/icamin_test --gtest_output=xml:accuracy.xml
```

The A3 build uses the corresponding `ascend910_93` SOC model. The test depends on the GTest and CBLAS development packages; when the OpenBLAS header files are in a non-default directory, specify the directory through `CMAKE_INCLUDE_PATH`.

`arch22/icamin_test.csv` contains the 1200 cases provided by the task, `arch22/icamin_test_contract.csv` supplements 924 cases, plus 2 independent GTests. The supplementary cases cover normal distributions, unaligned addresses, strides, identical magnitudes, Inf/NaN, quick return, parameter errors, and span boundaries. The input mode, seed, and parameters of each case are written in the CSV.

The golden uses the shared `icamin_golden.h` CPU reference loop. FP32 computes `abs(real)+abs(imag)`, updating the index only on strictly less than; the result is a 1-based INT32, compared exactly with `EXPECT_EQ`. When the first element is NaN, the result is 1, and other NaNs do not update the index. Negative cases are determined per the expected status codes.

## A2 Performance

The performance cases are `TC_PF_1001` to `TC_PF_1200`, with the GPU baselines in `arch22/gpu_baseline.csv`. Each GTest invokes the API only once, with warm-up completed by `msprof op`.

```bash
for round in $(seq 1 10); do
    mkdir -p "perf/round-$round"
    GTEST_FILTER='*/TC_PF_*' msprof op \
        --warm-up=5 --launch-count=400 --aic-metrics=BasicInfo \
        --output="perf/round-$round" \
        ./build/test/iamin/icamin/icamin_test \
        > "perf/round-$round/msprof.log" 2>&1
done
```

Read the `Task Duration(us)` from each round's `OpBasicInfo_*.csv`. Associate cases by the GTest and kernel instance order; the two-phase path sums the elapsed times of `icamin_arch22_vector_kernel` and `icamin_arch22_finish_kernel` as one valid sample. The arithmetic mean of 10 valid samples per case is taken, with the tool's 5 warm-ups not counted as samples. `--launch-count=400` covers the whole round of kernel collection, with the 10 samples coming from the 10 outer rounds.

The GPU baselines are converted from milliseconds to microseconds. Passing requires the mean elapsed time to be no higher than 1.25 times the GPU baseline. The task specification's memory requirement is not involved.

## A2/A3 Vector API Constraints

- `Compare` writes each comparison result as 1 bit; `LocalTensor<uint8_t>` is a byte view carrying these bits. The mask is allocated by `ceil(count / 256) * 32` bytes, with the host UB budget consistent with the kernel. The aligned tail bytes of the mask are cleared before use.
- `Brcb(..., 1, {1, 8})` broadcasts 8 floats into 8 32-byte blocks respectively, writing 64 floats in total. The first-n-element interface of A2/A3's `Compare` executes per 256 bytes, retaining a comparison length of 64 floats; the subsequent `Select` uses the first 8 bits.
- The first-n-element interface of A2/A3's `ReduceMin` supports inputs of less than one repeat and tail blocks. The reduction passes in `valid`, so that the +Inf padding does not participate in index selection; identical minima keep the smallest index.
- The complete vector read range of the Gather offset views is reserved and initialized, with the host and kernel sharing the `ICAMIN_METADATA_FLOATS` capacity. The kernel references the launch parameters, avoiding an extra private tiling copy.
- The 36 cases of `TC_REDUCTION_*` cover n=2/8/63/65, three memory access layouts, cross-core tail blocks, two-tile merging, all Inf/NaN, and last-element minima. Each case is compared exactly with the CPU Golden, and the output before/after sentinels are checked.

## This Review's Verification

Ascend910B3, CANN 9.2.1. The current implementation's 36 `TC_REDUCTION_*` dedicated cases are exactly consistent with the CPU Golden, passing both regular execution and `mssanitizer --tool=initcheck`, with initcheck having no error/warning. The external records are `no-reset-accuracy.xml`, `no-reset-initcheck.xml`, and `no-reset-initcheck-report.log`.

The current implementation's complete 2126-item regression stopped at the device initialization phase, not counted as passing; the memcheck warning of FFTS_BASE_ADDR has not yet been closed.
