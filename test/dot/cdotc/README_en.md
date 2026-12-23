# aclblasCdotc Test Description

## Test Environment

- Hardware: Ascend 950PR
- CANN: 9.1.0
- Architecture: arch35 / DAV_3510

## Test Cases

The test CSV contains 1000 functional and accuracy cases and 200 performance cases. The functional and accuracy cases cover basic functionality, sizes, positive/negative strides, special values, boundaries, invalid parameters, and extended scenarios; the test code additionally contains one null-handle check.

## Test Steps

Place the `blas/` and `test/` directories of this repository into the `cann/ops-blas` source tree at the same relative paths, and then execute:

```bash
source /path/to/CANN/set_env.sh
cd /path/to/ops-blas
bash build.sh --ops=cdotc --soc=ascend950
```

Set the runtime dynamic library path:

```bash
export LD_LIBRARY_PATH="$PWD/build:$PWD/out/lib64:$ASCEND_HOME_PATH/lib64:$ASCEND_HOME_PATH/x86_64-linux/lib64:${LD_LIBRARY_PATH:-}"
```

Execute the accuracy tests:

```bash
./build/test/dot/cdotc/cdotc_test --gtest_filter='*-*TC_PF*'
```

Execute the performance tests:

```bash
./build/test/dot/cdotc/cdotc_test --gtest_filter='*TC_PF*'
```

The real and imaginary parts of the accuracy results are compared separately against the CPU golden. The performance test samples 100 times with ACL Events after warm-up, with `avg_us` in the output being the mean elapsed time of a single invocation; the per-item determination criterion is that the NPU mean elapsed time is no greater than the corresponding GPU baseline elapsed time divided by 0.4.
