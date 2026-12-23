# aclblasCswap Ascend 950PR Self-Test Description

## Test Content

The Ascend 950PR test directory is `test/swap/cswap/arch35/`, including:

- `cswap_test.csv`: 1200 task-supplied cases, of which 1000 are accuracy/functional cases and
  200 are `TC_PF` performance cases;
- `cswap_test.cpp`: CSV-driven bit-exact verification, plus dedicated tests for quick return, null handle,
  NaN/Inf/signed zero bit patterns, mixed positive/negative strides, stride holes, and aligned offsets;
- `cswap_benchmark.cpp`: device event timing, with a fixed 20 warmups and 100 valid samples,
  and hard threshold assertions on the three typical shapes of the task specification;
- `cswap_npu_wrapper.h`, `cswap_golden.h`, `cswap_param.h`: Device invocation,
  Netlib CBLAS golden, and CSV parameter parsing.

The accuracy test compares the complete physical allocations of x and y, so the real/imaginary parts participating in the swap, the stride holes,
and the aligned prefixes must all be bit-by-bit identical.

## Environment and Dependencies

The verification environment is Ascend 950PR and CANN 9.1.0. Building the tests also requires CMake, GTest
(automatically fetched/configured by the repository build system), and BLAS and LAPACK development packages. On Ubuntu 22.04, you can
install:

```bash
apt-get update
apt-get install -y cmake libblas-dev liblapack-dev
```

## Compilation

Run in the ops-blas repository root directory:

```bash
source /usr/local/Ascend/cann/set_env.sh
rm -rf build
bash build.sh --soc=ascend950 --ops=cswap
```

Expected output:

```text
build/test/swap/cswap/cswap_test
build/test/swap/cswap/cswap_benchmark
```

## Accuracy and Functional Tests

Run the 1000 non-performance CSV cases and 4 dedicated tests:

```bash
./build/test/swap/cswap/cswap_test \
  --gtest_filter='-*TC_PF*' \
  --gtest_brief=1
```

If using the accuracy script provided in the task package:

```bash
python3 /path/to/test_cases/verify_accuracy.py \
  --repo "$PWD" --soc ascend950 --skip-build --timeout 3600
```

The expected summaries are `1004 tests ... PASSED` and the script output
`PASS=1000 FAIL=0` respectively.

## Performance Tests

Run all 200 performance cases:

```bash
./build/test/swap/cswap/cswap_benchmark --gtest_brief=1
```

Run only one typical case:

```bash
CSWAP_BENCHMARK_CASE=TC_PF_1001 \
  ./build/test/swap/cswap/cswap_benchmark --gtest_brief=1
```

The typical cases and thresholds are as follows:

| case | n | incx | incy | Maximum Average Elapsed Time |
| --- | ---: | ---: | ---: | ---: |
| TC_PF_1001 | 1048576 | 1 | 1 | 23.11 us |
| TC_PF_1002 | 2097152 | 1 | 1 | 63.82 us |
| TC_PF_1003 | 4194304 | 1 | 1 | 166.11 us |

Timing uses ACL device events on the same stream and covers only the 100 kernel dispatches; Host-side
memory allocation, initialization, and result processing are outside the timing interval. Each output includes `warmup=20`,
`repeats=100`, and `avg_us`, and the three typical cases also include `threshold_us`.

The task package's own `verify_performance.py` parses elapsed time from GTest's integer-millisecond wall time,
which also includes Host preparation, Device memory allocation/copy, golden, and comparison, and is not suitable for the
microsecond-level kernel thresholds of this task. For formal performance acceptance, use the device event benchmark above;
it is a direct implementation of the task specification's "warmup first, then >50 valid samples".

## Memory Notes

The operator's own workspace is 0 Byte. For the largest typical case `n=4194304`, one
COMPLEX64 vector is 32 MiB, and the test allocates x and y for a total of 64 MiB; this input/output memory
does not belong to the operator workspace.
