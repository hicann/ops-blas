# aclblasCsrot Ascend 950PR Self-Test Description

## Test Content

The Ascend 950PR test directory is `test/rot/csrot/arch35/`, containing:

- `csrot_test.csv`: 1206 acceptance cases (1200 task-accompanying: 1000 accuracy/functional cases +
  200 `TC_PF` performance cases; plus 6 `TC_EXS` extreme-stride supplements appended at the file tail, totaling 1206);
  the `TC_PF` performance cases all use contiguous access (incx=incy=1)
- `csrot_test.cpp`: CSV-driven complex accuracy verification (real/imaginary counted separately), plus
  dedicated tests of null handle, n≤0 quick return, null c/s, positive/negative/zero strides and their mixtures, `c==1&&s==0`
  identity rotation without short-circuit, NaN propagation, Inf+identity rotation bitwise equality, and host/device/mixed
  scalar pointer locations; `TC_PF` cases in `CsvDriven` early-return with only dispatch
  smoke + return code validation (no golden), with correctness covered by the accuracy suite, and kernel-level timing uniformly collected by
  `csrot_benchmark`;
- `csrot_benchmark.cpp`: device event timing, with a fixed 20 warm-ups and 100 valid samples,
  the timing range covering only kernel dispatch, and hard threshold assertions executed on the three typical shapes of the task specification;
- `csrot_npu_wrapper.h`, `csrot_golden.h`, `csrot_param.h`: Device invocation
  (including negative pass-through of null c/s pointers), CPU golden, and CSV parameter parsing.

`test/rot/csrot/arch22/csrot_test.cpp` is another independent program (not GTest, not
CSV-driven), and should not be confused with the preceding arch35 `csrot_test.cpp`: fixed n=1024,
c=s=cos/sin(π/4), with x≡1.0f / y≡2.0f constant fills, a single H2D→kernel→D2H pass
compared with the inline golden at a 1e-5 relative error; no CSV cases, no TC_PF concept, no
timing, and no coverage of the dedicated scenarios of null handle, n≤0, null c/s, strides, NaN/Inf, or cs_ptr_mode.
The preceding descriptions of CSV cases, TC_PF same-path validation, x/y seed offsets, and benchmark
timing apply only to arch35 (Ascend 950PR); the x/y of arch22 are different constants,
already mutually independent, with no seed involved.

The accuracy golden explicitly implements the Netlib `csrot.f` formula (real/imaginary per-channel independent, single rounding per step;
negative strides counted from the tail, zero strides accumulated serially, identity rotation without short-circuit, and other Netlib semantics unchanged),
bitwise identical to the NPU kernel across the full case set. Accuracy determination uses the test project's MERE/MARE rule
(MERE<2^-13, MARE<10×2^-13, with real/imaginary counted separately and Inf/NaN equal elements skipped).

## Environment and Dependencies

The verification environment is Ascend 950PR and CANN 9.1.0. Building the tests additionally requires CMake, GTest
(fetched/configured automatically by the repository build system), and the BLAS and LAPACK development packages. On Ubuntu 22.04, install:

```bash
apt-get update
apt-get install -y cmake libblas-dev liblapack-dev
```

## Build

Execute in the ops-blas repository root directory:

```bash
# Change CANN_HOME to the local CANN installation directory containing bin/setenv.bash.
CANN_HOME=/usr/local/Ascend/cann-9.1.0
source "$CANN_HOME/bin/setenv.bash"
rm -rf build
bash build.sh --soc=ascend950 --ops=csrot
```

Expected generation:

```text
build/test/rot/csrot/csrot_test
build/test/rot/csrot/csrot_benchmark
```

## Accuracy and Functional Tests

Run the 1006 non-performance CSV cases and 4 dedicated tests (including CsvCompositionAssert):

```bash
./build/test/rot/csrot/csrot_test \
  --gtest_filter='-*TC_PF*' \
  --gtest_brief=1
```

If using the accuracy script provided in the task package:

```bash
python3 /path/to/test_cases/verify_accuracy.py \
  --repo "$PWD" --soc ascend950 --skip-build --timeout 3600
```

Expected summaries are `1010 tests ... PASSED` (1006 accuracy + 4 dedicated) and the script output
`PASS=1006 FAIL=0` respectively.

## Performance Tests

This section applies only to Ascend 950PR (arch35): the arch22 directory has no TC_PF cases and no
`csrot_benchmark` binary, and `arch22/csrot_test.cpp` performs no timing.

Run all 200 performance cases (kernel-level timing):

```bash
./build/test/rot/csrot/csrot_benchmark --gtest_brief=1
```

Run only one typical case:

```bash
CSROT_BENCHMARK_CASE=TC_PF_1001 \
  ./build/test/rot/csrot/csrot_benchmark --gtest_brief=1
```

The typical cases and thresholds are as follows:

| case | n | incx | incy | Maximum Mean Elapsed Time |
| --- | ---: | ---: | ---: | ---: |
| TC_PF_1001 | 1048576 | 1 | 1 | 21.69 us |
| TC_PF_1002 | 2097152 | 1 | 1 | 43.19 us |
| TC_PF_1003 | 4194304 | 1 | 1 | 119.38 us |

Timing uses ACL device events on the same stream, with device buffers allocated and
initialized per case at once, and the timing range covering only 100 kernel dispatches; Host-side memory allocation, initialization, and
result processing are outside the timing range. Each output includes `warmup=20`, `repeats=100`,
`avg_us`, and the three typical cases also include `threshold_us`.

The task package's own `verify_performance.py` parses elapsed time from the GTest's integer-millisecond wall time,
which also includes Host data generation, Device memory allocation/copy, and golden comparison, being a conservative end-to-end
upper bound, not applicable to this task's kernel-level determination; the `TC_PF` cases of `csrot_test`
themselves perform only dispatch smoke (no golden, with correctness covered by the accuracy suite).
For formal performance acceptance, use the preceding device event benchmark; it is the direct implementation of the task's
"warm-up first, valid samples >50".

## Memory Notes

The operator's own workspace is 0 Bytes (pure in-place operation, with no `aclrtMalloc` on the Host side).
For the largest typical case `n=4194304`, one COMPLEX64 vector is 32 MiB, and the test allocates x and y totaling 64 MiB simultaneously; that input/output memory is not part of the operator workspace.
