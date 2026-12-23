# ctrsv tests

The `arch22` test is a CSV-driven GTest for `aclblasCtrsv` on Atlas 800I
A2/A3 (910B3/910B4). The supplied `arch22/ctrsv_test.csv` contains the
accuracy and `TC_PF` performance cases from the task package.

Additional `arch22` sources are collected by the shared `ctrsv_test*.cpp`
pattern: `ctrsv_test_scalar.cpp` covers scalar arithmetic and
`ctrsv_test_boundaries.cpp` covers diagonal range and dispatch boundaries,
including padded leading dimensions, negative strides, and untouched vector
gaps. Their direct GTests are included in the accuracy command below.

Build the operator and test with:

```bash
bash build.sh --soc=ascend910b3 --ops=ctrsv
```

Run accuracy cases (excluding performance cases) with:

```bash
ASCEND_DEVICE_ID=0 build/test/trsv/ctrsv/ctrsv_test --gtest_filter='*-*TC_PF*'
```

Run performance cases with the normal warmup/sample configuration used by
the task test scripts:

```bash
ASCEND_DEVICE_ID=0 build/test/trsv/ctrsv/ctrsv_test --gtest_filter='*TC_PF*'
```

## Netlib Correctness Reference

The complex reference calls Netlib BLAS `ctrsv_` directly. It does not use a
handwritten triangular solve or the OpenBLAS implementation. Configure
`CTRSV_NETLIB_LIBRARY` to an absolute path to the Netlib shared library. The
adapter uses the GNU Fortran LP64 ABI (32-bit integers and trailing `size_t`
character lengths), and rejects libraries exporting `openblas_get_config`.
The first numerical correctness case prints the resolved library path.

For the local Release/O2 build on 910B:

```bash
# Set CANN_HOME to the directory containing set_env.sh.
CANN_HOME=/usr/local/Ascend/cann-9.1.0-beta.3
source "$CANN_HOME/set_env.sh"
export EAGER_LIBRARY_PATH="$ASCEND_HOME_PATH/aarch64-linux/lib64"
cmake -S . -B build-o2 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_ASC_FLAGS_RELEASE='-O2 -DNDEBUG' \
  -DCTRSV_NETLIB_LIBRARY=/lib64/libblas.so.3.12.0
cmake --build build-o2 --target ctrsv_test -j8
CTRSV_TEST_CSV="$PWD/test/trsv/ctrsv/arch22/ctrsv_test.csv" \
  ASCEND_DEVICE_ID=0 build-o2/test/trsv/ctrsv/ctrsv_test \
  --gtest_filter='Trsv/CtrsvArch22Test.CsvDriven/*-*TC_PF_*' \
  --gtest_output=xml:accuracy_netlib.xml
```

`CTRSV_TEST_CSV` overrides the CSV input without modifying the repository's
local cases. This command uses the corrected Arch22 working CSV bundled in the
repository; do not substitute the untouched task CSV whose `TC_ED_095` row is
described below. The filter selects only CSV correctness cases, excluding both
performance cases and additional direct GTests. Invalid-argument cases check
the ACLBLAS return code against the CSV; valid numerical cases call Netlib
and retain the existing MERE/MARE thresholds and nonfinite-value checks.

---

# Ascend 950PR Functionality and Accuracy ST

Uses Ascend 950PR, CANN 9.1.0, the repository GTest/CSV framework, and Netlib BLAS `ctrsv_`.
This task designates the Netlib Golden; it cannot be replaced with OpenBLAS. The following is an Ubuntu x86_64 example;
other systems must adjust paths and verify the actual library implementation.

## Build and Run

Run in Bash from the repository root directory, stopping immediately when any step fails:

```bash
set -e -o pipefail
# Set CANN_HOME to the directory containing set_env.sh.
CANN_HOME=/usr/local/Ascend/cann-9.1.0
source "$CANN_HOME/set_env.sh"
export EAGER_LIBRARY_PATH="$ASCEND_HOME_PATH/x86_64-linux/lib64"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DREFBLAS_LIB=/usr/lib/x86_64-linux-gnu/blas/libblas.so.3 \
  -DCTRSV_NETLIB_LIBRARY=/usr/lib/x86_64-linux-gnu/blas/libblas.so.3 \
  -DREFBLAS_INCLUDE_DIR=/usr/include/x86_64-linux-gnu \
  -DSOC_VERSION=ascend950 -DBUILD_TEST=ON -DTEST_NAMES=ctrsv \
  -DTEST_DEVICE_ID=0
cmake --build build --target ctrsv_test -j6
export LD_LIBRARY_PATH="$PWD/build:/usr/lib/x86_64-linux-gnu/blas:$LD_LIBRARY_PATH"
readlink -f /usr/lib/x86_64-linux-gnu/blas/libblas.so.3
ldd build/test/trsv/ctrsv/ctrsv_test
export BLAS_DEVICE_ID=0
unset BLAS_TEST_CASES GTEST_FILTER
mkdir -p results/ctrsv
./build/test/trsv/ctrsv/ctrsv_test 2>&1 | tee results/ctrsv/st.log
```

Before running, verify that libblas's actual path is indeed Netlib. `CTRSV_NETLIB_LIBRARY` explicitly specifies the Golden,
without using shorthand steps that might automatically select OpenBLAS. `BLAS_DEVICE_ID` takes precedence over the compile-time
`TEST_DEVICE_ID`, consistent with the repository's `build.sh --device` and multi-card sharding; choose an idle device.
The test inherits the common `BlasTest` and does not maintain separate ACL initialization/destruction logic.

## Files and Coverage

- `ctrsv_param.h`: CSV parameter parsing.
- `ctrsv_golden.h`, `ctrsv_cases.h`, `ctrsv_test_helpers.h`: CPU Golden, input generation, and accuracy statistics.
- `arch35/ctrsv_npu_wrapper.h`: Device invocation, RAII buffers, and synchronized readback.
- `arch35/ctrsv_test.cpp`, `arch35/ctrsv_test.csv`: GTest and official case parameters.

The CSV keeps the task-provided 1000 functional cases and 200 performance shapes. The formal ST verifies accuracy on these inputs,
and does not use shared-machine elapsed times to judge functional tests in CI. The complete performance timing and statistics scripts are kept separately in the acceptance materials.

The 1176 random inputs are supplemented with normal-distribution tests of the same parameters, paired one-to-one with the uniform-distribution inputs.
Normal real/imaginary parts are sampled separately, with means in [-5,5] and standard deviations in [0.1,2].
NON_UNIT diagonals get the task specification's sign-preserving `max(5,n)` offset; off-diagonal elements are not scaled and input ranges are not narrowed.
UNIT diagonals and the unreferenced triangle are filled with NaN. The NPU and Netlib use the same inputs.

Additional coverage includes order 4097, restricted workspaces, null handles, zero-size parameters, and valid offset pointers.
It checks A read-only, x stride gaps, and buffer guard values, and covers complex-division intermediate product underflow and component exponent gaps.
Direct parameter validation and CSV cases are registered uniformly under the `Ctrsv/` prefix;
`BLAS_TEST_CASES=ctrsv:ALL ./build/test/blas_all_test` includes these checks.
Claiming full self-verification passed after running only the CI smoke subset is not allowed.

### Official CSV Erratum

The original `TC_ED_095` is described as `lda0_n1`, but its lda is actually 1, expecting INVALID_VALUE.
This conflicts with `lda >= max(1,n)`. The working copy only changes that row's lda to 0, keeping the description and expectation;
the task download original stays unchanged, and a valid n=1/lda=1 is not artificially judged as wrong.

## Determination Standards

The real and imaginary parts each require matched_ratio >= 0.99, with per-element tolerance
`2^-16 + 2^-10 * abs(golden)` and an error cap of `max(1e-2,32*ULP(golden))`.
NaN matches only when both sides are NaN; Inf signs must be consistent; finite/non-finite mismatch fails.
Abnormal parameters check return codes. Non-zero GTest exit, failures, or incomplete runs cannot be regarded as passing.

The acceptance independent performance test must still run all 200 items: 10 warmups, 51 valid samples,
measuring the whole operator invocation with an ACL event after restoring the inputs each time, and taking the mean. Each item requires GPU/NPU > 0.4,
with the first five also satisfying the 146.33, 272.53, 526.22, 1177.84, and 1030.61 μs caps.
The official GPU baselines are not rewritten, and accuracy is checked both before and after sampling. GTest wall-clock and profiler elapsed times do not substitute for acceptance timing.
