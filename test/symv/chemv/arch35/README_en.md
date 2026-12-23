# aclblasChemv Test

The test runs through the public `aclblasChemv` interface, with the target platform being Ascend 950PR and CANN 9.1.0.
The CPU reference uses `cblas_chemv` of Netlib BLAS/CBLAS 3.10.0.

## Directory Structure

- `chemv_param.h`: CSV parameter parsing.
- `chemv_golden.h`: Reference library binding checks and CPU golden invocation.
- `chemv_compare.h`: Accuracy comparison of the real and imaginary parts.
- `arch35/chemv_npu_wrapper.h`: Device buffer management and NPU interface invocation.
- `arch35/chemv_test.cpp`: Parameterized tests, boundary checks, and random scalar tests.
- `arch35/chemv_test.csv`, `arch35/gpu_baseline.csv`: Test inputs and GPU performance baselines.
- `prepare_netlib.py`: Builds a fixed-version reference library from a local source archive.

## Build and Run

Prepare CANN, CMake, GNU C/C++/Fortran compilers, and dependencies required by the repository such as GTest.
Save the Netlib 3.10.0 source archive locally; the archive must match the SHA256 fixed in the script.
Run in the repository root directory, adjusting the environment script path to the actual installation location:

```bash
# Change CANN_HOME to the directory where set_env.sh resides on the local machine.
CANN_HOME=/usr/local/Ascend/cann-9.1.0
source "$CANN_HOME/set_env.sh"
export CHEMV_REF_DIR="$(pwd)/../chemv-netlib310"
python3 test/symv/chemv/prepare_netlib.py \
  --archive /path/to/lapack-3.10.0.tar.gz --work-dir "$CHEMV_REF_DIR"
export CHEMV_NETLIB_CONFIG="$CHEMV_REF_DIR/netlib-reference.cmake"
export LD_LIBRARY_PATH="$CHEMV_REF_DIR/build/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
bash build.sh --ops=chemv --soc=ascend950 --run
```

The reference library build script generates `netlib-reference.cmake` and `netlib-reference.json` in a separate directory.
`build.sh` passes `CHEMV_NETLIB_CONFIG` to CMake; the test verifies the actual sources of the CBLAS and Fortran symbols at startup.
An existing reference library build directory can directly reuse its configuration files.

## Coverage

The test covers the upper/lower triangles, conjugate mirroring, diagonal imaginary-part ignoring, lda padding, positive/negative strides, scalar degeneration, quick returns, and invalid parameters.
The unused triangle, padding, and diagonal imaginary parts are filled with NaN; stride holes are checked byte by byte.
The real and imaginary parts are compared separately on mixed tolerance, maximum absolute error, non-finite values, and the CSV-specified MERE/MARE metrics.
The random scalar tests use the uniform and normal distributions respectively.

To run test items separately, use GTest filters, for example:

```bash
build/test/symv/chemv/chemv_test --gtest_filter='*TC_EX_0001'
```

For interface and parameter constraints, see [the operator description](../../../../blas/symv/README_en.md#aclblaschemv); for the implementation, see [the design document](../../../../docs/en/develop/aclblasChemv_design.md).

## Full Self-Test and Memory Check

After building, you can run the following gates, which keep the original logs, GTest XML, and `summary.json` in the output directory:

```bash
python3 test/symv/chemv/run_self_test.py \
  --binary build/test/symv/chemv/chemv_test --device 0 --output chemv_self_test
```

`run_self_test.py` verifies the CSV header, the 1200 cases, the 1000/200 classification, name uniqueness, and the correspondence of GPU baseline parameters.
After running, it verifies that every CSV case and supplementary test actually completed, and summarizes the accuracy records of the real and imaginary parts into `precision.json`.
The CSV loader also enforces field, count, classification, and uniqueness checks during GTest registration, and errors out directly on load anomalies.

The memory check uses a separate build directory and adds `--cce-enable-sanitizer -g` to the kernel for mssanitizer use:

```bash
cmake -S . -B build-memcheck \
  -DASCEND_CANN_PACKAGE_PATH="$ASCEND_HOME_PATH" \
  -DSOC_VERSION=ascend950 -DBUILD_TEST=ON -DTEST_NAMES=chemv \
  -DCHEMV_NETLIB_CONFIG="$CHEMV_NETLIB_CONFIG" -DCHEMV_ENABLE_MEMCHECK=ON
cmake --build build-memcheck --target chemv_test
python3 test/symv/chemv/run_memcheck.py \
  --binary build-memcheck/test/symv/chemv/chemv_test --device 0 --output chemv_memcheck
```

`CHEMV_ENABLE_MEMCHECK` is off by default, and normal builds keep the original compilation options; check artifacts are only for mssanitizer, not for performance sampling.
`run_memcheck.py` requires the CANN environment to provide `mssanitizer`, using `--tool=memcheck --leak-check=yes` and the tool's default log level.
Parameter errors, quick returns, and successful computations are checked separately; successful cases cover the upper/lower triangles, tail blocks, lda padding, positive/negative strides, and scalar degeneration.
Each group of successful computations must have both a start record and a no-error end record of the Chemv kernel; tool warnings, missed detections, and leaks all fail the gate.

Both gates can also be executed through build targets, with the device number specified at configure time by `-DCHEMV_TEST_DEVICE=0`:

```bash
cmake --build build --target chemv_self_test
cmake --build build-memcheck --target chemv_memcheck
```
