# aclblasChpmv Test

`chpmv_test` selects the arch22 (A2/A3) or arch35 (950) test source by SOC, using the repository CSV/GTest framework.

## arch22 Environment and Build

The A2/A3 task requires CANN 9.1.0 and Netlib BLAS/CBLAS 3.10.0, and the self-verification device is Ascend 910B3. The following commands are executed in the repository root directory, with paths replaced by the actual installation paths:

```bash
source /path/to/cann/set_env.sh
export LD_LIBRARY_PATH=/path/to/netlib/lib:${LD_LIBRARY_PATH}
export BLAS_DEVICE_ID=0

cmake -S . -B build -DSOC_VERSION=ascend910b3 \
  -DBUILD_TEST=ON -DTEST_NAMES=chpmv -DCMAKE_BUILD_TYPE=Release \
  -DREFBLAS_INCLUDE_DIR=/path/to/netlib/include \
  -DREFBLAS_LIB=/path/to/netlib/lib/libcblas.so.3.10.0 \
  -DREFLAPACK_LIB=/path/to/netlib/lib/liblapack.so.3.10.0
cmake --build build --target chpmv_test -j2
export LD_LIBRARY_PATH="$PWD/build:${LD_LIBRARY_PATH}"
```

## Accuracy Verification

`arch22/chpmv_test.csv` contains the 1200 cases of the formal task (1000 accuracy cases and 200 performance cases), plus 2 supplementary stride=8 boundary accuracy cases. Inputs support the uniform distribution `RANDOM_NORM_5_5` ([-5,5]), the normal distribution `RANDOM_GAUSS_0_1` (N(0,1)), and the task-specified special values. `RANDOM_DIAG_IMAG` keeps nonzero diagonal imaginary parts to verify that the Hermitian diagonal takes only the real part.

```bash
./build/test/spmv/chpmv/chpmv_test \
  --gtest_filter='Chpmv/ChpmvTest.CsvDriven/*-*TC_PF*' \
  --gtest_output=xml:accuracy.xml > accuracy.log 2>&1
```

The golden directly calls the FP32 complex result of Netlib `cblas_chpmv(CblasColMajor, ...)`. The real and imaginary parts of the complete output each undergo mixed tolerance comparison: rtol=atol=2^-13, matched ratio at least 0.99, and absolute error limited to `max(1e-2,32*ULP)`. Invalid parameter cases check the task-specified return codes.

`TC_ST_1201` (UPPER, n=128, incx=8, incy=1) and `TC_ST_1202` (LOWER, n=129, incx=-8, incy=-3) cover the `CHPMV_SHORT_X_MAX_STRIDE` boundary and tail blocks. Both cases use nonzero complex alpha/beta, compare the real and imaginary parts of the golden after invoking the operator once, and check the inputs, guard zones, and y stride gaps. They can be run separately:

```bash
./build/test/spmv/chpmv/chpmv_test \
  --gtest_filter='Chpmv/ChpmvTest.CsvDriven/TC_ST_1201:Chpmv/ChpmvTest.CsvDriven/TC_ST_1202'
```

The following targeted tests cover the validation order of Device scalars and structural parameters:

```bash
./build/test/spmv/chpmv/chpmv_test \
  --gtest_filter='ChpmvTest.ValidationOrder:ChpmvTest.DeviceScalarsFollowStream'
```

The Device scalar test includes updating the scalar first and then invoking the operator on the same stream, covering Host/Device mixed locations, scaling, and direct return.

`PackedBoundaryAndNegativeStride` and `DeviceScalarsFollowStream` include n=31/32/33, covering the size boundaries of the GM scalar fallback.
The GM scalar matrix read is used only for n<=31; larger sizes use the blocked DMA vector path when the complete x cache cannot fit into UB.
That path transfers x by 64 complex elements and supports positive and negative strides; when the stride exceeds the 32-bit interval range of DMA, valid elements are transferred separately within a single x block only.
Device alpha=0 also keeps the original size scheduling, avoiding large matrices falling back to the scalar fallback.

## Performance Verification

Each `TC_PF` case warms up 5 times and then executes 10 times. The `[PERF]` line of GTest is the mean aclrtEvent elapsed time, only for quickly viewing the invocation elapsed time.

Formal acceptance uses the kernel `Task Duration(us)` of `msprof op`:

Each group collects 50 cases, ensuring that the number of sampling directories of the same kernel does not exceed the tool's single-parse range:

```bash
python3 - <<'PY'
import csv
import subprocess

with open('test/spmv/chpmv/arch22/chpmv_test.csv') as f:
    cases = [r['case_name'] for r in csv.DictReader(f) if r['case_name'].startswith('TC_PF_')]
for start in range(0, len(cases), 50):
    batch = cases[start:start + 50]
    test_filter = ':'.join('*' + name for name in batch)
    app = './build/test/spmv/chpmv/chpmv_test --gtest_filter=' + test_filter
    subprocess.run(['msprof', 'op', '--replay-mode=application', '--application=' + app,
                    '--aic-metrics=BasicInfo', '--warm-up=0',
                    '--launch-count=' + str(len(batch) * 15),
                    '--output=./prof_chpmv_' + str(start // 50)], check=True)
PY
```

The application mode collects in the original invocation order of GTest. The case code is responsible for 5 warmups and 10 samples, and the tool's extra warmup is set to 0. For each case, the first 5 kernels are excluded and the mean of 10 invocations is computed, compared with the `gpu_ms` of the formal `gpu_baseline.csv`: `NPU_us <= gpu_ms*1000/0.8`. Keep the sampling and mean elapsed time of each case, and use kernel time in the report.

## Other Architectures

For the 950 self-verification steps, see [the operator README](../../../blas/spmv/README_en.md#aclblaschpmv); the fixed lists of `run_self_test.py` and `run_memcheck.py` target arch35.
