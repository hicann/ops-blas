# aclblasCher2 Self-Test

Adapted for Ascend 950PR and CANN 9.1.0. The source is located in `blas/syr2/arch35/cher2_*`,
and the public interface is in `include/cann_ops_blas.h`. The test directly calls the handle/stream API,
and the golden uses only `cblas_cher2(CblasColMajor, ...)` of the official Netlib BLAS 3.10.0.

## Cases

`arch35/cher2_test.csv` and `gpu_baseline.csv` keep the original content provided by the task.
The C++ loader and the Python summary each verify that the CSV has exactly 1200 rows: 1000 non-`TC_PF_` accuracy cases and
200 performance cases, with non-empty, duplicate-free names. Python additionally rejects rows with missing/extra fields,
and firmly verifies the 2233 expanded test names; dropping rows or shrinking the execution set in the CSV fails directly.
The fault-injection check of the verification scripts can be run with
`python3 -m unittest discover -s test/syr2/cher2 -p test_validation.py`, without device dependency.

| Set | Count | Run Method |
| --- | ---: | --- |
| Original accuracy | 1000 | Non-TC_PF rows in the CSV |
| Original performance and their numerical checks | 200 | TC_PF_1001~TC_PF_1200 |
| Normal-distribution supplement | 1000 | `_NORMAL` variants added per case to the original accuracy cases |
| Random complex alpha | 32 | TC_DIST_0~31, 16 each of uniform/normal |
| Null handle | 1 | Cher2Test.NullHandle |

The original acceptance GTest had 2233 items in total. The original group with random x/y/A is uniform [-5,5], and the paired group is normal
(real/imaginary sampled independently, mean [-5,5], standard deviation [0.1,2]). Special fill patterns and alpha boundary values
keep their original definitions. TC_DIST completes the 50%/50% uniform/normal random coverage of alpha, with fixed seeds.
There is no need to rerun gen_csv.py; that script is kept only for regenerating the original CSV.

Accuracy compares only the selected triangle, with the real and imaginary parts each outputting `[ACCURACY]` records:

- atol=rtol=2^-13, finite values with matched ratio >=0.99, and maximum absolute error <= max(0.01,32 ULP).
- Non-finite values are counted separately, strictly following the task specification's NaN/Inf equivalence rules; finite and non-finite are not equivalent.
- The MERE and MARE thresholds of the CSV are also checked (the near-zero exemption and denominator 2^-14 match the in-repo framework).
- The diagonal imaginary parts are zero; the unreferenced triangle and padding are checked byte by byte with NaN payload/negative-zero sentinels; x/y are read-only checked.
- Boundary statuses, no-ops, and null pointers are checked per the CSV expectations.

## Compilation

First prepare CANN 9.1.0, CMake, GTest 1.14, and gcc/g++/gfortran per the ops-blas installation guide.
To avoid misusing other system BLAS, build and explicitly specify Netlib 3.10.0:

```bash
curl -L https://github.com/Reference-LAPACK/lapack/archive/refs/tags/v3.10.0.tar.gz -o lapack-3.10.0.tar.gz
# SHA256: 328c1bea493a32cac5257d84157dc686cc3ab0b004e2bea22044e0a59f6f8a19
tar xf lapack-3.10.0.tar.gz
cmake -S lapack-3.10.0 -B netlib-build -DCBLAS=ON -DBUILD_SHARED_LIBS=ON -DBUILD_TESTING=OFF -DLAPACKE=OFF
cmake --build netlib-build --target cblas -j8
export NETLIB_BUILD=$(realpath netlib-build)
```

Run in the ops-blas repository root directory:

```bash
source /usr/local/Ascend/cann/set_env.sh
export EAGER_LIBRARY_PATH=$ASCEND_HOME_PATH/lib64
export LD_LIBRARY_PATH=$NETLIB_BUILD/lib:$LD_LIBRARY_PATH
cmake -S . -B build -DSOC_VERSION=ascend950 -DBUILD_TEST=ON -DTEST_NAMES=cher2 \
  -DCMAKE_BUILD_TYPE=Release -DREFBLAS_INCLUDE_DIR=$NETLIB_BUILD/include \
  -DREFBLAS_LIB=$NETLIB_BUILD/lib/libcblas.so -DREFLAPACK_LIB=
cmake --build build --target cher2_test -j8
```

## Accuracy Run

```bash
export BLAS_DEVICE_ID=0
python3 test/syr2/cher2/verify_accuracy.py --binary ./build/test/syr2/cher2/cher2_test --output ./cher2_accuracy
```

The script checks the exit code, GTest XML, the complete case list, and the real/imaginary metrics; zero cases, missing cases, and skips all fail.
Logs and XML are saved in the output directory. Only for debugging can you use GTest's `--gtest_filter` directly.

## Memory Check

Task specification §3.4 does not require submitting a memory acceptance report; the memory safety check entry already present upstream is still kept.
Use an instrumented build, keep the Netlib environment above, and run in the repository root directory:

```bash
cmake -S . -B build-sanitize -DSOC_VERSION=ascend950 -DBUILD_TEST=ON -DTEST_NAMES=cher2 \
  -DCMAKE_BUILD_TYPE=Release -DREFBLAS_INCLUDE_DIR=$NETLIB_BUILD/include \
  -DREFBLAS_LIB=$NETLIB_BUILD/lib/libcblas.so -DREFLAPACK_LIB= \
  '-DCMAKE_ASC_FLAGS=-g --cce-enable-sanitizer'
cmake --build build-sanitize --target cher2_test -j8
python3 test/syr2/cher2/run_memcheck.py --output ./cher2_memcheck
```

The script calls the original `mssanitizer --tool=memcheck --leak-check=yes`, split by ACL fixture into processes:
the first group has a fixed 27 items (null handle, 23 negative CSV cases, and the 512/1024/4096 representative shapes), and the second group has a fixed 4 items
of `Cher2RegressionTest.*` regressions, internally traversing 4-byte aligned addresses, large positive/negative strides, special values, and AIV dispatch boundaries.
The 144 mixed-parameter items are still checked in the complete 148-item ordinary regression above; memcheck focuses on the boundary queues required by the review,
splitting different GTest suites with kernel execution into separate processes, avoiding reusing the tool's stale kernel handles after ACL rebuild.
Both groups verify the exit code, the actual GTest count, and the complete XML, rejecting skips/failures; they check that every Kernel has
positive paired records of `Start memcheck sanitizer` and `No error detected.` as well as WARNING/ERROR.
The second group must have check records of both SIMT and AIV; missing instrumentation, missed runs, or merely having a zero exit code cannot pass.
Each group's logs, XML, and `summary.json` are saved in the output directory, and the actual results are per the newly submitted run records.

## Performance Run

Performance runs only the 200 TC_PF cases, with GPU baselines from the raw `gpu_ms` of the task-provided H100, converted to us.
The full accuracy check above must pass first. Use `verify_performance.py` to collect **the Task Duration(us) of msprof op**,
not GTest wall time, Event, or Host dispatch elapsed time. By default, use the tool's 5 warmups and 60 valid kernel samples per case, taking the arithmetic mean.

```bash
python3 test/syr2/cher2/verify_performance.py --binary ./build/test/syr2/cher2/cher2_test --output ./cher2_performance
```

The script keeps the raw msprof op directories and logs, checks the 60 valid samples of successful returns and that all 200 parameters match the GPU baselines row by row,
computes `GPU_us/NPU_mean_us >= 0.4`, and returns non-zero on any missed case or unmet case.
Performance mode is controlled by CHER2_PROFILE and does not run the CPU golden. During range collection, A is restored only before the range; the tool replay includes multiple in-place updates,
but A does not participate in the performance criteria, and normal accuracy runs still compare the single update per case.

## References

- [Netlib Cher2](https://netlib.org/blas/cher2.f)
- [MindStudio msOpProf User Guide](https://github.com/Ascend/msopprof/blob/master/docs/zh/user_guide/msopprof_user_guide.md)

The msopprof 26.1 device query of the current container converts the public device number 0 to the host physical number 7, while the driver collection interface still needs the container device number.
When running the performance script in that environment, add `--container-device-fix`. The script generates a temporary shared library used only by the profiler,
making `DeviceContext::GetRunningDeviceId` use the public `aclrtGetDevice`; it does not change the kernel, run frequency, or the collected times.
This option is not enabled by default in other environments. MSTX range replay is used, with 20 kernels per group and 3 groups per case, for 60 valid samples in total;
the tool warms up 5 times before each range; the formal performance script runs at most 16 cases per batch and keeps all native collection results.

## Upstream Integration and Acceptance Version Correspondence

This integration into the current master is based on the complete Host, SIMT/AIV kernels, and original tests of my accepted commit `4997e5145e50ea60ab7f7988308b0d6b40cb23a0`.
The AIV kernel and tiling are token-sequence identical to the originally accepted version; the Host only extracts an equivalent zero-stride judgment for static checking, with an identical
token sequence after inlining. Per this code review, SIMT adds x/y runtime alignment dispatch: when both are 8-byte aligned,
the original `float2` loads are kept; otherwise the real/imaginary parts are read per `float`. A always uses scalar reads and writes.
The public x/y/A pointers only require the 4-byte natural alignment of `aclblasComplex`; complex operations, rounding order,
parameter validation, and Host path selection remain unchanged.
The design document has been merged through [community PR #2434](https://gitcode.com/cann/cann-ops-competitions/pull/2434).

The 144 mixed-distribution parameter cases and 4 supplementary regressions already present upstream are kept in
`Cher2RegressionTest` of `arch35/cher2_regression.cpp`, covering special scalars,
large strides, misaligned addresses, mixed special values, and dispatch boundaries. The original 1200 CSV cases and null handle checks are already
covered by this task's tests and are not registered again. Running GTest directly gives 2381 items in total: 2233 items of this task plus the kept 148 regression items.
`verify_accuracy.py` runs and strictly verifies only the 2233 originally accepted items, and the original logs can still be verified
with `--summarize-only`. The original 2233 items and the kept regressions are verified separately; integration verification also requires running the following 148
regression items and the memory check above, and old acceptance reports cannot substitute for these new verifications:

```bash
./build/test/syr2/cher2/cher2_test --gtest_filter='*Cher2RegressionTest*'
```

The 200 GPU baselines are uniformly stored in `gpu_baseline.csv`, with values and order identical to the original acceptance baselines.
The old collection entries such as `run_op_profile.py` are replaced by this implementation's `verify_performance.py`,
and the original accuracy entry `run_self_test.py` is kept and forwarded to `verify_accuracy.py`.
The original acceptance report corresponds to the fixed commit above; the CI and verification status after integration should be per the actual records of the new commits.

To satisfy CodeCheck, the tests split overly long functions, and sentinel bit copying uses `memcpy_s`; the Python scripts
tidied formatting, use logging, split summary functions, and keep explicit checks. The original 2233 items' logs/XML and
the 12000 raw samples of the 200 performance items were re-parsed, and the output CSV and summary values match the original acceptance records;
the generator's case parameters and order are identical under the original and extended configurations. The original reports and acceptance commits remain unchanged.
