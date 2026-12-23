# aclblasCsyr2 Self-Test

Targets Ascend 950PR, CANN 9.1.0, and complex64. It uses the CSV-parameterized GTest framework of ops-blas to call the public `aclblasCsyr2`, with an independent CPU golden generated as the complex extension of Netlib ssyr2. Only the mathematical results of the selected triangle are checked, with the real and imaginary parts judged separately; the other triangle, padding, guard, and read-only inputs are checked for bit-level invariance.

## Build

Run in the ops-blas root directory; CANN 9.1.0 is used as the example below:

```bash
# Change CANN_HOME to the directory where set_env.sh resides on the local machine.
CANN_HOME=/usr/local/Ascend/cann-9.1.0
source "$CANN_HOME/set_env.sh"
export EAGER_LIBRARY_PATH="$ASCEND_HOME_PATH/lib64"
cmake -S . -B build-release -DSOC_VERSION=ascend950 \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TEST=ON -DTEST_NAMES=csyr2 \
  -DTEST_DEVICE_ID=0 -DCMAKE_PREFIX_PATH="$ASCEND_HOME_PATH/lib64/cmake"
cmake --build build-release --target csyr2_test csyr2_golden_test -j8
cd build-release/test/syr2/csyr2
./csyr2_golden_test --gtest_output=xml:golden.xml
./csyr2_test --gtest_output=xml:results.xml > stdout.log 2>&1
```

The CSV is copied by CMake to the directory of the test binaries. The actual exit codes and XML must be checked; the appearance of PASS in grep cannot replace full success. The actual compilation options of Release and the source/CSV hashes should be kept with the report.

## Case List and Execution

`arch35/csyr2_test.csv` contains 1000 non-PF accuracy cases and 200 `TC_PF_` performance cases, each with a unique name. The CSV also lists uplo, n, alpha real/imaginary parts, incx/incy, lda, fill distributions, expected return codes, and seed.

```bash
# 1000 accuracy and other dedicated cases, excluding PF
./csyr2_test --gtest_filter=-*TC_PF* --gtest_output=xml:accuracy.xml
# 200 PF and four fixed-threshold dedicated cases; each PF checks correctness first
./csyr2_test --gtest_filter=*TC_PF* --gtest_output=xml:performance.xml
# Single-case reproduction (complete parameters provided by the CSV)
./csyr2_test --gtest_filter=*TC_PF_1001*
```

The dedicated cases cover hand-computed complex values, diagonal imaginary parts, negative strides, null handle, structurally invalid parameters, valid quick returns, INT_MIN/INT_MAX strides, contiguous tails and unaligned start addresses, plus the general path beyond the 4096 optimization boundary, two independent streams, and consecutive in-place updates. The latest execution results of the dedicated tests are per the XML.

The random extension TC_EX has 400 UNIFORM and 400 NORMAL cases each. NORMAL uses the CSV's μ/σ; alpha is sampled independently by the generator and written into the CSV, and the real and imaginary parts of x/y/A use different random subsequences. The matrix is a complex symmetric matrix defined by the selected triangle, and the unselected physical storage is deliberately filled independently to detect wrong access/overwrites; it is not used as a second mathematical input triangle.

## Accuracy Determination

Per component, `abs(actual-golden) <= 2^-16 + 2^-10*abs(golden)`, with real/imaginary parts each requiring a matched ratio >= 0.99, and each component error <= `max(1e-2,32*ULP(golden))`. NaN category mismatch, finite/non-finite mismatch, or Inf sign mismatch is a hard failure. The CSV-specified MERE/MARE criteria are kept in sync. Thresholds, parameters, and raw data distributions must not be relaxed to pass tests.

`[CSYR2_ACCURACY]` outputs per-component total, matchedRatio, maxAbsErr, MERE, MARE, cap_failures, and special_mismatch; `[ACCURACY]` provides the acceptance-script-compatible fields. Invalid parameter and no-op cases are judged by return codes/bit-level invariance, without fabricating accuracy denominators or values.

## Performance and Memory

Raw device event timing: warmup=10; 60 batches of 100 public API invocations each; the event time of each batch is divided by 100, then the arithmetic mean is taken over all 60 samples. A is restored before the start of each batch, and restoration and data transfer are outside the timing interval. Anomalous batches must not be deleted, and the median must not be treated as the task mean. `CSYR2_SAMPLE` keeps the raw data and host/thread diagnostics, and `[PERF]` gives the mean us, sample count, timer, and the process's RSS historical peak.

Four fixed thresholds: 512 UPPER<=11 us; 1024 LOWER<=12.17 us; 2048 UPPER<=24.89 us; 4096 LOWER<=131.97 us. Other PF cases are reconciled case by case against the GPU baselines provided with the task. Passing the CSV correctness in GTest does not mean performance compliance; the acceptance script should be run.

The test uses the complete A0, the complete output, and one golden column; the RSS field is the process's Host historical peak, not the per-case independent peak or Device HBM. Task specification §3.4 sets no hard memory threshold, and the report still provides the actual memory data.

## Acceptance Scripts

The complete delivery package includes `gen_csv.py`, `verify_accuracy.py`, `verify_performance.py`, and baselines in `CANN训练营东南大学-aclblasCsyr2算子开发(950)/test_cases/`. After the test's actual exit codes are confirmed, you can use their `--input-log`, `--input-xml`, and `--input-returncode` parameters to reconcile the same test run offline; all planned cases must complete uniquely, and missing, skipped, baseline-less, or non-zero-exit cases must not be counted as success.

For detailed commands, the frozen environment, and the measured values, see the delivery package's `docs/validation/csyr2-20260908/README.md`. Formal acceptance must rebuild and retest with the finally frozen source code.
