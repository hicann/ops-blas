# GemmBatchedEx arch22 Verification

Environment: Ascend910B3, CANN 9.1.0, and the independent Netlib BLAS 3.10.0 `cblas_sgemm` golden. The build target is `gemm_batched_ex_test`; for the build and single-invocation performance collection methods, see the [test description](../README_en.md).

## Accuracy Scope

| CSV | Case Count | Scope |
|---|---:|---|
| `gemm_batched_ex_test.csv` | 2393 | 1200 task attachment cases, 32 boundary cases, 1161 Gaussian extended cases |
| `fixed_scalar144.csv` | 144 | Fixed scalars, 9 transposition combinations, Host/Device scalars |
| `random_scalar72.csv` | 72 | Uniform/normal distributions, random scalars, Host/Device scalars |
| `special_zero432.csv` | 432 | ±Inf/NaN multiplied by ±0, unaligned addresses, padding |

A total of 3041 parameter cases. Each process additionally executes the two contract tests `CsvCaseCount` and `SpecialValueComparison`. The independent `GemmBatchedExContractTest` contains eight dedicated tests: TT/TN short K, padding, Device scalar updates, long reductions, C-only scaling, fixed workspace, and mixed batches.

FLOAT32 uses atol=rtol=`2^-13`, a finite-value match rate of no less than 0.99, and a per-element hard bound of `max(0.01,32ULP)`. The scaling results of alpha=0 or k=0 are compared bitwise. Non-finite values must both be NaN or same-sign Inf. Inputs, pointer arrays, C padding, and workspace guards are verified simultaneously.

```bash
source <cann>/set_env.sh
export BLAS_DEVICE_ID=0
export GEMM_PHASE=precision
export GEMM_EVIDENCE_DIR=<new absolute evidence directory>
unset GEMM_REFERENCE_CACHE GEMM_OUTPUT_BLOB_POOL
python3 test/gemm_batched_ex/arch22/run_self_test.py \
  --binary <absolute path of the test program> --output <new full-accuracy output directory>
<absolute path of the test program> --gtest_filter='GemmBatchedExContractTest.*'
```

The self-test script executes the four CSVs per process, checking the per-case coverage of the XML, exit codes, and the per-batch numerical census. `--suite main|fixed|random|special` selects the scope. Numerical failures are retained and execution continues; runtime or guards failures stop immediately. `--dry-run` only displays the plan.

The fixed workspace dedicated test covers 256 B and 32 MiB, checking the direct computation or zero-workspace sequential path when the capacity is insufficient, and verifying the guards at both ends of the workspace. The mixed batch dedicated test and in-stream scalar update check the data and scalar independence of each invocation.

## Accuracy Verification Record of This Round

The environment is Ascend910B3, CANN 9.1.0, and Netlib BLAS 3.10.0. The computation implementation after restoring the reference-order path, data statistics, and fixed workspace path selection completed the following regressions; the golden and tolerances remain unchanged.

| Scope | Passed / Total | External Evidence |
|---|---:|---|
| Main CSV | 2393 / 2393 | `full-precision-v5/main-*.xml` |
| Fixed scalars | 144 / 144 | `full-precision-v5/fixed.xml` |
| Random scalars | 72 / 72 | `full-precision-v5/random.xml` |
| Special values | 432 / 432 | `full-precision-v5/special.xml` |
| Dedicated tests | 8 / 8 | `full-precision-v5/contracts.xml` |

In addition, the two contract tests of each of the four CSVs passed, totaling 3057 items. The summary is in `full-precision-v5/summary.json`. The SHA-256 of the computation library rebuilt from the final source code is consistent with the above full-verification library. The ten Gaussian failure cases reported by CI are all in the pass records of the main CSV. The enhanced mixed batch dedicated test is also in `v6-mixed.xml`. The final build summary is in `final-validation-summary.json`.

The verification materials are saved in the task evidence directory outside the source repository; no XML, logs, or sampled data were committed to the product repository.

## Memory Check

Use an independent build directory, retaining the Netlib configuration of the normal build, and adding `-DCMAKE_ASC_FLAGS="-g --cce-enable-sanitizer"`:

```bash
python3 test/gemm_batched_ex/arch22/run_memcheck.py \
  --binary <absolute path of the instrumented test program> --output <new memory check output directory>
```

The script retains parameter error cases, selecting representative cases by shape, transposition, scalar location, beta, ldc, and batch, and covering all 432 special-value cases. It checks the actual start/end instrumentation records of the Gemm kernels, diagnostics, XML, and numerical results. It is judged as passing only when everything matches and there are no diagnostics.

In this round, seven tests were executed for the five representative path categories, with numerical checks passing; the tool recorded nine kernel launches and eight error-free endings, plus an FFTS_BASE_ADDR register unrestored warning and six workspace out-of-bounds warnings, so the memory check has not yet passed. The complete parameter error and special-value memory check gate is not yet complete. The raw records are `memcheck-v6-wait-first.xml` and `memcheck-v6-wait-first-detail.log`. The exit cleanup experiment triggered synchronization errors, retained in the external experiment directory, and the final source code adopts the implementation that passed the full accuracy verification.

## Performance

Formal collection sets `GEMM_PHASE=profile`: each case invokes the API only once, using the tool's 5 warm-ups, and collects 10 valid samples consecutively. Each sample accumulates the complete kernel sequence of the API, including accuracy determination, input organization, computation, and write-back, with the MIX root task not double-counting subtasks. The arithmetic mean of the 10 samples is the Avg time. Compared with the task attachment GPU baseline, `GPU / NPU >= 0.8`.

`GEMM_PHASE=performance` is the retained 85-invocation extended timing mode, not used for the preceding single-invocation acceptance. Verification logs, XML, profiler data, and performance tables are saved outside the source repository; results should be bound to the commit or source digest of the actually built version.
