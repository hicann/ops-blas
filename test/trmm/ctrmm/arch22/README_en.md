# aclblasCtrmm Test (Atlas A2/A3, arch22)

Environment: Atlas A2 910B3 or A3, CANN 9.1.0, GTest, and the CBLAS interface of Netlib BLAS.
Explicitly link Netlib to avoid automatically selecting another BLAS implementation.

Inf/NaN regressions must be built with the same reference library as the acceptance. The confirmed acceptance library source is
`lapack-devel-3.10.0-5.oe2203sp4.aarch64`, and the wrapper library `libnetlib_ctrmm_accept.so.1`
has SHA256 `f7a40cc860792a6ef512ab3b75fa6a45802736d4baaea84084a459ba99626c40`.
Merely being Netlib 3.10.0 does not guarantee consistent complex non-finite value propagation; Ubuntu's build may differ.
If the acceptance wrapper library is used, `LD_PRELOAD` should be kept per the acceptance method, and the takeover banner in the run logs should be verified.

```bash
source /usr/local/Ascend/cann/bin/setenv.bash
export EAGER_LIBRARY_PATH="$ASCEND_HOME_PATH/lib64"
cmake -S . -B build-ctrmm \
  -DSOC_VERSION=ascend910b3 -DBUILD_TEST=ON -DTEST_NAMES=ctrmm \
  -DCANN_3RD_LIB_PATH=/path/to/parent-of-ops-tensor \
  -DREFBLAS_INCLUDE_DIR=/path/to/netlib/include \
  -DREFBLAS_LIB=/path/to/netlib/libblas.so
cmake --build build-ctrmm --target ctrmm_test -j8
build-ctrmm/test/trmm/ctrmm/ctrmm_test \
  --gtest_filter='*-*TC_PF*' --gtest_output=xml:ctrmm-accuracy.xml
```

The following file paths are relative to `test/trmm/ctrmm/`. A2/A3 and 950 reuse the common parameter header
`ctrmm_param.h` and the golden header `ctrmm_golden.h`. A2/A3 uses its
`CtrmmGolden` parallel interface, and 950 keeps the original `aclblasCtrmm_cpu` interface; the output
padding handling and negative case invocation conventions of both remain unchanged.
The test entry and GTest registrations are in `arch22/ctrmm_test.cpp`; the fixture, execution, and accuracy verification are in
`arch22/ctrmm_arch22_test.h`, and the data generation and pattern combinations of supplementary cases are in
`arch22/ctrmm_test_inputs.h`. The split does not change test names, CSV paths, or accuracy criteria.

The CPU golden of larger inputs reuses the in-repo `blas_test::ForEachChunk` to call the same
`cblas_ctrmm` in parallel: LEFT blocks by output column and RIGHT blocks by output row, preserving the complete triangular matrix and
the reduction order of every output element. Small-scale computations still run serially. The thread count is selected by the common utility according to CPU
affinity, up to 32; you can limit parallelism with `BLAS_GOLDEN_THREADS=4`, or set
`BLAS_GOLDEN_THREADS=1` to re-verify the serial results. This setting does not change case selection, comparators, or NPU computation.
Parallel optimization does not unify the Inf/NaN propagation of different reference library builds; the reference library still needs to be verified per the requirements above.

The current PR's `arch22/ctrmm_test.csv` contains 1199 case rows: 999 task accuracy rows and
200 TC_PF performance rows; plus 24 supplementary GTests, with 1223 items in full execution.
Because the Inf/NaN propagation conventions of the acceptance and CI reference library builds are not yet unified, the current test set removed
`TC_FL_119`, `NonFiniteReferencePropagation`, and `SensitiveBranchCombinations`.
This is a test scope adjustment and does not mean the corresponding special-value differences are fixed; historical full test reports are still interpreted per their corresponding versions.
The 200 rows of TC_PF can run separately as
accuracy comparison (without setting CTRMM_PERF_ONLY), or execute performance sampling:

```bash
CTRMM_PERF_ONLY=1 CTRMM_EVENT_TIMING=1 \
  build-ctrmm/test/trmm/ctrmm/ctrmm_test --gtest_filter='*TC_PF_1001'
```

The performance mode warms up 5 times and samples 11 times; the `CTRMM_PERF` row records all ACL Event samples and the mean.
The performance mode does no CPU golden and should not replace accuracy tests. When collecting with msprof, remove
CTRMM_EVENT_TIMING and use `--aic-mode=task-based --aic-metrics=PipeUtilization
--task-time=on`. Each normal Cube invocation includes pack, cube, and finish; q>256 additionally includes repack;
after excluding the first 5 groups, sum the last 11 groups, and also keep the end-to-end span as a reference.

The output `CTRMM_ACCURACY` includes each case's real/imaginary matched ratios, maximum absolute errors, and special-value
mismatch counts. Per the task specification, atol=rtol=2^-13 with matched ratio >= 0.99, and maximum absolute error <= max(0.01,32*ULP(g_low)). g_low is the FP32 golden at the maximum-error position, taking the smaller ULP at the same error point. The log also outputs the fixed 0.01 exceedance count; the standard is frozen at opbase commit dcdd10634671a961b6aee09776d1aa20091e6386.
The test also checks output padding and front/back guards, and fills the forbidden-read region of A with NaN.
On special-value failures, the row/column coordinates and actual/golden of the first 32 mismatched components are output automatically; all components still
participate in the original determination, the special-value mismatch count must still be 0, and both real/imaginary matched ratios must still meet the standard.

Additional GTests cover in-place and different ldb/ldc, 8-byte offsets, alpha=0 with A/B=null,
small matrix block boundaries and offsets (also checking alpha=1),
all 24 modes of long thin matrices with q=64/65/100/128 and r=513/641 plus in-place/padding, partial overlap rejection, and
shared-workspace consecutive invocations with large alpha / alpha=1 (without inserting Host synchronization in between; sensitive and normal invocations are checked separately).
The design description is in the separate cann-competitions repository: `04_tasks/01_community-task-2026/tasklist/09-71-aclblasCtrmm-A2A3/Xztxzt/docs/design.md`.

Memory collection runs independently and not simultaneously with the profiler:

```bash
CTRMM_MEMORY_ONLY=1 build-ctrmm/test/trmm/ctrmm/ctrmm_test --gtest_filter='*TC_PF*'
```

This mode executes once per case and outputs `CTRMM_MEMORY`: matrix bytes, guard bytes, the handle's
actual workspace capacity, and the device free amounts before allocation/after synchronization. The handle is reused across cases, so
subsequent small cases may still hold the workspace expanded by earlier large cases. The device free amount is a global reading;
its change should not be directly treated as this operator's exclusive peak.

Accuracy re-verification adds `NumericalRoutingBoundaries` (32 and alpha real/imaginary components at both sides of 8 / equal values),
`CancellationAndReductionLength` (16/64/128/257/1024/4096-term cancellation and independent random inputs),
`CertifiedAndOrderedBranches` (24 modes, in-place, low magnitudes, and tiny components), and
`EmulatedFmaProducts` (ordinary and cross-exponent-range diagonal complex multiplications).
The accuracy of the full 4096 performance case must be run separately; a successful performance-mode execution cannot substitute for it:

```bash
unset CTRMM_PERF_ONLY CTRMM_MEMORY_ONLY CTRMM_EVENT_TIMING
build-ctrmm/test/trmm/ctrmm/ctrmm_test --gtest_filter='*TC_PF_1005'
```

The current implementation uses FP32 Cube computation with coupled complex terms; q<=256 uses grouped reduction, and q>256 accumulates per complex term. Triage also considers alpha's L1 norm, effective component magnitudes, and the near-collinearity of A's real/imaginary coefficients; these are risk indicators, not error proofs covering all FP32 inputs. Sensitive inputs keep the Netlib branch order, and performance drops noticeably.

The 24 supplementary GTests also cover independent magnitude/reduction length/seed, repeated rounding, order-128 Small, 576 short Cube branch combinations, and
non-constant cancellation (180 runs), small-matrix cancellation with different phase ratios (72 runs), short-reduction thin-matrix cancellation (72 runs), and magnitude-16 neighboring values and reduction-length boundaries (180 runs). All use the task tolerance; `CTRMM_CHECK_EXACT=1` can add zero-error diagnostics, which is not part of the default acceptance criteria.

The latest accuracy, performance, and historical failure evidence must be interpreted per the corresponding source file and binary versions. Report generation and original profiler evidence are submitted with the community task materials; the process is in the [contribution guide](../../../../CONTRIBUTING_en.md).

`PairedUniformGaussianDistributions` supplements true normal distributions: using `std::normal_distribution`, tested in pairs with uniform distributions of consistent theoretical variance, 196 runs each. It covers the 24 modes of 8 short/medium reduction lengths and the 1024/4096 long reductions; supplementary inputs are constructed directly by the test, and the framework filler stays unchanged, avoiding mistaking the `RANDOM_NORM` name for normal coverage.

The newly added `ShortCancellationAlphaScale` covers 60 short-reduction variants; `ShortCancellationSmallShapes` covers 144 adjacent short sizes; `BatchedFmaDomainBoundaries` covers 216 actual domain boundaries and their neighboring values. `ApplicationLlmTriangularProducts` contains 36 GDN-form and 6 SSD-form real inputs, and `ApplicationComplexFactorProducts` contains 36 complex factor inputs. They are reproducible synthetic data, not real model tensors or model performance acceptance. Input ranges and purposes are per design document sections 1.2.1 and 5.1.

## CI Smoke and Full Regression

After CI selects operators per PR changes, it executes existing CSV sampling by default through `--smoke`.
Explicit CSV incremental lists take priority and are preserved from being overwritten by sampling; `RUN_FLAGS=--no-smoke` disables sampling.
`build.sh` deduplicates by first-occurrence order after family expansion and auto-discovery; when both `trmm` and
`ctrmm` are selected, the CTRMM test program executes only once.
This operator's independent smoke and full regression can use the following commands.

Run the following commands in the repository root directory. Smoke still generates the CPU golden and checks accuracy;
do not set `CTRMM_PERF_ONLY` or `CTRMM_MEMORY_ONLY` to substitute accuracy verification.

```bash
unset CTRMM_PERF_ONLY CTRMM_MEMORY_ONLY CTRMM_EVENT_TIMING
bash build.sh --ops=ctrmm --run --smoke  # Existing CSV sampling
bash build.sh --ops=ctrmm --run          # Complete CSV and supplementary tests
```

For the manual whole-repo full regression, use
`RUN_FLAGS=--no-smoke bash scripts/ci/run_example.sh all`.
