# aclblasCtbmv Test Description

This directory contains two test suites for Ascend 950PR (arch35) and Atlas A2/A3 (arch22). Both share the top-level
`ctbmv_param.h` and `ctbmv_golden.h`, and their respective test sources, NPU wrappers, and case data are located in the corresponding
`arch35/` and `arch22/` subdirectories. `CMakeLists.txt` automatically selects the architecture directory by the `SOC_ARCH_DIRS` at build time,
so the same configuration runs directly on both device types.

| Path | Content |
| --- | --- |
| `ctbmv_param.h`, `ctbmv_golden.h` | CSV parameter structures and golden entries shared by both sides |
| `arch35/` | Ascend 950PR: `ctbmv_test.cpp`, `ctbmv_npu_wrapper.h`, `ctbmv_test.csv`, `gpu_baseline.csv` |
| `arch22/` | Atlas A2/A3: `ctbmv_test.cpp`, `ctbmv_npu_wrapper.h`, `ctbmv_test.csv`, `ctbmv_smoke.csv` |

## Accuracy Determination Convention

- golden: calls `cblas_ctbmv` of the common CBLAS (the project resolves it automatically per `libblas`), and validates the entire output x (n elements)
  in full, with the real and imaginary parts judged separately per FLOAT32.
- Thresholds: `atol = 2⁻¹⁶ ≈ 1.5259e-5`, `rtol = 2⁻¹⁰ ≈ 9.7656e-4`, `matched_ratio ≥ 0.99`,
  and `max_abs_error ≤ 1e-2 or 32×ULP`, consistent with the open-source accuracy standard of ecosystem operators.
- Per-element pass condition: `|actual - golden| ≤ atol + rtol × |golden|`, computed separately for the real and imaginary parts.
- Band constraint: only the in-band elements of A are valid, and neither the golden nor the NPU side reads the out-of-band region.
- `diag=UNIT` semantics: both sides treat the diagonal as `(1, 0)` and do not read the diagonal elements of A.
- Complex type: `aclblasComplex { float real; float imag; }`, binary-compatible with the CBLAS complex layout,
  so `cblas_ctbmv` is invoked directly with `void*`.
- Special values: the test project neutralizes positions where both sides are NaN or both sides are same-sign Inf, then judges by the finite-value tolerance;
  see `ctbmv_test_util.h`.
- Invalid parameter cases check the return code; they are not treated as cases with zero numerical error.

The lookup and linking of CBLAS are handled uniformly by `ops_blas_add_gtest_tests`, without separately building Reference-LAPACK,
without needing `CTBMV_REFERENCE_ROOT`, and without modifying the common CI entry. Dependency installation follows the repository's `install_deps.sh`.

The common configuration may find different implementations or versions of BLAS. When retesting, record `REFBLAS_LIB` /
`REFBLAS_INCLUDE_DIR` in CMake and the actually linked dynamic library; test results of historical standalone reference libraries cannot replace device retest results of this configuration.

## arch35 (Ascend 950PR)

### Case Composition

`arch35/ctbmv_test.csv` contains the 1200 cases required by the task: 1000 accuracy and 200 performance;
plus three independent parameter tests.

| Category | Prefix | Count | Description |
|------|------|------|------|
| L0 basics | TC_L0 | 12 | uplo×trans×diag full enumeration combinations (2×3×2=12) × small sizes (n=8, k=2) |
| L1 sizes | TC_SQ | 92 | 23 sizes (1→2048) × enumeration combination rotation |
| L2 bandwidth | TC_BD | 22 | k=0/1/small/half-band/full-band n-1 × n∈{4,8,16,32,64} |
| L4 leading dim/strides | TC_LD/TC_INC | 18 | lda=k+1+padding; incx ∈ ±1/±2/±3 |
| L5 fills | TC_FL | 14 | uniform/all-zero/alternating/extremes/Inf/NaN; verification that UNIT diagonal NaN/Inf is not read |
| L5b coverage | TC_CV | 24 | Medium sizes (24/96) × full enumeration combinations |
| L6 boundary | TC_ED | 10 | n=0 quick return; null pointer/invalid leading dimension/negative dimension/negative bandwidth/zero stride; invalid enum 999 |
| EX extension | TC_EX | 808 | Deterministic sampling over size pool×bandwidth×enums×strides×padding |
| PF performance | TC_PF | 200 | 4 typical cases of task specification §3.3 + small-size latency zone + scale/bandwidth scans |

### Compilation and Run

Compile in the ops-blas repository root directory:

```bash
bash build.sh --soc=ascend950 --ops=ctbmv
```

Run all CSV cases:

```bash
export LD_LIBRARY_PATH="$PWD/out/lib64:${LD_LIBRARY_PATH:-}"
./build/test/tbmv/ctbmv/ctbmv_test
```

GTest filters can run only one category:

```bash
./build/test/tbmv/ctbmv/ctbmv_test --gtest_filter='*TC_L0*'
```

### Independent Parameter Tests

The following three tests are not included in the 1200 CSV cases:

- `CtbmvArch35Test.UnitDiagonalSpecialValue`: 12 combinations (UPPER/LOWER × N/T/C × Inf/NaN).
  Only the stored UNIT diagonal is written with special values, while the off-diagonal valid elements and x remain finite, and an uncontaminated finite matrix generates
  the golden, to verify that the diagonal elements of A are not read when `diag=UNIT`.
- `CtbmvArch35Test.TransposeUbBoundaries`: a single GTest containing 72 parameter groups. Covers transpose/conjugate transpose,
  upper/lower triangles, unit/non-unit diagonals, bandwidth thresholds, and tail boundaries; NaN/Inf are written into
  the unused padding and unit diagonal, with the output required to stay finite.
- `CtbmvArch35Test.ZeroOperandSpecialValues`: x all zeros, in-band all Inf, with incx of 1 and 2, exercising the
  parallel UB kernel and the serial Netlib kernel respectively. The reference implementation still performs that column's multiply-add and diagonal scaling when x(j)==0,
  so `0*Inf` must propagate to NaN; therefore the assertion is that no output element stays finite. That assertion is property-based rather than golden-based.

```bash
./build/test/tbmv/ctbmv/ctbmv_test --gtest_filter='CtbmvArch35Test.UnitDiagonalSpecialValue'
./build/test/tbmv/ctbmv/ctbmv_test --gtest_filter='CtbmvArch35Test.TransposeUbBoundaries'
./build/test/tbmv/ctbmv/ctbmv_test --gtest_filter='CtbmvArch35Test.ZeroOperandSpecialValues'
```

### Performance Cases

The 200 `TC_PF` cases in `arch35/ctbmv_test.csv` use the GPU baselines recorded in `arch35/gpu_baseline.csv`
as the reference; each case warms up 10 times first and then takes 100 valid samples, comparing the GPU baseline with the NPU measured mean elapsed time.

```bash
./build/test/tbmv/ctbmv/ctbmv_test --gtest_filter='CtbmvArch35Test.PerformanceTaskCases'
./build/test/tbmv/ctbmv/ctbmv_test --gtest_filter='CtbmvArch35Test.PerformanceCsvCases'
```

Task specification §3.3 gives the Ascend 950PR benchmark elapsed times for the following 4 cases:

| case | n | k | uplo | trans | diag | incx | Benchmark Elapsed Time (us) |
|------|---:|---:|:--|:--|:--|:--|---:|
| TC_PF_1001 | 512 | 8 | UPPER | N | NON_UNIT | 1 | 17.480 |
| TC_PF_1002 | 1024 | 16 | UPPER | N | NON_UNIT | 1 | 27.475 |
| TC_PF_1003 | 2048 | 32 | LOWER | T | NON_UNIT | 1 | 31.872 |
| TC_PF_1004 | 4096 | 64 | LOWER | C | UNIT | 1 | 45.832 |

`CtbmvArch35Test.PerformanceFiniteInputCases` uses the same four size groups and limits, but each group prepares
110 identical initial x copies in advance: 10 for warmup and 100 for timing, with each x invoking the in-place API only once, avoiding repeated
overwrites of the same x that would overflow subsequent inputs. Timing is the mean from host submission to the final stream synchronization.

## arch22 (Atlas A2/A3)

### Formal Tests

`arch22/ctbmv_test.csv` keeps the 1200 official cases provided by the task (including 200 `TC_PF_*`), without modifying parameters,
input generation, or accuracy thresholds. Per the earlier PreSmoke duration remediation plan, the first 50 official cases in
`arch22/ctbmv_smoke.csv` are used by default, plus two independent regressions, for 52 GTests in total. Specifying the complete CSV through `CTBMV_TEST_CSV`
can execute all 1202 items.

| Verification Content | Entry |
| --- | --- |
| CSV functionality and accuracy | `CsvDriven` of `arch22/ctbmv_test.cpp` |
| Null handle | `NullHandle` |
| Invalid enums, sizes, pointers, strides, and zero dimensions | Corresponding official CSV cases |
| Unit diagonal, out-of-band NaN, negative strides, unreferenced slots | `SupplementalUnitDiagBandSentinelsAndNegativeStride` |
| CPU golden / NPU invocation | `ctbmv_golden.h` / `arch22/ctbmv_npu_wrapper.h` |

### Compilation and Run

First load the CANN environment of the target machine, and install the common CBLAS, LAPACK, and GTest per the repository instructions.
Run the standard entry in the repository root directory:

```bash
bash build.sh --ops=ctbmv --soc=ascend910b3 --run
```

Independent Release build and full regression:

```bash
cmake -S . -B build-release -DSOC_VERSION=ascend910b3 \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TEST=ON -DTEST_NAMES=ctbmv
cmake --build build-release --target ctbmv_test -j8
export LD_LIBRARY_PATH="$PWD/build-release:${LD_LIBRARY_PATH:-}"
CTBMV_TEST_CSV="$PWD/test/tbmv/ctbmv/arch22/ctbmv_test.csv" \
  ./build-release/test/tbmv/ctbmv/ctbmv_test --gtest_color=no
```

### Device Memory Check

The memory check uses an independent local instrumented build, configured per the msSanitizer guide of the version installed for the target device, without adding
a Ctbmv-specific switch to the common build.

Keep the complete logs, GTest results, actually linked libraries, and device/tool versions. A normal GTest pass or a detection process exit code of zero
is not equivalent to having no memory diagnostics; ERROR, WARNING, test coverage, and whether the detection fully executed must also be verified. The memory check overhead is not counted in
formal performance data.

## Known Failing Cases and Exemption Scope

The four cases `TC_FL_151`, `TC_FL_152`, `TC_FL_153`, and `TC_FL_158` cannot be aligned element by element with the golden under the current determination,
and are not counted in the accuracy pass statistics. **The original cases, golden, and tolerances are all unchanged**, and every full run still reports
these four failures as usual, without skipping or masking.

All four cases are n=32, k=4, lda=5, incx=1:

| Case | uplo/trans/diag | Input |
|------|-----------------|------|
| TC_FL_151 | UPPER / N / NON_UNIT | A is `RANDOM_EXTREME` (including ±FLT_MAX and 0), and x is regular random |
| TC_FL_152 | LOWER / N / NON_UNIT | x is `RANDOM_EXTREME`, and A is regular random |
| TC_FL_153 | UPPER / N / NON_UNIT | The whole band of A is `VALUE_NORM_INF` |
| TC_FL_158 | LOWER / C / UNIT | The whole valid band of A is `VALUE_NORM_INF` |

**Failure reason**: these inputs necessarily produce non-finite intermediate results in fp32, and which elements `NaN` and `±Inf` land on
is jointly determined by both sides' summation order and FMA contraction. The device side explicitly disables FMA contraction (`#pragma clang fp contract(off)` in
`ctbmv_fallback_kernel.cpp` of `blas/tbmv/arch35/`), while the golden side calls the `cblas_ctbmv` resolved by the project per
`libblas`; that library is resolved by the system (`cmake/test.cmake`), with versions and implementations varying by environment,
and its non-finite propagation path is not fixed, so element-by-element category consistency cannot be guaranteed. The test project's neutralization covers only "both sides NaN"
and "both sides same-sign Inf" (see `ctbmv_test_util.h`); the cases with `Inf` and `NaN` differing on the two sides count as failures.

**Operator-side control evidence**: the independent replication verification during the review stage (implemented in float32 following the operation order of the small_ub path,
compared element by element with the reference implementation Netlib `ctbmv.f`) shows that for the above four data sets, the categories and signs of the operator output are fully consistent
with the reference implementation, and it would pass under the current neutralization and tolerance. That is, this difference comes from the golden side's portability, not the operator implementation.

**Root fix**: task specification §3.1 / §3.2.1 / §3.5.1 stipulate that the golden is generated by cblas (the Netlib BLAS complex implementation),
while what this environment actually links is the cblas implementation resolved by the system. If the golden implementation can be fixed (for example, building the reference
implementation inside the test project), these four cases can be included in the regular accuracy statistics.
