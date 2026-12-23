# Operator ST Design Scheme and Code Writing Guide

This document describes the newly landed next-generation GTest + CSV accuracy ST framework of gbmv, stpttr, and strttp, and provides the design and coding specifications for integrating new operators.

---

## 1 Framework Scheme Design

### 1.1 Core Design Idea

**CSV defines case parameters → GTest reads them in a parameterized manner and drives → unified 5-step test flow**

| Layer | Responsibility | Borne by |
|------|------|----------|
| Case parameters | Dimensions, coefficients, strides, fill mode, expected return code, accuracy thresholds, etc. | `<op>_test.csv` |
| Framework common capabilities | CSV parsing, enumeration parsing, array filling, accuracy verification, GTest base class | `test/frame/*.h` (9 header files; consistent with reality after data.h of the old style was removed by #833 and mixed_tolerance.h was added by #847) |
| Operator-specific logic | Parameter structure, CPU golden, NPU wrapper | `<op>_param.h` / `<op>_golden.h` / `<op>_npu_wrapper.h` |

Design principles:

1. **CSV column names = API parameter names**, with the column order consistent with the API declaration, and enumeration values using the complete `ACLBLAS_` prefix.
2. **Array parameters use the `BlasDataFill` enumeration** (`index`/`random`/`zeros`/`ones`/`nullptr`/`sentinel`), without redundantly describing the data generation logic in the CSV.
3. **The `_golden.h` signature is fully consistent with the BLAS API**, returning `aclblasStatus_t`, containing complete parameter validation.
4. **`_npu_wrapper.h` encapsulates all ACL operations** (malloc/H2D/kernel/D2H/free), passing through null pointers, so the test side only needs to prepare host `std::vector`.
5. **The `BlasTest<Param>` template base class** uniformly manages the ACL lifecycle, and test files do not overwrite `SetUpTestSuite`.
6. **The shared `test_main.cpp`** provides `main()`, which test files do not define themselves.

### 1.2 5-Step Test Flow

```text
makeBlasArray / makeBlasTriangular / makeBlasBanded / makeBlasStrided  (host data)
    → _npu (NPU execution, internally H2D→kernel→D2H)
    → Failure: EXPECT_EQ(ret, p.expectResult)
    → _cpu (CPU golden, same signature)
    → Verifier::verifyVector (accuracy comparison)
```

### 1.3 CSV Case Table Design

One CSV per operator, named `<op>_test.csv`, with the same name and directory as `<op>_test.cpp`, automatically located by `ReplaceFileExtension2Csv(__FILE__)`.

#### stpttr example

```csv
case_name,description,uplo,n,ap,a,lda,expect_result
TC_L0_06,n1_lower,ACLBLAS_LOWER,1,index,sentinel,1,ACLBLAS_STATUS_SUCCESS
TC_L0_01,handle_null,ACLBLAS_LOWER,5,nullptr,nullptr,5,ACLBLAS_STATUS_NOT_INITIALIZED
TC_L1_19,zeros_lower,ACLBLAS_LOWER,8,zeros,sentinel,8,ACLBLAS_STATUS_SUCCESS
```

#### gbmv example

```csv
case_name,description,trans,m,n,kl,ku,alpha,a,lda,x,incx,beta,y,incy,seed,expect_result
TC_L0_001,Small square banded matrix,ACLBLAS_OP_N,8,8,2,2,1.5,random,5,random,1,0.8,random,1,20260516,ACLBLAS_STATUS_SUCCESS
```

#### Common column definitions

| Column Name | Type | Description |
|------|------|------|
| case_name | string | Case number (GTest parameter name) |
| description | string | Semantic description (for exotic fill / nullHandle judgment) |
| expect_result | string | Expected return code, with the complete enumeration name such as `ACLBLAS_STATUS_SUCCESS` |
| uplo | string | `ACLBLAS_UPPER` / `ACLBLAS_LOWER` / numeric value |
| trans | string | `ACLBLAS_OP_N` / `T` / `C` |
| m, n, kl, ku | int | Matrix dimensions |
| lda | int | Leading dimension |
| alpha, beta | float | Scalar coefficients |
| incx, incy | int | Vector strides |
| ap, a, x, y | BlasDataFill | Array fill modes: `index`/`random`/`zeros`/`ones`/`nullptr`/`sentinel` |
| seed | uint32 | Random seed (used for `random` fill) |

### 1.4 Project Directory Structure

```text
ops-blas/
  test/
    frame/                          # ST framework common header files (9 .h files, header-only; also containing the shared main)
      csv_loader.h                  # csv_map, ReadMap, GetCasesFromCsv, PrintCaseInfoString, enumeration parsing
      blas_test.h                   # BlasTest<Param> template base class (SetUpTestSuite/TearDownTestSuite)
      fill.h                        # BlasDataFill, makeBlasArray, makeBlasTriangular, makeBlasBanded, makeBlasStrided
      verify.h                      # Verifier accuracy engine
      types.h                       # VerifyConfig, PrecisionMode
      mixed_tolerance.h             # MIXED_TOLERANCE accuracy standard thresholds (per-element max(fixed value, 32*ULP); columns added by #847)
      device.h                      # DeviceBuffer, allocAndCopyToDevice, adjustStridedBase (compatibility with operators of the old style)
      dtype_utils.h                 # dtype tools (bf16/fp8 conversions, etc.)
      npu_event_timer.h             # NPU event timing (performance cases)
      test_main.cpp                 # Shared main() entry (not a header file)
    tpttr/                          # Family directory (family)
      stpttr/                       # API subdirectory (precision variant), with param/golden at this layer
        stpttr_param.h              # StpttrParam (inheriting BlasTestParamBase)
        stpttr_golden.h             # aclblasStpttr_cpu() golden
        arch35/
          stpttr_npu_wrapper.h      # aclblasStpttr_npu() NPU wrapper
          stpttr_test.cpp           # GTest entry
          stpttr_test.csv           # CSV case table
    gbmv/                           # Same as tpttr: API subdirectories nested by precision variant under the family directory
      sgbmv/
      cgbmv/
```

---

### 1.5 Framework Common Header File Description

#### csv_loader.h

Core types and functions:

- `csv_map` — `unordered_map<string, string>`
- `ReadMap(m, key, default)` — safe table lookup
- `GetCasesFromCsv<T>(path)` — CSV → `vector<T>`, calling `T(csv_map)` per row
- `PrintCaseInfoString<T>` — GTest parameter name generation
- `ReplaceFileExtension2Csv(__FILE__)` — automatic CSV path derivation
- `BlasTestParamBase` — param base class (`caseName`, `description`, `expectResult`)
- Enumeration parsing: `parseStatus`, `parseFillMode`, `parseOpTrans`, `parseDiagType`, `parseSideMode`, `parseComputeType`
- Safe numeric parsing: `parseInt`, `parseFloat`, `parseDouble`, `parseUint`

**parseUint safety note**: `std::stoul` returns `unsigned long` (uint64_t on 64-bit systems), and `parseUint` internally checks `val > UINT32_MAX`, returning the default value instead of silently truncating when out of range. uint32 fields such as `random_seed` in the CSV should ensure values within `[0, 4294967295]`.

#### blas_test.h

```cpp
template <typename ParamType>
class BlasTest : public ::testing::TestWithParam<ParamType> {
protected:
    static void SetUpTestSuite() {
        // Global singleton: initialized on first invocation, reused by subsequent invocations
        // aclInit allows ACL_ERROR_REPEAT_INITIALIZE (multi-test-suite scenarios)
        // All ACL calls have ASSERT checks, with clear errors when the environment is abnormal
        // cleanupAcl is registered through std::atexit and released when the process exits
    }
    static void TearDownTestSuite() { /* empty implementation, cleaned up uniformly by atexit */ }
    static aclblasHandle_t handle_;
    static aclrtStream stream_;
};
```

The device ID is controlled by the cmake macro `TEST_DEVICE_ID` (`build.sh --device=N`).

**Multi-test-suite support**: the same test file can contain multiple `TEST_F` and `TEST_P`, and `BlasTest` judges whether it has been initialized through the global handle pointer, avoiding crashes caused by repeated `aclInit/aclFinalize`.

#### fill.h

| Function | Applicable Scenario |
|------|----------|
| `makeBlasArray(size, fill, desc)` | Generic one-dimensional array, with size being int64_t (returning empty for negative values), returning empty for NULLPTR |
| `makeBlasTriangular(n, upper, fill, desc)` | Packed triangular matrix, with n*(n+1)/2 elements |
| `makeBlasBanded(m,n,kl,ku,lda,fill,seed)` | Banded matrix, filling the diagonal region per kl/ku |
| `makeBlasStrided(count,inc,fill,seed)` | Strided vector |

`BlasDataFill` enumeration: `INDEX`, `RANDOM`, `ZEROS`, `ONES`, `NULLPTR`, `SENTINEL`

**desc precedence logic**: `makeBlasArray` and `makeBlasTriangular` first check the keywords in the `desc` parameter (`large`/`neg`/`inf`/`nan`/`extr`), filling per the special mode when matched; the `fill` branch is taken only when not matched. This avoids the waste of filling by fill first and then being overwritten by desc.

---

### 1.6 GTest Parameterized Test Entry

Standard template:

```cpp
class StpttrArch35Test : public BlasTest<StpttrParam> { };

TEST_F(StpttrArch35Test, NullHandle) {
    aclblasStatus_t ret = aclblasStpttr_npu(nullptr, ACLBLAS_LOWER, 5, nullptr, nullptr, 5);
    EXPECT_EQ(ret, ACLBLAS_STATUS_NOT_INITIALIZED);
}

INSTANTIATE_TEST_SUITE_P(
    Stpttr, StpttrArch35Test,
    ::testing::ValuesIn(GetCasesFromCsv<StpttrParam>(ReplaceFileExtension2Csv(__FILE__))),
    PrintCaseInfoString<StpttrParam>);

TEST_P(StpttrArch35Test, CsvDriven) {
    const auto& p = GetParam();

    std::vector<float> apHost = makeBlasTriangular(p.n, p.uplo == ACLBLAS_UPPER, p.ap, p.description);
    std::vector<float> aHost  = makeBlasArray(static_cast<int64_t>(p.lda) * p.n, p.a);

    const float* apPtr = apHost.empty() ? nullptr : apHost.data();
    float*       aPtr  = aHost.empty()  ? nullptr : aHost.data();

    aclblasStatus_t ret = aclblasStpttr_npu(StpttrArch35Test::handle_, p.uplo, p.n, apPtr, aPtr, p.lda);
    EXPECT_EQ(static_cast<int>(ret), static_cast<int>(p.expectResult));
    if (p.expectResult != ACLBLAS_STATUS_SUCCESS) return;

    std::vector<float> golden(aHost.size());
    aclblasStpttr_cpu(StpttrArch35Test::handle_, p.uplo, p.n, apHost.data(), golden.data(), p.lda);

    VerifyConfig cfg;
    cfg.mode = PrecisionMode::EXACT;
    EXPECT_TRUE(Verifier::verifyVector(aPtr, golden.data(), aHost.size(), 1, cfg, p.caseName));
}
```

**Convention**: the null handle is tested separately with `TEST_F` and does not go into the CSV; test files do not write `main()`.

---

### 1.7 Build and Run

`--soc` must be consistent with the real device chip: Atlas A2/A3 uses `ascend910b` / `ascend910_93`, Ascend 950 uses `ascend950`, and Ascend 310P uses `ascend310p`. Without `--soc`, the script compiles by default as `ascend910b3` (arch22), and the arch35-only operators of Ascend 950 are skipped.

The ST test binary links `libops_blas.so`. `source set_env.sh` puts `${ASCEND_HOME_PATH}/lib64` at the front of `LD_LIBRARY_PATH`, while the dynamic loader searches `LD_LIBRARY_PATH` first and then the `RUNPATH` of the binary; if that directory already contains an old library, `--run` loads the old library and may report `undefined symbol`. Put this build directory first before running:

```bash
source <cann>/set_env.sh
cd ops-blas
export LD_LIBRARY_PATH=$(pwd)/build:$(pwd)/out/lib64:$LD_LIBRARY_PATH
bash build.sh --soc=ascend950 --ops=gbmv,stpttr --run              # Default card 0
bash build.sh --soc=ascend950 --ops=gbmv,stpttr --run --device=1   # Specify card 1
```

To verify the deployment process with the run package instead, first execute `bash build.sh --pkg --soc=ascend950 --ops=gbmv,stpttr`, and then execute `./build_out/cann-*-ops-blas_*.run --install --quiet`. Note that the run package contains only the operators specified by `--ops` this time, and will overwrite `libops_blas.so` in the installation directory.

CMake: `ops_blas_add_gtest_tests` automatically discovers `arch35/<op>_test.cpp`, linking `test/frame/test_main.cpp` as the shared entry.

---

## 2 Reference Implementation Comparison

Both parties of cross-environment accuracy re-verification should explicitly use `OPS_BLAS_REFBLAS_MODE=source`: fixed source build and static linking of the reference BLAS.
It is recommended to directly share the reference build artifacts of the same CPU architecture.
This mode stops configuration when the artifact cannot be found, and **does not fall back to system OpenBLAS/BLAS**.
For compatibility with existing projects, the `system` mode is retained when `source` is not selected; that mode is for diagnosis only, and one cannot claim that the reference builds have been unified.

The fixed build scheme is `netlib-3.10.0-flang18.1.8-gcc9.4.0-strict-v1`:

- Source code: the unmodified official release archive of Netlib LAPACK/BLAS `v3.10.0`; containing all standard BLAS and CBLAS APIs.
- Fortran compiler: LLVM Flang **18.1.8**; C compiler: GCC **9.4.0**.
- Both languages use `-O2 -fPIC -fno-fast-math -ffp-contract=off`.
- The static libraries of BLAS, CBLAS, and the Flang runtime are linked into the test program, preventing the runtime from being replaced by the system library search paths.
  This is the build convention of the reference implementation, without modifying the reference source code or test results.

Generate the reference library (without installing or replacing system libraries):

```bash
curl -L https://github.com/Reference-LAPACK/lapack/archive/refs/tags/v3.10.0.tar.gz -o lapack-v3.10.0.tar.gz
python3 scripts/build_reference_blas.py --archive lapack-v3.10.0.tar.gz
# Use the same initialization file together with the original SOC, CANN, and other configuration parameters:
cmake -C third_party/reference-blas/reference-cache.cmake -S . -B build -DBUILD_TEST=ON
```

The script outputs to `third_party/reference-blas` by default, recording the compiler, parameters, and all build commands.
Then configure the project with the original device parameters, setting both `-DOPS_BLAS_REFBLAS_MODE=source`
and `-DOPS_BLAS_REFERENCE_ROOT=/absolute/path/to/third_party/reference-blas`.
The wrapper entries such as `build.sh` can also select the mode and directory through environment variables of the same names.
If the CPU architectures of the re-verification machine and the build machine are the same, you can copy the `include/`, `lib/`, `reference.cmake`,
`reference-cache.cmake`, `reference.json`, and license files in the directory and use them directly; the re-verification machine does not need to build the Fortran reference library again.
The initialization file also sets the existing `REFBLAS_LIB` / `REFBLAS_INCLUDE_DIR`, so existing projects can also bind the same static reference with it.
`REFBLAS_LIB` and `REFBLAS_INCLUDE_DIR` are determined by the build artifacts in this mode, and cannot be switched to system libraries separately.
This convention covers the CBLAS reference linked by the common CMake registration functions; custom golden, separately loaded backends, and LAPACK references are not within this scope.

The `source` mode automatically compiles and executes an independent CPU preflight once during CMake configuration, using the same
`REFBLAS_INCLUDE_DIR` and `REFBLAS_LIB` as the test targets. Multiple test targets in the same configuration share this preflight result,
and reconfiguration checks again, without reusing the pass status of the previous configuration. The preflight does not depend on GTest, CANN, or the NPU,
and does not modify the common `test_main.cpp`, per-operator entries, or operator kernels.

The preflight checks the finite-value results of `cblas_cscal` and `cblas_caxpy` and the classification of fixed Inf inputs.
The source mode fixes the expectation to `nan`, and the environment variable cannot be changed to `recover-inf`;
a missing library, link failure, or probe mismatch all fail the configuration, without falling back to system libraries.
The fixed static reference makes these CBLAS invocations invariant to system BLAS, `LD_LIBRARY_PATH`, or the preloading of other BLAS.

Environments without devices can also perform the independent preflight in advance:

```bash
cmake -S scripts/reference_blas -B build-reference-check \
  -DOPS_BLAS_REFERENCE_ROOT=/absolute/path/to/reference-blas
cat build-reference-check/reference-blas-preflight/report.txt
```

Each preflight saves `build.log`, `run.log`, and `report.txt` in the `reference-blas-preflight/` directory of the current build directory.
The report lists the build identifier, CPU architecture, source origin, C/Fortran compilers, compilation parameters, and the actually linked static library paths,
as well as `nonfinite=nan`, `finite=pass`, and the exit status. The complete commands of the source build are additionally saved in the artifact's `reference.json`.

### Cross-Environment Re-Verification Conventions

The same Netlib version number alone is not enough to confirm the same reference behavior. It is recommended that the re-verifying party publish in advance the build identifier, CPU architecture, and the way to obtain the reference artifacts,
so that participants can reproduce that environment before submitting; both parties retain the reports during re-verification, avoiding environment information being discovered only after failures.
The self-verifying party and the re-verifying party should, before starting the accuracy comparison:

1. Agree on the same reference build identifier and CPU architecture; prefer the same source build artifact, without each recompiling.
2. Both parties configure the actual test project through the `reference-cache.cmake` of that artifact.
   Even after the independent preflight succeeds, the test project must still be configured this way; one cannot only run the probe and let the tests automatically select system libraries.
3. Retain both parties' `report.txt` and the artifact's `reference.json` along with the test logs, checking the build identifier, architecture, compiler,
   parameters, and preflight results. The directories can differ; the same probe results alone do not mean that the behaviors of all reference APIs are the same.
4. If either party uses `system` or the reports are inconsistent, unify the reference artifacts and configuration first, and then compare the accuracy conclusions.

`system` retains the default behavior for compatibility with existing builds, continuing to use the existing `REFBLAS_LIB` / `REFBLAS_INCLUDE_DIR`
or automatic discovery logic, without executing the preflight and without adding test entry dependencies.
The configuration log clearly outputs `Reference BLAS build is NOT fixed`, and one cannot conclude from this that both parties' reference environments have been unified.
This change does not automatically change the re-verification configurations of other teams, and both parties still need to explicitly adopt the same reference artifacts.

If only diagnosing the system reference, you can compile the CPU probe independently (replacing the header file and library paths):

```bash
c++ -std=c++17 -fno-fast-math -ffp-contract=off -I/path/to/include \
  scripts/reference_blas/probe.cpp /path/to/libblas.so -ldl -o reference-blas-probe
OPS_BLAS_REFBLAS_NONFINITE=nan ./reference-blas-probe
```

When `OPS_BLAS_REFBLAS_NONFINITE` is unspecified or set to empty, only the classification is recorded; `recover-inf` can also be selected.
The output contains the reference library path actually loaded by this probe process and the classification of `nan`, `recover-inf`, or `other`.
This diagnosis only reflects the independent process, and does not prove that any other test program selects the same reference library at runtime.

Small-scale probes cannot replace the full accuracy tests. This scheme retains the original golden computation, accuracy thresholds, and NaN/Inf classification comparison rules.

| Item | gbmv | stpttr | strttp |
|------|------|--------|--------|
| param | `gbmv_param.h` | `stpttr_param.h` | `strttp_param.h` |
| CPU golden | `gbmv_golden.h` | `stpttr_golden.h` | `strttp_golden.h` |
| NPU wrapper | `gbmv_npu_wrapper.h` | `stpttr_npu_wrapper.h` | `strttp_npu_wrapper.h` |
| Test entry | `gbmv_test.cpp` | `stpttr_test.cpp` | `strttp_test.cpp` |
| CSV | `gbmv_test.csv` (51 rows) | `stpttr_test.csv` (55 rows) | `strttp_test.csv` (55 rows) |
| Pointer model | device | device | device |
| Accuracy | MIXED_TOLERANCE | EXACT | EXACT |
| Array fill | `makeBlasBanded`/`makeBlasStrided` | `makeBlasTriangular`/`makeBlasArray` | `makeBlasArray` |

---

## 3 ST Development Steps for New Operators

### 3.1 Analyze the API

Read `include/cann_ops_blas.h` to clarify the API signature, parameter order, device pointer conventions, and recommended accuracy mode.

### 3.2 Write `<op>_param.h`

Inherit `BlasTestParamBase`, arrange fields by API parameter order, and use `BlasDataFill` for array parameters.

**Naming convention**: the constructor parameter uses `map` rather than `m`, avoiding conflict with the member variable `m` (matrix row count):

```cpp
struct GbmvParam : public BlasTestParamBase {
    int m = 0;
    int n = 0;
    // ...
    GbmvParam(const csv_map& map) : BlasTestParamBase(map) {
        m = parseInt(ReadMap(map, "m", "0"));
        n = parseInt(ReadMap(map, "n", "0"));
        // ...
    }
};
```

### 3.3 Write `<op>_golden.h` + `<op>_npu_wrapper.h`

- `_golden.h`: signature consistent with the BLAS API, containing parameter validation and CPU computation
- `_npu_wrapper.h`: encapsulates ACL operations, handling nullptr pass-through and `n<=0` cases

### 3.4 Write the CSV + `<op>_test.cpp`

- CSV column names = API parameter names, with the order consistent with the API, and enumeration values written with the complete `ACLBLAS_` prefix
- The test uses the `BlasTest<Param>` fixture, following the 5-step flow
- The null handle is tested separately with `TEST_F`

### 3.5 Add CMakeLists.txt

```cmake
ops_blas_add_gtest_tests(${OPS_BLAS} <op>_test)
```

### 3.6 Build Acceptance

`--soc` must be consistent with the real device (Ascend 950 uses `ascend950`), and let the tests load the library built this time:

```bash
export LD_LIBRARY_PATH=$(pwd)/build:$(pwd)/out/lib64:$LD_LIBRARY_PATH
bash build.sh --soc=<soc> --ops=<op> --run
```

---

## 4 File List (New Operator Delivery)

| File | Required | Description |
|------|------|------|
| `test/<family>/<op>/<op>_param.h` | Yes | Parameter structure |
| `test/<family>/<op>/<op>_golden.h` | Yes | CPU golden |
| `test/<family>/<op>/arch35/<op>_npu_wrapper.h` | Yes | NPU wrapper |
| `test/<family>/<op>/arch35/<op>_test.cpp` | Yes | GTest entry |
| `test/<family>/<op>/arch35/<op>_test.csv` | Yes | CSV case table |
| `test/<family>/<op>/CMakeLists.txt` | Yes | `ops_blas_add_gtest_tests` |
| `blas/<family>/<op>/README.md` | Recommended | Operator description |
