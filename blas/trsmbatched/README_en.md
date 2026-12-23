# Trsmbatched Operator

## Operator Overview

Batched triangular solve, which batch-solves multiple independent triangular linear systems, with the solution matrix X[i] overwriting B[i] in place.

Mathematical expression:

```text
side='L': op(A[i]) * X[i] = alpha * B[i]
side='R': X[i] * op(A[i]) = alpha * B[i]
```

op(A) is determined by the trans parameter; this API distinguishes support scopes by architecture: arch22 supports trans='N' and trans='T', and arch35 supports trans='N', trans='T', and trans='C'. op(A)=A when trans='N', and op(A)=A^T when trans='T'; op(A)=A^H when arch35's trans='C' (equivalent to A^T for real values).

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasStrsmBatched | Single-precision floating-point batched triangular solver |
| [aclblasCtrsmBatched](#aclblasctrsmbatched-complex64-arch35) | Single-precision complex batched triangular solver (Atlas A2/A3: arch22; Ascend 950PR / Ascend 950DT: arch35) |

## Operator Execution APIs

### aclblasStrsmBatched

#### Product Support

| Product | Implementation Support | Verification Status |
|---|---|---|
| Ascend 950PR / Ascend 950DT | Supported (arch35, trans=N/T/C) | Original implementation retained |
| Atlas A3 training/inference series (including Atlas 800I A3) | Supported (arch22, trans=N/T) | All 1200 test items passed |
| Atlas A2 training/inference series (including Atlas 800I A2) | Supported (arch22, trans=N/T) | All 1200 test items passed |

> strsmbatched on Ascend 950PR/Ascend 950DT depends on CANN asc-devkit >= 9.1 (`ASC_DEVKIT_MAJOR >= 9 && ASC_DEVKIT_MINOR >= 1`). On versions earlier than that, this operator is skipped during compilation and running.

#### Function Prototype

```cpp
aclblasStatus_t aclblasStrsmBatched(
    aclblasHandle_t handle,
    aclblasSideMode_t side,
    aclblasFillMode_t uplo,
    aclblasOperation_t trans,
    aclblasDiagType_t diag,
    int m,
    int n,
    const float* alpha,
    const float* const A[],
    int lda,
    float* const B[],
    int ldb,
    int batchCount);
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| side | Input | aclblasSideMode_t | Position of the triangular matrix: ACLBLAS_SIDE_LEFT (A on the left) / ACLBLAS_SIDE_RIGHT (A on the right), Host memory |
| uplo | Input | aclblasFillMode_t | Triangular storage mode: ACLBLAS_UPPER (upper triangle) / ACLBLAS_LOWER (lower triangle), Host memory |
| trans | Input | aclblasOperation_t | Transposition mode: arch22 supports ACLBLAS_OP_N (no transposition) / ACLBLAS_OP_T (transposition); arch35 also supports ACLBLAS_OP_C (conjugate transposition, equivalent to T for real values), Host memory |
| diag | Input | aclblasDiagType_t | Diagonal type: ACLBLAS_NON_UNIT (non-unit diagonal) / ACLBLAS_UNIT (unit diagonal, assumed to be 1 and not accessed), Host memory |
| m | Input | int | Number of rows of B, >= 0, Host memory |
| n | Input | int | Number of columns of B, >= 0, Host memory |
| alpha | Input | const float* | Pointer to the scaling factor; B is zeroed when alpha=0 (without accessing A), Host memory |
| A | Input | const float* const[] | Batched triangular matrix pointer array, with A[i] pointing to the i-th triangular matrix A[i]; A[i] is an (M,M) matrix when side=LEFT and an (N,N) matrix when side=RIGHT, Device memory |
| lda | Input | int | Leading dimension of A[i]. lda >= max(1,M) when side=LEFT, and lda >= max(1,N) when side=RIGHT, Host memory |
| B | Input/Output | float* const[] | Batched right-hand/solution matrix pointer array, with B[i] pointing to the i-th (M,N) matrix, overwritten in place with the solution matrix X[i] on output, Device memory |
| ldb | Input | int | Leading dimension of B[i], ldb >= max(1,M), Host memory |
| batchCount | Input | int | Batch size, >= 0, Host memory. 0 means no batch, being a valid no-op, returning success directly without accessing the A/B pointer arrays (nullptr is allowed); ACLBLAS_STATUS_INVALID_VALUE is returned when < 0 |

#### Constraint Description

- m >= 0 and n >= 0
- batchCount >= 0; batchCount == 0 is a valid no-op (aligned with the cuBLAS batched family convention): scalar parameters (side/uplo/trans/diag/m/n/alpha/batchCount/lda/ldb) are still fully validated, with invalid combinations reporting errors as usual, and only the A/B pointer arrays are not validated or accessed (nullptr is allowed); ACLBLAS_STATUS_SUCCESS is returned directly after validation passes; ACLBLAS_STATUS_INVALID_VALUE is returned when batchCount < 0
- side must be ACLBLAS_SIDE_LEFT or ACLBLAS_SIDE_RIGHT
- uplo must be ACLBLAS_UPPER or ACLBLAS_LOWER
- trans takes values by architecture: arch22 must be ACLBLAS_OP_N or ACLBLAS_OP_T; arch35 must be ACLBLAS_OP_N, ACLBLAS_OP_T, or ACLBLAS_OP_C
- diag must be ACLBLAS_NON_UNIT or ACLBLAS_UNIT
- alpha is not nullptr
- B is not nullptr (when batchCount > 0)
- A is not nullptr (when alpha != 0 and batchCount > 0)
- lda >= max(1, K), where K = (side==LEFT ? m : n)
- ldb >= max(1, m)
- The computation path is selected only by the m/n thresholds (SIMT / Blocked), with no extra alignment requirements on lda/ldb
- Only the FP32 data type is supported
- The temporary workspace requirement of a single invocation is batchCount \* (tempBatchStride + 8192) \* sizeof(float) bytes, where tempBatchStride = align16(m) * align16(n) (unaligned-span scenarios additionally include an alignment re-layout area)
- Constrained by the maximum workspace of the underlying aclblasHandle_t (ACLBLAS_MAX_WORKSPACE_SIZE = 2 GiB), the caller must ensure that the total workspace requirement of a single invocation does not exceed 2 GiB, with ACLBLAS_STATUS_ALLOC_FAILED returned when the upper limit is exceeded. For large sizes combined with super-large batches (for example, combinations exceeding 2 GiB such as m=n>=1024 with batchCount>=1024), it is recommended that the caller invoke in batches by Batch

Edge case handling:

- m = 0 or n = 0 is a valid no-op, returning ACLBLAS_STATUS_SUCCESS directly (without accessing matrix data)
- A is not referenced when alpha = 0, with the logical region of B written directly to zero (without reading old values, so NaN/Inf do not propagate)
- The batches are mutually independent, and B[i] must not overlap; the UNIT diagonal is assumed to be 1 and is not accessed

#### Accuracy Verification

The `MIXED_TOLERANCE` mixed tolerance policy is adopted (aligned with the [open-source accuracy standard for ecosystem operators](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md) §2.1):

| Data Type | rtol | atol | required_matched_ratio | max_abs_error_limit |
|----------|------|------|----------------------|-------------------|
| FLOAT32 | 2^-10 (9.77e-4) | 2^-16 (1.53e-5) | 0.99 | 1e-2 or 32·ULP |

ULP (Unit in the Last Place) denotes the spacing between a given floating-point number and the adjacent representable value.
`max_abs_error_limit` is computed element by element for the output: the error upper limit of the `i`-th element is
`max(1e-2, 32 * ULP(abs(golden[i])))`. Accuracy verification must satisfy the following conditions simultaneously:

- At least 99% of the output elements satisfy `abs(actual[i] - golden[i]) <= atol + rtol * abs(golden[i])`.
- All output elements satisfy `abs(actual[i] - golden[i]) <= max_abs_error_limit[i]`.

#### Invocation Example

The sample code is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

```cpp
#include <cstdio>
#include <memory>

#include "acl/acl.h"
#include "cann_ops_blas.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

class AclContext {
public:
    explicit AclContext(int deviceId) : deviceId_(deviceId) {}

    ~AclContext()
    {
        if (stream_ != nullptr) {
            aclrtDestroyStream(stream_);
            stream_ = nullptr;
        }
        if (deviceSet_) {
            aclrtResetDevice(deviceId_);
            deviceSet_ = false;
        }
        if (aclInited_) {
            aclFinalize();
            aclInited_ = false;
        }
    }

    int Init()
    {
        auto ret = aclInit(nullptr);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        aclInited_ = true;

        ret = aclrtSetDevice(deviceId_);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        deviceSet_ = true;

        ret = aclrtCreateStream(&stream_);
        CHECK_RET(ret == ACL_SUCCESS, return ret);
        return ACL_SUCCESS;
    }

    aclrtStream Stream() const { return stream_; }

private:
    int deviceId_;
    aclrtStream stream_ = nullptr;
    bool aclInited_ = false;
    bool deviceSet_ = false;
};

struct AclrtMemDeleter {
    void operator()(void* ptr) const
    {
        if (ptr != nullptr) {
            aclrtFree(ptr);
        }
    }
};

struct AclblasHandleDeleter {
    void operator()(aclblasHandle_t handle) const
    {
        if (handle != nullptr) {
            aclblasDestroy(handle);
        }
    }
};

int aclblasStrsmBatchedTest(AclContext& ctx)
{
    // 2 batches, each A is 3x3 lower triangular, B is 3x2
    constexpr int batchCount = 2;
    constexpr int m = 3;
    constexpr int n = 2;
    constexpr int lda = m;
    constexpr int ldb = m;
    float alpha = 1.0f;

    // Host data for batch 0: A0 (lower triangular, column-major)
    // A0 = [2  0  0]    B0 = [8  10]
    //      [1  3  0]        [5   7]
    //      [4  2  1]        [6   3]
    float hA0[lda * m] = {2.0f, 1.0f, 4.0f, 0.0f, 3.0f, 2.0f, 0.0f, 0.0f, 1.0f};
    float hB0[ldb * n] = {8.0f, 5.0f, 6.0f, 10.0f, 7.0f, 3.0f};

    // Host data for batch 1: A1 (lower triangular, column-major)
    // A1 = [1  0  0]    B1 = [1  2]
    //      [2  1  0]        [3  4]
    //      [3  2  1]        [5  6]
    float hA1[lda * m] = {1.0f, 2.0f, 3.0f, 0.0f, 1.0f, 2.0f, 0.0f, 0.0f, 1.0f};
    float hB1[ldb * n] = {1.0f, 3.0f, 5.0f, 2.0f, 4.0f, 6.0f};

    size_t aBytes = static_cast<size_t>(lda) * m * sizeof(float);
    size_t bBytes = static_cast<size_t>(ldb) * n * sizeof(float);
    size_t ptrArrayBytes = static_cast<size_t>(batchCount) * sizeof(float*);

    // Allocate Device memory for A0, A1, B0, B1
    void* rawA0 = nullptr;
    auto aclRet = aclrtMalloc(&rawA0, aBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dA0(rawA0);

    void* rawA1 = nullptr;
    aclRet = aclrtMalloc(&rawA1, aBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dA1(rawA1);

    void* rawB0 = nullptr;
    aclRet = aclrtMalloc(&rawB0, bBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dB0(rawB0);

    void* rawB1 = nullptr;
    aclRet = aclrtMalloc(&rawB1, bBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dB1(rawB1);

    // Copy host data to device
    aclRet = aclrtMemcpy(dA0.get(), aBytes, hA0, aBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    aclRet = aclrtMemcpy(dA1.get(), aBytes, hA1, aBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    aclRet = aclrtMemcpy(dB0.get(), bBytes, hB0, bBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    aclRet = aclrtMemcpy(dB1.get(), bBytes, hB1, bBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    // Build the pointer arrays on host, then copy them to device
    float* hAPtrs[batchCount] = {
        static_cast<float*>(dA0.get()),
        static_cast<float*>(dA1.get())
    };
    float* hBPtrs[batchCount] = {
        static_cast<float*>(dB0.get()),
        static_cast<float*>(dB1.get())
    };

    void* rawAPtrArray = nullptr;
    aclRet = aclrtMalloc(&rawAPtrArray, ptrArrayBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dAPtrArray(rawAPtrArray);

    void* rawBPtrArray = nullptr;
    aclRet = aclrtMalloc(&rawBPtrArray, ptrArrayBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dBPtrArray(rawBPtrArray);

    aclRet = aclrtMemcpy(dAPtrArray.get(), ptrArrayBytes, hAPtrs, ptrArrayBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    aclRet = aclrtMemcpy(dBPtrArray.get(), ptrArrayBytes, hBPtrs, ptrArrayBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    // Create the ops-blas handle
    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasHandle_t>::type, AclblasHandleDeleter> handle(rawHandle);

    blasRet = aclblasSetStream(handle.get(), ctx.Stream());
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    // Invoke aclblasStrsmBatched: solve op(A[i]) * X[i] = alpha * B[i]
    blasRet = aclblasStrsmBatched(
        handle.get(),
        ACLBLAS_SIDE_LEFT,
        ACLBLAS_LOWER,
        ACLBLAS_OP_N,
        ACLBLAS_NON_UNIT,
        m, n, &alpha,
        static_cast<const float* const*>(dAPtrArray.get()), lda,
        static_cast<float* const*>(dBPtrArray.get()), ldb,
        batchCount);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    aclRet = aclrtSynchronizeStream(ctx.Stream());
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    // Copy results back to host
    float hResult0[ldb * n] = {};
    float hResult1[ldb * n] = {};
    aclRet = aclrtMemcpy(hResult0, bBytes, dB0.get(), bBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    aclRet = aclrtMemcpy(hResult1, bBytes, dB1.get(), bBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    // Print results
    printf("Batch 0 result:\n");
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            printf("  X[%d,%d] = %f\n", i, j, hResult0[j * ldb + i]);
        }
    }
    printf("Batch 1 result:\n");
    for (int i = 0; i < m; ++i) {
        for (int j = 0; j < n; ++j) {
            printf("  X[%d,%d] = %f\n", i, j, hResult1[j * ldb + i]);
        }
    }

    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasStrsmBatchedTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    return 0;
}
```

## aclblasCtrsmBatched (complex64, arch35)

### Product Support

| Product | Support |
| --- | --- |
| Ascend 950PR / Ascend 950DT | Supported (arch35) |

Verified on the real device on Atlas 950PR / CANN 9.1.0.

The public declaration is located in `include/cann_ops_blas.h`. The parameter order is consistent with the real-valued same family, with the types of alpha/A/B changed to
`aclblasComplex` (float32 real, float32 imag). N/T/C denote the original matrix, transposition, and conjugate transposition respectively.
A/B are device-side pointer arrays, and alpha is a Host scalar; m/n/lda/ldb/batchCount are unified, in column-major order.
LEFT solves op(A)X=alpha B; RIGHT solves X op(A)=alpha B, with B overwritten in place.

Only the specified triangle is accessed, and UNIT does not read the diagonal; alpha=0 does not read the old values of A and B, only clearing the logical B region.
The padding of B is preserved, and the B of each batch must not overlap. No singularity detection, and device alpha is not supported.
Invalid enumerations, negative dimensions or negative leading dimensions, batchCount<1, or a null alpha return INVALID_VALUE;
a null handle returns HANDLE_IS_NULLPTR. After validating the metadata and that alpha is non-null, m/n=0 returns success directly;
in that case, A/B can be null and lda/ldb can be 0, without reading the value of alpha, the arrays, or the matrices.
Non-empty matrices require B to be non-null, with the leading dimensions satisfying the corresponding size lower bounds.
Non-empty dimensions with a non-zero alpha require a non-null A pointer array. B[i] and the actually-read A elements must be located in valid device memory; the data corresponding to the alpha=0 and UNIT implied diagonals is not used.

The implementation is located in `arch35/ctrsmbatched_*`, depending on asc-devkit >= 9.1, coexisting with the real-valued files.
The implementation maintains six files by responsibility: Host (`ctrsmbatched_host.cpp`), small matrices and ordered solving (`ctrsmbatched_kernel.cpp`), UNIT (`ctrsmbatched_unit_kernel.cpp`), Cube (`ctrsmbatched_cube_kernel.cpp`), square pipeline (`ctrsmbatched_square_kernel.cpp`), and shared parameters and basic complex operations (`ctrsmbatched_kernel.h`).
The device entry source files are collected automatically by the existing repository rules, without generating wrapper sources, excluding individual source files, or setting operator-specific compilation options. UNIT and the square entries reuse the private templates in the main entry source file through `CTRSM_BATCHED_SHARED_ONLY`, avoiding repeated instantiation of the main entry and keeping the UB allocations of each entry independent. The effective line counts of the source files are all below 2000, with the shared header below 500.

Small matrices use SIMT transfer, grouped SIMD solving, and DMA write-back; 8/16/32-order square matrices use pipeline transfer for
LEFT / N / NON_UNIT / alpha=1. Larger NON_UNIT uses diagonal block pre-inversion and
Cube updates, with AIV in-place solving when the workspace is insufficient. NON_UNIT applies row scaling to both A/B simultaneously,
reducing reciprocal overflow and underflow caused by extreme diagonals.

UNIT uses the vector-blocked order aligned with OpenBLAS; larger triangular matrices first solve the prefix of up to order 96,
filling subsequent results only when both the real and imaginary parts have propagated to NaN, otherwise performing the complete ordered solving from the unwritten inputs. The initial alpha scaling retains four independent multiplicative roundings, and the blocked updates use FMA in the reference order.
The 8-row micro-blocks of short-matrix LEFT UNIT share the load of the already-solved B between adjacent two rows, and split the wide RHS into
groups of 128 columns for computation; each row retains independent accumulators and the original FMA order.
Panels, micro-blocks, and row scheduling are executed at the scalar layer, with each vector computation range processing only one row or a pair of adjacent rows, avoiding long-jump compilation options; the first-order matrix of UNIT goes through the ordered path that does not read the elements of A.
UNIT does not enter the Cube pipeline and does not allocate inverse matrix growth flags.

Inputs and accumulated results are saved as FLOAT32. The Cube diagonal solving with k<128 disables HF32; the other Cube
solving and updates enable HF32 only when abs(alpha.real)+abs(alpha.imag)≤1.
The Cube workspace is `8*batchCount*kp*(2*kp+rp)` bytes, with kp rounding the triangular order up to 8,
and rp rounding the RHS count up to 16. The handle workspace is reused; the first expansion may synchronize the stream, and asynchronous queuing is used when it is sufficient.
When the user workspace is insufficient, exceeds the limit, or the allocation fails, it falls back to the vector path before modifying B.
The user workspace keeps its original address and ownership, and other runtime errors are returned to the caller.
Cube inputs select DMA packed blocking by the matrix storage direction, using four-row interleaved thread arrangements and
32-byte input padding when transposed. The independent output tile uses two L1 buffers to overlap the loading of the next tile;
L0 and Fixpipe remain serial, with events ensuring that the buffer reads complete before reuse.

The current reference environment is OpenBLAS 0.3.25 / Cooperlake / SINGLE_THREADED; for the build and reference library configuration, see the test description below.
The accuracy thresholds and the original 1000 accuracy and 200 performance cases remain unchanged.
Asynchronous execution errors are checked by the caller at stream synchronization.

[Accuracy and Performance Test Description](../../test/trsmbatched/ctrsmbatched/README_en.md).

## Implementation and Self-Test of Atlas A2/A3 (arch22)

The implementation is located in `arch22/`, using direct invocation of Ascend C kernels and sharing the preceding public API.
All kernels are submitted to the stream bound to the handle. The Host does not read matrix contents or the contents of the A/B pointer arrays; for the synchronization semantics of Device alpha, see below.

In an Ascend Linux environment with Netlib BLAS, LAPACK, and GTest installed, execute from the repository root directory:

```bash
source /usr/local/Ascend/cann/set_env.sh
# When CANN is installed in another directory, use the actual installation path instead: source ${install_path}/cann/set_env.sh
bash build.sh --soc=ascend910b --ops=strsmbatched
# Default smoke test: the first 50 CSV cases and 3 independent API checks
build/test/trsmbatched/strsmbatched/strsmbatched_test
# Full acceptance: explicitly enable the full CSV and supplementary regression, and then filter by accuracy/performance
GSB_FULL_TEST=1 build/test/trsmbatched/strsmbatched/strsmbatched_test --gtest_filter='*-*TC_PF*'
GSB_FULL_TEST=1 build/test/trsmbatched/strsmbatched/strsmbatched_test --gtest_filter='*TC_PF*'
```

A3 is recompiled and re-verified with parameters such as `--soc=ascend910_9382` matching the actual device. The test supports overriding the device number through the
`ASCEND_DEVICE_ID` environment variable.

`test/trsmbatched/strsmbatched/arch22/` retains the full `strsmbatched_test.csv` (1000 accuracy and 200 performance cases).
By default, only `strsmbatched_test_smoke.csv` is loaded, whose content is 51 selected cases for quick pipeline smoke testing;
when `GSB_FULL_TEST=1` is set, the full task CSV is loaded. Both modes retain the independent API checks; passing the smoke test cannot replace full accuracy and performance acceptance.
The workspace is computed as `batchCount * (align16(m) * align16(n) + 8192) * sizeof(float)`, constrained by the 2 GiB handle limit, with `ACLBLAS_STATUS_ALLOC_FAILED` returned when exceeded; for super-large scale combinations, it is recommended to invoke in batches by batch.

## aclblasCtrsmBatched: Atlas A2/A3 (arch22)

### Product Support

| Product | Support |
|------|----------|
| Atlas A2 training/inference series (including Atlas 800I A2) | Supported |
| Atlas A3 training/inference series (including Atlas 800I A3) | Supported |
| Ascend 950PR / 950DT | Uses the existing arch35 implementation |

The API uses the `arch22` Ascend C Kernel direct-invocation implementation.

#### Function Prototype

```cpp
aclblasStatus_t aclblasCtrsmBatched(
    aclblasHandle_t handle, aclblasSideMode_t side, aclblasFillMode_t uplo,
    aclblasOperation_t trans, aclblasDiagType_t diag, int m, int n,
    const aclblasComplex* alpha, const aclblasComplex* const A[], int lda,
    aclblasComplex* const B[], int ldb, int batchCount);
```

Matrices are column-major. Both the real and imaginary parts of `aclblasComplex` are FP32. Matrix pointer arrays and matrix data are stored on the Device.
`alpha` supports Host and Device pointers. When both m and n are greater than 0, the D2H copy of the Device alpha is enqueued into the handle stream,
followed by synchronizing that stream, and then reading the Host scalar. Alpha writes previously enqueued on the same stream complete in order, and the caller needs no pre-synchronization.
The API does not cache the alpha value; only the non-null invocation of a Device alpha requires this stream synchronization.
The solving kernels are still enqueued asynchronously, and the caller accesses the matrix results after synchronizing the stream. Host alpha reads the scalar directly.

- `side=LEFT`: `op(A[i]) * X[i] = alpha * B[i]`, with the triangular matrix order being `m`.
- `side=RIGHT`: `X[i] * op(A[i]) = alpha * B[i]`, with the triangular matrix order being `n`.
- `trans=N/T/C` denote no transposition, transposition, and conjugate transposition respectively.
- The diagonal elements of the triangular matrix are not read when `diag=UNIT`.
- `m,n >= 0`, `batchCount >= 1`, `lda >= max(1, order)`, and `ldb >= max(1, m)`.
- When `alpha=0`, the valid B elements are zeroed without accessing A. The output keeps the padding in the leading dimension.
- The kernel is not launched when `m=0` or `n=0`. The enumerations, the non-negativity of m/n/lda/ldb, a positive batchCount, and non-null alpha are still validated;
  A/B can be null and lda/ldb can be 0, without reading the alpha value or the A/B arrays, and without synchronizing the stream. Both architectures use the same zero-dimension semantics.
- The result overwrites B in place. Parameter errors return the corresponding status codes.

#### Path Design

The path selection depends only on the matrix geometry, layout, scalars, core count, and workspace capacity.
Small square matrices reuse the vector or mixed kernel paths by batch count. Medium matrices use blocked inversion and Cube updates.
Large matrices prefer reusing the blocked inversion path, with the workspace managed by the handle.
The generic scalar and other geometries reuse the triangular solver of `trsv/arch22/ctrsv_generic_kernel.h`, executed per RHS, without needing a workspace.
The 32-order compact left-side non-unit diagonal square matrix reuses the paired Mixed implementation when alpha=1 and trans=N. The extreme-value branches of small batches keep the Netlib multiplication order and full-range division. The remaining inputs with narrow RHS reuse the inversion path; the vector fallback is used when the user workspace is insufficient.
The generic fallback shares the Ctrsv solver. The compile-time `MATRIX_RHS` uses FP32 high/low-bit splitting and error compensation in the column updates, reducing the rounding difference of the A2 non-fused multiplication-accumulation relative to Netlib CTRSM, while retaining its complex imaginary multiplication order. The compensation buffer is located after the complete output index region. Extreme values are still handled by the existing full-range arithmetic; the default template behavior of Ctrsv remains unchanged.
The 8/16-order compact left-side non-unit diagonal square matrices share PlanarSquare when alpha=1 and trans=N. Orders 65–96 and short panels reuse the generic Block path, with the 64-order workspace internally retaining a 32-order diagonal block.
The normal and prefetch Block updates share the solving loop. When the batch is high and the L1 capacity allows, the 32-order blocked path prefetches the coefficients and retains the full RHS. The right-side inversion of orders 4–64 shares one Cube computation: when the batch does not exceed the number of AIC cores, the RHS is packed in rotation within the inversion launch, and then written back directly by the pure Cube Kernel; for the other batches, the Cube reads B directly, merging the real and imaginary parts by Vector within the mixed kernel before writing back. Both right-side layouts share the vector transformation implementation, with the workspace reserving packed inputs or intermediate results by block count. The left side uses the pipelined pure Cube Kernel.

`arch22` is organized as three compilation units and one shared header file:

| File | Responsibility |
|------|------|
| `ctrsmbatched_host.cpp` | Parameter validation, scalar read, workspace, and path selection |
| `ctrsmbatched_kernel.cpp` | Small square matrices, paired mixed, small-order inverse application, and direct RHS paths and their launch functions |
| `ctrsmbatched_block_kernel.cpp` | Grouped inverse, blocked Cube update, generic inverse application, and vector solving and their launch functions |
| `ctrsmbatched_kernel_common.h` | Transfer/synchronization tools, the Planar base class, and constant index templates shared by the two kernel compilation units |

The device implementation divides phase functions by index configuration, data loading, Cube computation, and write-back.
Paired computation, blocked updates, and RHS pipelines share the original buffer and event numbers within a single object respectively.

The small-order high-batch mixed kernel uses FP32 diagonal inverses, FP32 accumulation, and FP32 final output.
The non-diagonal Cube inputs of this path and the L0C-to-L1 intermediate feedback use FP16, with HF32 enabled for the diagonal Cube computation.
The remaining paths use their own data layouts and computation configurations. Small square matrices and blocked inversion reuse the constant index tables, and the arithmetic of the generic fallback is maintained by Ctrsv. Accuracy verification uses Netlib CBLAS as the reference.

[arch22 Test Description](../../test/trsmbatched/ctrsmbatched/README_en.md).
