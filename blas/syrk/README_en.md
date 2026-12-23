# Syrk Operator

## Operator Overview

The Syrk (Symmetric Rank-K Update) operator implements the rank-k update of a symmetric matrix, adding alpha \* op(A) \* op(A)^T to the specified triangular region of the symmetric matrix C.

Mathematical expression:

```text
trans='N': C = alpha * A * A^T + beta * C
trans='T': C = alpha * A^T * A + beta * C
```

A is an N×K (trans='N') or K×N (trans='T') matrix, and C is an N×N symmetric matrix. When uplo='U', only the upper triangular region is updated, and when uplo='L', only the lower triangular region is updated; the other triangle keeps its value semantics unchanged and does not participate in the computation of the uplo triangle (consistent with cuBLAS semantics, with the complete symmetric matrix maintained by the caller according to symmetry). Note that "value semantics unchanged" does not mean "zero access": the scale kernel of ssyrk reads/writes back C in whole 64×64 blocks, and the non-uplo segments of the blocks crossed by the diagonal read the old value of C and write it back identically (semantically unmodified); csyrk strictly accesses only the uplo triangle. See the edge case handling in each API section for details.

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasSsyrk | Single-precision symmetric rank-k update |
| aclblasCsyrk | Single-precision complex symmetric rank-k update |
| aclblasCsyrk3mEx | Single-precision complex symmetric rank-k update based on 3M decomposition, supporting complex-int8 A |

## Operator Execution APIs

### aclblasSsyrk

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

> ssyrk on Ascend 950PR/Ascend 950DT depends on CANN asc-devkit >= 9.1 (`ASC_DEVKIT_MAJOR >= 9 && ASC_DEVKIT_MINOR >= 1`). On versions earlier than that, this operator is skipped during compilation and running.

#### Function Prototype

```cpp
aclblasStatus_t aclblasSsyrk(aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, int n, int k, const float* alpha, const float* A, int lda, const float* beta, float* C, int ldc)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| uplo | Input | aclblasFillMode_t | Update mode of matrix C: ACLBLAS_UPPER(121) updates only the upper triangle or ACLBLAS_LOWER(122) updates only the lower triangle, Host memory |
| trans | Input | aclblasOperation_t | Transposition mode of matrix A: ACLBLAS_OP_N(111) for no transposition, ACLBLAS_OP_T(112) for transposition, or ACLBLAS_OP_C(113) for conjugate transposition (equivalent to OP_T over the real field), Host memory |
| n | Input | int | Order of matrix C, n >= 0, Host memory |
| k | Input | int | Reduction dimension: the number of columns (second dimension) of A when trans='N', and the number of rows (first dimension) of A when trans='T'/'C', k >= 0, Host memory |
| alpha | Input | const float* (FP32) | Scalar multiplier, cannot be nullptr, Host or Device memory (automatically detected by pointer location; alpha and beta must be both Host or both Device) |
| A | Input | const float* (FP32) | Input matrix, with dimensions N×K when trans='N' and K×N when trans='T', Device memory |
| lda | Input | int | Leading dimension of matrix A. lda >= max(1, n) when trans='N', and lda >= max(1, k) when trans='T'/'C', Host memory |
| beta | Input | const float* (FP32) | Scalar multiplier, cannot be nullptr, Host or Device memory (automatically detected by pointer location; alpha and beta must be both Host or both Device) |
| C | Input/Output | float* (FP32) | N×N symmetric matrix, taking the old value as input and the new value as output, Device memory |
| ldc | Input | int | Leading dimension of matrix C, ldc >= max(1, n), Host memory |

#### Constraint Description

- n >= 0 and k >= 0
- uplo is ACLBLAS_UPPER or ACLBLAS_LOWER
- trans is ACLBLAS_OP_N, ACLBLAS_OP_T, or ACLBLAS_OP_C (OP_C is equivalent to OP_T over the real field)
- When the handle is non-null and both n and k are non-negative, ACLBLAS_STATUS_INVALID_VALUE is returned if uplo is not ACLBLAS_UPPER/ACLBLAS_LOWER, or trans is not ACLBLAS_OP_N/ACLBLAS_OP_T/ACLBLAS_OP_C.
- When trans='N': lda >= max(1, n)
- When trans='T' or trans='C': lda >= max(1, k)
- ldc >= max(1, n)
- alpha and beta cannot be nullptr
- A cannot be nullptr (when n > 0 and k > 0)
- C cannot be nullptr (when n > 0). This check is intentionally stricter than cuBLAS: cuBLAS treats C being nullptr as an error only when beta != 0, while this implementation requires it to be non-null whenever n > 0 to keep the error code rule consistent

Edge case handling:

- n = 0 is a valid no-op: parameter validation (including the non-nullness of alpha/beta, leading dimensions, etc.) is still executed, and after validation passes, no computation is started and ACLBLAS_STATUS_SUCCESS is returned directly
- When k = 0 or alpha = 0, the matrix multiplication is skipped and C = beta * C is executed only for the uplo-specified triangle
- When beta = 0, the value of C does not need to be valid (cuBLAS contract "If beta == 0 then C does not have to be a valid input"): the uplo-specified triangle does not read the old value of C for scaling and is written directly as the new value (including all zeros), with its result not depending on the old value of C, and NaN/Inf in the old value of C not entering the result of the uplo triangle; but the C pointer must still be valid (the non-null check when n > 0 is unchanged), and the implementation still reads C—the non-uplo segments of the diagonal crossing 64×64 blocks are written back identically with the original value of C_old (semantically unmodified, with the NaN/Inf of that segment retained in place and not spreading to the uplo triangle)

Workspace description (arch35):

- When launching the matrix multiplication (alpha ≠ 0 and k ≠ 0), the arch35 implementation requires n \* align(n, 8) \* 4 bytes (further aligned up to 32 bytes) of library workspace to stage the intermediate result op(A)·op(A)^T (about 4·n², slightly larger when n is not a multiple of 8); the pure scaling path of alpha = 0 or k = 0 does not apply for this workspace. ACLBLAS_STATUS_ALLOC_FAILED is returned when either case exceeds ACLBLAS_MAX_WORKSPACE_SIZE (2 GiB)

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
#include <vector>

#include "acl/acl.h"
#include "cann_ops_blas.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)
// Note: The sample code uses printf for demonstration convenience; production code should use dlog (OP_LOGE/OP_LOGI/OP_LOGD)

class AclContext {
public:
    explicit AclContext(int32_t deviceId) : deviceId_(deviceId) {}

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
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
        aclInited_ = true;

        ret = aclrtSetDevice(deviceId_);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
        deviceSet_ = true;

        ret = aclrtCreateStream(&stream_);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
        return ACL_SUCCESS;
    }

    aclrtStream Stream() const { return stream_; }

private:
    int32_t deviceId_;
    aclrtStream stream_ = nullptr;
    bool aclInited_ = false;
    bool deviceSet_ = false;
};

struct BlasHandleDeleter {
    void operator()(aclblasHandle_t h) const { aclblasDestroy(h); }
};

int aclblasSsyrkTest(AclContext& ctx)
{
    aclrtStream stream = ctx.Stream();

    // 1. Create the ops-blas handle
    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCreate failed. ERROR: %d\n", blasRet);
              return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasHandle_t>::type, BlasHandleDeleter> handlePtr(rawHandle);

    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handlePtr.get()), stream);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSetStream failed. ERROR: %d\n", blasRet);
              return blasRet);

    // 2. Prepare Host data
    // A is an N×K column-major matrix (trans='N'): A = [[1, 2], [3, 4]]
    // Column-major storage: [1, 3, 2, 4]
    constexpr int n = 2;
    constexpr int k = 2;
    constexpr int lda = n;
    constexpr int ldc = n;
    std::vector<float> hA = {1.0f, 3.0f, 2.0f, 4.0f};
    std::vector<float> hC(n * n, 0.0f);
    float alpha = 1.0f;
    float beta = 0.0f;

    // 3. Allocate Device memory and copy data
    constexpr size_t aSize = n * k * sizeof(float);
    constexpr size_t cSize = n * n * sizeof(float);

    void* rawA = nullptr;
    aclError aclRet = aclrtMalloc(&rawA, aSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for A failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dAPtr(rawA, aclrtFree);

    void* rawC = nullptr;
    aclRet = aclrtMalloc(&rawC, cSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for C failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dCPtr(rawC, aclrtFree);

    void* rawAlpha = nullptr;
    aclRet = aclrtMalloc(&rawAlpha, sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for alpha failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dAlphaPtr(rawAlpha, aclrtFree);

    void* rawBeta = nullptr;
    aclRet = aclrtMalloc(&rawBeta, sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for beta failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dBetaPtr(rawBeta, aclrtFree);

    aclRet = aclrtMemcpy(dAPtr.get(), aSize, hA.data(), aSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for A failed. ERROR: %d\n", aclRet); return aclRet);

    aclRet = aclrtMemcpy(dCPtr.get(), cSize, hC.data(), cSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for C failed. ERROR: %d\n", aclRet); return aclRet);

    aclRet = aclrtMemcpy(dAlphaPtr.get(), sizeof(float), &alpha, sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for alpha failed. ERROR: %d\n", aclRet); return aclRet);

    aclRet = aclrtMemcpy(dBetaPtr.get(), sizeof(float), &beta, sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for beta failed. ERROR: %d\n", aclRet); return aclRet);

    // 4. Invoke aclblasSsyrk
    // The complete mathematical result is A * A^T = [[5,11],[11,25]].
    // When uplo=LOWER, the API updates only the lower triangle of C; here C[0][1] still keeps the input old value 0.
    blasRet = aclblasSsyrk(
        static_cast<aclblasHandle_t>(handlePtr.get()), ACLBLAS_LOWER, ACLBLAS_OP_N,
        n, k,
        static_cast<const float*>(dAlphaPtr.get()),
        static_cast<const float*>(dAPtr.get()), lda,
        static_cast<const float*>(dBetaPtr.get()),
        static_cast<float*>(dCPtr.get()), ldc);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSsyrk failed. ERROR: %d\n", blasRet);
              return blasRet);

    // 5. Synchronize and wait for the task execution to complete
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    // 6. Copy the result from the Device back to the Host and print it
    std::vector<float> cResult(n * n, 0.0f);
    aclRet = aclrtMemcpy(cResult.data(), cSize, dCPtr.get(), cSize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy result failed. ERROR: %d\n", aclRet); return aclRet);
    // Mirror the computed lower triangle in the Host copy only when a complete symmetric matrix is needed.
    for (int column = 1; column < n; column++) {
        for (int row = 0; row < column; row++) {
            cResult[column * ldc + row] = cResult[row * ldc + column];
        }
    }
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            LOG_PRINT("C[%d][%d] = %f\n", i, j, cResult[j * ldc + i]);
        }
    }

    LOG_PRINT("aclblasSsyrk test passed\n");
    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasSsyrkTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasSsyrkTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

### aclblasCsyrk3mEx

#### Product Support

- Ascend 950PR: supported (arch35 implementation, CANN 9.1.0 or later)
- Atlas A2/A3 training and inference products: not supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasCsyrk3mEx(
    aclblasHandle_t handle,
    aclblasFillMode_t uplo,
    aclblasOperation_t trans,
    int n, int k,
    const aclblasComplex* alpha,
    const void* A, aclDataType Atype, int lda,
    const aclblasComplex* beta,
    aclblasComplex* C, aclDataType Ctype, int ldc);
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream |
| uplo | Input | aclblasFillMode_t | `ACLBLAS_UPPER` or `ACLBLAS_LOWER`; only the specified triangle is updated |
| trans | Input | aclblasOperation_t | `ACLBLAS_OP_N`, `ACLBLAS_OP_T`, or `ACLBLAS_OP_C`; under symmetric semantics, OP_C is equivalent to OP_T without conjugation |
| n and k | Input | int | Order of C and rank-k reduction length, both not less than 0 |
| alpha and beta | Input | const aclblasComplex* | COMPLEX64 complex scalars, which can be Host or Device pointers |
| A | Input | const void* | COMPLEX64 or complex-int8 Device matrix |
| Atype | Input | aclDataType | `ACL_COMPLEX64` or `ACL_INT8` |
| lda | Input | int | Not less than max(1,n) when trans=N; otherwise not less than max(1,k) |
| C | Input/Output | aclblasComplex* | COMPLEX64 symmetric matrix; the specified triangle is updated in place |
| Ctype | Input | aclDataType | Only `ACL_COMPLEX64` is supported |
| ldc | Input | int | Not less than max(1,n) |

`ACL_INT8` is interpreted as complex-int8, where each complex element consists of 2 interleaved bytes of `(int8 real, int8 imag)`.

#### Constraint Description

- Only the triangle specified by `uplo` is read and written; the symmetric semantics are `C=C^T`, and the imaginary parts of diagonal elements are preserved.
- When `trans=N`, `A*A^T` is computed; when `trans=T/C`, `A^T*A` is computed, and OP_C does not conjugate.
- n=0 is a no-op; when k=0, or alpha=0 and beta=1, a quick return is performed; otherwise, only `C=beta*C` of the specified triangle is executed.
- The old C is not read when beta=0.
- The three real matrix multiplications use the 3M formula `P0=Ar*Ar^T`, `P1=Ai*Ai^T`, and `P2=(Ar+Ai)(Ar+Ai)^T`, and are completed within a single 3M GEMM kernel launch.
- A and C are described by the caller as column-major layout with a leading dimension; the API does not interpret arbitrary strides or broadcasting.

### aclblasCsyrk

#### Product Support

- Ascend 950PR / Ascend 950DT: supported (arch35 implementation)
- Atlas A2 training products / Atlas A2 inference products: supported (arch22 implementation)
- Atlas A3 training products / Atlas A3 inference products: supported (arch22 implementation)

> The current build configuration selects `arch22/` for `ascend910_93*` (packaging identifier A3); `arch22/` is also used for Atlas A2, and `arch35/` for Ascend 950PR.
> Both have the same API signature, but the value domain of `trans` differs; see the "Constraint Description" below.

#### Function Prototype

```cpp
aclblasStatus_t aclblasCsyrk(aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, int n, int k, const aclblasComplex* alpha, const aclblasComplex* A, int lda, const aclblasComplex* beta, aclblasComplex* C, int ldc)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| uplo | Input | aclblasFillMode_t | Update mode of matrix C: ACLBLAS_UPPER(121) updates only the upper triangle or ACLBLAS_LOWER(122) updates only the lower triangle, Host memory |
| trans | Input | aclblasOperation_t | Transposition mode of matrix A: ACLBLAS_OP_N(111) for no transposition, ACLBLAS_OP_T(112) for ordinary transposition; `ACLBLAS_OP_C`(113) is accepted only by arch35 (this operator is symmetric (non-Hermitian), with OP_C not conjugating and treated as equivalent to OP_T), Host memory |
| n | Input | int | Order of matrix C, n >= 0, Host memory |
| k | Input | int | Second dimension of matrix A (the number of columns of A when trans='N', and the number of rows of A when trans='T'/'C'), k >= 0, Host memory |
| alpha | Input | const aclblasComplex* (complex64) | Complex scalar multiplier, cannot be nullptr; arch22 requires Device memory, and arch35 supports Host or Device memory (must be on the same side as beta) |
| A | Input | const aclblasComplex* (complex64) | Input matrix, with dimensions N×K when trans='N' and K×N when trans='T'/'C', Device memory |
| lda | Input | int | Leading dimension of matrix A. lda >= max(1, n) when trans='N', and lda >= max(1, k) when trans='T'/'C', Host memory |
| beta | Input | const aclblasComplex* (complex64) | Complex scalar multiplier, cannot be nullptr; arch22 requires Device memory, and arch35 supports Host or Device memory (must be on the same side as alpha) |
| C | Input/Output | aclblasComplex* (complex64) | N×N symmetric (non-Hermitian) complex matrix, taking the old value as input and the new value as output, with only the uplo-referenced triangle updated, the other triangle not accessed and implied by symmetry, Device memory |
| ldc | Input | int | Leading dimension of matrix C, ldc >= max(1, n), Host memory |

#### Constraint Description

- n >= 0 and k >= 0
- uplo is ACLBLAS_UPPER or ACLBLAS_LOWER
- trans is ACLBLAS_OP_N or ACLBLAS_OP_T; `ACLBLAS_OP_C` is equivalent to OP_T (no conjugation) on arch35 and is accepted, and returns `ACLBLAS_STATUS_INVALID_ENUM` on arch22
- When the handle is non-null and both n and k are non-negative, ACLBLAS_STATUS_INVALID_ENUM is returned on both arch22 and arch35 if uplo is not ACLBLAS_UPPER/ACLBLAS_LOWER, or trans is not ACLBLAS_OP_N/ACLBLAS_OP_T/ACLBLAS_OP_C.
- When trans='N': lda >= max(1, n)
- When trans='T'/'C': lda >= max(1, k)
- ldc >= max(1, n)
- alpha and beta cannot be nullptr
- A cannot be nullptr (when n > 0 and k > 0)
- C cannot be nullptr (when n > 0)
- n = 0 is a valid no-op; C = beta*C is executed only for the referenced triangle when alpha=(0,0) or k=0 with beta≠(1,0)
- Both alpha and beta are complex, and the merging phase scales by complex multiplication
- The output C is **symmetric** (non-Hermitian): C\[i\]\[j\] = C\[j\]\[i\], with **the diagonal imaginary parts not zero** and carrying valid information—this is the point most easily confused with cherk
- A and C are Device memory stored as column-major complex64 (`aclblasComplex`, that is, an fp32 real part + fp32 imaginary part)
- Inside the operator, the library workspace is applied for to stage the split real-valued matrices and GEMM intermediate results; when it exceeds `ACLBLAS_MAX_WORKSPACE_SIZE` (2 GiB), `ACLBLAS_STATUS_ALLOC_FAILED` is returned with the required byte count given in the log

#### Invocation Example

The sample code is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

```cpp
#include <cstdio>
#include <memory>
#include <vector>

#include "acl/acl.h"
#include "cann_ops_blas.h"

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)
// Note: The sample code uses printf for demonstration convenience; production code should use dlog (OP_LOGE/OP_LOGI/OP_LOGD)

class AclContext {
public:
    explicit AclContext(int32_t deviceId) : deviceId_(deviceId) {}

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
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
        aclInited_ = true;

        ret = aclrtSetDevice(deviceId_);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
        deviceSet_ = true;

        ret = aclrtCreateStream(&stream_);
        CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
        return ACL_SUCCESS;
    }

    aclrtStream Stream() const { return stream_; }

private:
    int32_t deviceId_;
    aclrtStream stream_ = nullptr;
    bool aclInited_ = false;
    bool deviceSet_ = false;
};

struct BlasHandleDeleter {
    void operator()(aclblasHandle_t h) const { aclblasDestroy(h); }
};

int aclblasCsyrkTest(AclContext& ctx)
{
    aclrtStream stream = ctx.Stream();

    // 1. Create the ops-blas handle
    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCreate failed. ERROR: %d\n", blasRet);
              return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasHandle_t>::type, BlasHandleDeleter> handlePtr(rawHandle);

    blasRet = aclblasSetStream(handlePtr.get(), stream);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSetStream failed. ERROR: %d\n", blasRet);
              return blasRet);

    // 2. Prepare Host data
    // A is an N×K column-major complex matrix (trans='N'): A = [[1+1i, 2+0i], [3+0i, 4+0i]]
    // Column-major storage: col0 = [1+1i, 3+0i], col1 = [2+0i, 4+0i]
    constexpr int n = 2;
    constexpr int k = 2;
    constexpr int lda = n;
    constexpr int ldc = n;
    std::vector<aclblasComplex> hA = {{1.0f, 1.0f}, {3.0f, 0.0f}, {2.0f, 0.0f}, {4.0f, 0.0f}};
    std::vector<aclblasComplex> hC(n * n, {0.0f, 0.0f});
    aclblasComplex alpha = {1.0f, 0.0f};  // Both alpha and beta are complex
    aclblasComplex beta = {0.0f, 0.0f};

    // 3. Allocate Device memory and copy data
    constexpr size_t aSize = n * k * sizeof(aclblasComplex);
    constexpr size_t cSize = n * n * sizeof(aclblasComplex);

    void* rawA = nullptr;
    aclError aclRet = aclrtMalloc(&rawA, aSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for A failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dAPtr(rawA, aclrtFree);

    void* rawC = nullptr;
    aclRet = aclrtMalloc(&rawC, cSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for C failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dCPtr(rawC, aclrtFree);

    void* rawAlpha = nullptr;
    aclRet = aclrtMalloc(&rawAlpha, sizeof(aclblasComplex), ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for alpha failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dAlphaPtr(rawAlpha, aclrtFree);

    void* rawBeta = nullptr;
    aclRet = aclrtMalloc(&rawBeta, sizeof(aclblasComplex), ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for beta failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dBetaPtr(rawBeta, aclrtFree);

    aclRet = aclrtMemcpy(dAPtr.get(), aSize, hA.data(), aSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for A failed. ERROR: %d\n", aclRet); return aclRet);

    aclRet = aclrtMemcpy(dCPtr.get(), cSize, hC.data(), cSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for C failed. ERROR: %d\n", aclRet); return aclRet);

    aclRet = aclrtMemcpy(dAlphaPtr.get(), sizeof(aclblasComplex), &alpha, sizeof(aclblasComplex), ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for alpha failed. ERROR: %d\n", aclRet); return aclRet);

    aclRet = aclrtMemcpy(dBetaPtr.get(), sizeof(aclblasComplex), &beta, sizeof(aclblasComplex), ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for beta failed. ERROR: %d\n", aclRet); return aclRet);

    // 4. Invoke aclblasCsyrk
    // Compute C = alpha * A * A^T + beta * C (trans='N', uplo=LOWER)
    // Note that it is the ordinary transposition A^T rather than the conjugate transposition: A^T = [[1+1i, 3+0i], [2+0i, 4+0i]]
    // The complete mathematical result is A * A^T = [[4+2i, 11+3i], [11+3i, 25+0i]].
    // When uplo=LOWER, the API updates only the lower triangle of C; here C[0][1] still keeps the input old value 0.
    // The symmetry does not take the conjugate; the computed C[0][0] has an imaginary part of 2.
    blasRet = aclblasCsyrk(
        handlePtr.get(), ACLBLAS_LOWER, ACLBLAS_OP_N,
        n, k,
        static_cast<const aclblasComplex*>(dAlphaPtr.get()),
        static_cast<const aclblasComplex*>(dAPtr.get()), lda,
        static_cast<const aclblasComplex*>(dBetaPtr.get()),
        static_cast<aclblasComplex*>(dCPtr.get()), ldc);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCsyrk failed. ERROR: %d\n", blasRet);
              return blasRet);

    // 5. Synchronize and wait for the task execution to complete
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    // 6. Copy the result from the Device back to the Host and print it
    std::vector<aclblasComplex> cResult(n * n, {0.0f, 0.0f});
    aclRet = aclrtMemcpy(cResult.data(), cSize, dCPtr.get(), cSize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy result failed. ERROR: %d\n", aclRet); return aclRet);
    // Mirror the computed lower triangle in the Host copy only when a complete symmetric matrix is needed.
    for (int column = 1; column < n; column++) {
        for (int row = 0; row < column; row++) {
            cResult[column * ldc + row] = cResult[row * ldc + column];
        }
    }
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            aclblasComplex val = cResult[static_cast<size_t>(j) * ldc + i];
            LOG_PRINT("C[%d][%d] = %.4f + %.4fi\n", i, j, static_cast<double>(val.real), static_cast<double>(val.imag));
        }
    }

    LOG_PRINT("aclblasCsyrk test passed\n");
    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasCsyrkTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasCsyrkTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

## aclblasCsyrkEx (Atlas 950PR / arch35)

- **Function description**: column-major single-precision complex symmetric matrix rank-k update extension API `C = alpha * op(A) * op(A)^T + beta * C` (`OP_C` is equivalent to `OP_T`, without conjugation; the diagonal imaginary parts are retained and not zeroed; only the triangle specified by `uplo` is read and written).
- **Supported data type combinations**:
  - `(Atype=ACL_COMPLEX64, Ctype=ACL_COMPLEX64)`
  - `(Atype=ACL_INT8, Ctype=ACL_COMPLEX64)` (`A` is an interleaved 2-byte complex-int8, corresponding to `CUDA_C_8I`)
- **Supported products**: Atlas 950PR (`ascend950` / `arch35`).
- **Self-test entry**: `test/syrk/csyrk_ex/arch35/csyrk_ex_test.cpp` (`bash build.sh --soc=ascend950 --ops=csyrk_ex`).
