# Herk Operator

## Operator Overview

The Herk (Single-precision Complex Hermitian Rank-K Update) operator implements the rank-k update of a single-precision complex Hermitian matrix, adding alpha \* op(A) \* op(A)^H to the specified triangular region of the Hermitian matrix C. alpha and beta are real-valued scalars, A is a complex matrix, and C is a Hermitian complex matrix.

Mathematical expression:

```text
trans='N': C = alpha * A * A^H + beta * C
trans='C': C = alpha * A^H * A + beta * C
```

A^H is the conjugate transpose of A, that is, A^H\[i\]\[j\] = conj(A\[j\]\[i\]); A is an N×K (trans='N') or K×N (trans='C') complex matrix, and C is an N×N Hermitian complex matrix. When uplo='U', only the upper triangular region is updated, and when uplo='L', only the lower triangular region is updated, with the other half unchanged. C satisfies the Hermitian property: C\[i\]\[j\] = conj(C\[j\]\[i\]), with the imaginary parts of diagonal elements being zero.

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasCherk | Single-precision complex Hermitian rank-k update |
| aclblasCherkEx | Hermitian rank-k update on 950PR, supporting complex64 and complex-int8 inputs |
| aclblasCherk3mEx | 3M Hermitian rank-k update on 950PR, supporting interleaved complex-int8 and complex64 inputs |

## Operator Execution APIs

### aclblasCherk

#### Product Support

| Product | Supported |
|------|----------|
| Ascend 950PR / Ascend 950DT | Yes |
| Atlas A3 training products / Atlas A3 inference products | Yes |
| Atlas A2 training products / Atlas A2 inference products | Yes |

Ascend 950PR/Ascend 950DT uses the `arch35` implementation; Atlas A2 (Ascend 910B) and
Atlas A3 (Ascend 910_93) use the `arch22` implementation. arch35 depends on CANN asc-devkit >= 9.1
(`ASC_DEVKIT_MAJOR >= 9 && ASC_DEVKIT_MINOR >= 1`).

#### Function Prototype

```cpp
aclblasStatus_t aclblasCherk(aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, int n, int k, const float* alpha, const aclblasComplex* A, int lda, const float* beta, aclblasComplex* C, int ldc)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| uplo | Input | aclblasFillMode_t | Storage mode of matrix C: ACLBLAS_UPPER(121) updates only the upper triangle, or ACLBLAS_LOWER(122) updates only the lower triangle, Host memory |
| trans | Input | aclblasOperation_t | Transposition mode of matrix A: ACLBLAS_OP_N(111) for no transposition or ACLBLAS_OP_C(113) for conjugate transposition (computing A^H), Host memory |
| n | Input | int | Order of matrix C, n >= 0, Host memory |
| k | Input | int | Reduction dimension: the number of columns (second dimension) of A when trans='N', and the number of rows (first dimension) of A when trans='C', k >= 0, Host memory |
| alpha | Input | const float* (FP32) | Real-valued scalar multiplier, cannot be nullptr, Host or Device memory (automatically detected by pointer location; alpha and beta must be both Host or both Device) |
| A | Input | const aclblasComplex* (complex FP32) | Input complex matrix, with dimensions N×K when trans='N' and K×N when trans='C', Device memory |
| lda | Input | int | Leading dimension of matrix A. lda >= max(1, n) when trans='N', and lda >= max(1, k) when trans='C', Host memory |
| beta | Input | const float* (FP32) | Real-valued scalar multiplier, cannot be nullptr, Host or Device memory (automatically detected by pointer location; alpha and beta must be both Host or both Device) |
| C | Input/Output | aclblasComplex* (complex FP32) | N×N Hermitian complex matrix, taking the old value as input and the new value as output, with only the triangular region specified by uplo updated, Device memory |
| ldc | Input | int | Leading dimension of matrix C, ldc >= max(1, n), Host memory |

#### Constraint Description

- n >= 0 and k >= 0
- uplo is ACLBLAS_UPPER or ACLBLAS_LOWER; an invalid value returns ACLBLAS_STATUS_INVALID_ENUM in the arch22 implementation and ACLBLAS_STATUS_INVALID_VALUE in the arch35 implementation
- trans is ACLBLAS_OP_N or ACLBLAS_OP_C (aligned with the netlib/formula rule; the HERK formula defines only the A and A^H paths; OP_T listed in the error conditions table of the cuBLAS documentation is a templated remnant; OP_T passed to arch22 returns ACLBLAS_STATUS_INVALID_ENUM, and arch35 returns ACLBLAS_STATUS_INVALID_VALUE)
- When trans='N': lda >= max(1, n)
- When trans='C': lda >= max(1, k)
- ldc >= max(1, n)
- alpha and beta cannot be nullptr
- A cannot be nullptr (when n > 0 and k > 0)
- C cannot be nullptr (when n > 0). This check is intentionally stricter than cuBLAS: cuBLAS treats C being nullptr as an error only when beta != 0, while this implementation requires it to be non-null whenever n > 0 to keep the error code rule consistent
- alpha and beta are real values (float), scaling the real and imaginary parts of complex C respectively
- Only the specified triangle is updated, with the diagonal imaginary parts forcibly set to zero (both the main path and the C=beta*C path with alpha=0/k=0 behave this way). The other triangle and leading-dimension padding keep their original values (value semantics unchanged; in the implementation, when uplo='L', the non-uplo (strictly upper) segment of the diagonal block is written back identically with the old value of C, and when uplo='U', the non-uplo segment is not written out; the C block is always read in—even with beta=0, for scaling and LOWER restoration)
- The API dispatches computation tasks on the stream bound to the handle. The arch22 implementation itself does not perform Device or stream synchronization (alpha/beta are read directly from Device memory by the kernel); the arch35 implementation needs to obtain the true values of the alpha/beta scalars on the host side (Host scalars are dereferenced directly; Device scalars go through two D2H asynchronous copies followed by one stream synchronization), so invocations with n > 0 using Device scalars include one stream synchronization inside the library (Host scalars and n = 0 return directly, with no synchronization). Beyond this, there is no other synchronization

Edge case handling:

- n = 0 is a valid no-op: parameter validation (including the non-nullness of alpha/beta and leading dimensions) is still executed, and after validation passes, no computation is started and ACLBLAS_STATUS_SUCCESS is returned directly
- When alpha=0 or k=0, and beta=1, the call returns directly and C is kept entirely unchanged (including the diagonal imaginary parts; in-family difference note: cher2k also quick-returns without writing C; cherkx has no quick return, always rewrites the uplo triangle, and always clears the diagonal imaginary parts. See their respective READMEs)
- When alpha=0 or k=0, and beta is neither 0 nor 1, C = beta \* C is executed only for the uplo-specified triangle, with the diagonal imaginary parts set to zero (netlib semantics: C(J,J) = beta*REAL(C(J,J)))
- When beta = 0, the value of C does not need to be valid (cuBLAS contract "If beta == 0 then C does not have to be a valid input"): the uplo-specified triangle does not read the old value of C for scaling and is written directly as the new value (including all zeros), so NaN/Inf in the old value of C does not enter the result of the uplo triangle; but the C pointer must still be valid (the non-null check when n > 0 is unchanged), and the C block is still read in—when uplo='L', the non-uplo (strictly upper) segment of the diagonal block is written back identically with the old value of C (semantically unmodified, with NaN/Inf retained in place and not spreading)

Workspace description (arch35):

- The arch35 implementation requires about 8·n·k + 16·n² bytes of library workspace (A real/imaginary split cache 2×4·n·k and 4 GEMM intermediate results 4×4·n²); when it exceeds ACLBLAS_MAX_WORKSPACE_SIZE (2 GiB), ACLBLAS_STATUS_ALLOC_FAILED is returned

#### Accuracy Verification

The `MIXED_TOLERANCE` mixed tolerance policy is adopted (aligned with the [open-source accuracy standard for ecosystem operators](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md) §2.1). The complex64 output is split into real/imaginary parts and verified separately according to the FP32 rule:

| Data Type | rtol | atol | required_matched_ratio | max_abs_error_limit |
|----------|------|------|----------------------|-------------------|
| COMPLEX64 (real/imaginary parts verified separately per the FP32 rule) | 2^-10 (9.77e-4) | 2^-16 (1.53e-5) | 0.99 | 1e-2 or 32·ULP |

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

int aclblasCherkTest(AclContext& ctx)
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
    float alpha = 1.0f;
    float beta = 0.0f;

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

    // 4. Invoke aclblasCherk
    // Compute C = 1.0 * A * A^H + 0.0 * C (trans='N', uplo=LOWER)
    // A^H = [[1-1i, 3+0i], [2+0i, 4+0i]]
    // A * A^H = [[6, 11+3i], [11-3i, 25]]
    // The complete mathematical Hermitian result is [[6, 11+3i], [11-3i, 25]].
    // When uplo=LOWER, the API updates only the lower triangle of C; here C[0][1] still keeps the input old value 0.
    // The computed diagonal imaginary parts are zero; the upper triangle of the complete matrix needs to be obtained by the caller taking the conjugate of the lower triangle.
    blasRet = aclblasCherk(
        handlePtr.get(), ACLBLAS_LOWER, ACLBLAS_OP_N,
        n, k,
        static_cast<const float*>(dAlphaPtr.get()),
        static_cast<const aclblasComplex*>(dAPtr.get()), lda,
        static_cast<const float*>(dBetaPtr.get()),
        static_cast<aclblasComplex*>(dCPtr.get()), ldc);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCherk failed. ERROR: %d\n", blasRet);
              return blasRet);

    // 5. Synchronize and wait for the task execution to complete
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    // 6. Copy the result from the Device back to the Host and print it
    std::vector<aclblasComplex> cResult(n * n, {0.0f, 0.0f});
    aclRet = aclrtMemcpy(cResult.data(), cSize, dCPtr.get(), cSize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy result failed. ERROR: %d\n", aclRet); return aclRet);
    // Conjugate the lower triangle of the Host copy to the upper triangle only when a complete Hermitian matrix is needed.
    for (int column = 1; column < n; column++) {
        for (int row = 0; row < column; row++) {
            const aclblasComplex lower = cResult[row * ldc + column];
            cResult[column * ldc + row].real = lower.real;
            cResult[column * ldc + row].imag = -lower.imag;
        }
    }
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            aclblasComplex val = cResult[static_cast<size_t>(j) * ldc + i];
            LOG_PRINT("C[%d][%d] = %.4f + %.4fi\n", i, j, static_cast<double>(val.real), static_cast<double>(val.imag));
        }
    }

    LOG_PRINT("aclblasCherk test passed\n");
    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasCherkTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasCherkTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

## aclblasCherk3mEx

Supports Ascend 950PR (arch35), using the stream bound to the handle. Both A and C are stored in column-major order, with leading dimensions counted in complex elements. A supports `ACL_COMPLEX64` and `ACL_INT8` (one signed byte each for the real and imaginary parts), and C uses `ACL_COMPLEX64`. alpha and beta are FP32 real-valued scalars, which can reside on the host or device.

Let X be A (OP_N) or the conjugate transpose of A (OP_C). The operator writes alpha·X·Xᴴ + beta·C in place into the triangle specified by uplo, and clears the diagonal imaginary parts during normal write-back. OP_T returns INVALID_ENUM. It returns directly when n=0, only processes beta scaling when k=0 or alpha=0, and returns directly when beta=1. The old C is ignored when beta=0. For the API signature, see `include/cann_ops_blas.h`.

## aclblasCherkEx

This API is for Ascend 950PR (arch35) and requires CANN 9.1.0 or later. Input A supports
`ACL_COMPLEX64` and `ACL_INT8`, and output C uses `ACL_COMPLEX64`. When `ACL_INT8`
is used, the caller stores the real and imaginary parts of A according to `aclblasComplex8I`, with each complex number occupying two bytes.
`lda` and `ldc` are counted in complex elements. The scalars `alpha` and `beta` are FP32, supporting Host and Device pointers.

```cpp
aclblasStatus_t aclblasCherkEx(
    aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, int n, int k,
    const float* alpha, const void* A, aclDataType Atype, int lda, const float* beta,
    aclblasComplex* C, aclDataType Ctype, int ldc);
```

`ACLBLAS_OP_N` computes $C = \alpha A A^H + \beta C$, and `ACLBLAS_OP_C` computes
$C = \alpha A^H A + \beta C$. `ACLBLAS_OP_T` returns `ACLBLAS_STATUS_INVALID_ENUM`.
The operator writes only the specified triangle, with the diagonal imaginary parts written as zero during the update. It returns after the structural parameter check when `n=0`.
A can be null when `alpha=0` or `k=0`; in that case, if `beta=1`, the call returns directly and keeps the original C.
C must be valid when `n>0`. The caller should synchronize the stream bound to the handle before reading the result.

[Test Data and Running Steps](../../test/herk/cherk_ex/README_en.md)
