# Herkx Operator

## Operator Overview

The Herkx (Single-precision Complex Hermitian Rank-K Update with A≠B) operator implements the extended rank-k update of a single-precision complex Hermitian matrix. Unlike the standard HERK (where A=B in `aclblasCherk`), HERKX allows A and B to be two different complex matrices, adding `alpha * op(A) * op(B)^H` to the specified triangular region of the Hermitian matrix C. alpha is a complex scalar and beta is a real-valued scalar (aligned with the convention of cuBLAS `cublasCherkx`), A and B are complex matrices, and C is a Hermitian complex matrix.

Mathematical expression:

```text
trans='N': C = alpha * A * B^H + beta * C
trans='C': C = alpha * A^H * B + beta * C
```

A^H / B^H are conjugate transposes, that is, A^H\[i\]\[j\] = conj(A\[j\]\[i\]); A and B are N×K (trans='N') or K×N (trans='C') complex matrices, and C is an N×N Hermitian complex matrix. HERKX is a Hermitian update variant, and the caller should choose A, B, and alpha such that alpha \* op(A) \* op(B)^H is Hermitian; when beta != 0, the input C must also be Hermitian, and when beta == 0, a valid old value of C is not needed. When uplo='U', only the upper triangular region is updated, and when uplo='L', only the lower triangular region is updated; the other half keeps the old value of C in the device buffer and is not automatically mirrored; the complete Hermitian matrix is represented by the specified triangle, and if a dense matrix is needed after the invocation, the other half should be filled in after reading back.

Complex alpha expansion (letting alpha = alpha_r + i·alpha_i and the product P = op(A)·op(B)^H = P_r + i·P_i):

```text
C_r = alpha_r * P_r - alpha_i * P_i + beta * C_r
C_i = alpha_r * P_i + alpha_i * P_r + beta * C_i    (*the diagonal element C_i is forcibly cleared to zero*)
```

The determination of alpha==0 is complex zero: **the real part == 0 and the imaginary part == 0** must hold simultaneously. A purely imaginary alpha (such as (0, 1)) is not treated as 0 and participates normally in the complex cross-scaling computation.

> **Key differences from HERK**: HERKX allows A and B to differ, and alpha is complex; the caller must still ensure that alpha \* op(A) \* op(B)^H is Hermitian. The operator updates only the uplo-specified triangle and clears the diagonal imaginary parts, without symmetrizing the off-diagonal elements. Only when A=B and alpha is real-valued does the update formula of HERKX degenerate to HERK; when alpha contains a non-zero imaginary part, it is generally not equivalent to HERK.

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasCherkx | Single-precision complex Hermitian extended rank-k update (A≠B) |

## Operator Execution APIs

### aclblasCherkx

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: not supported
- Atlas A2 training products / Atlas A2 inference products: not supported

> cherkx on Ascend 950PR/Ascend 950DT depends on CANN asc-devkit >= 9.1 (`ASC_DEVKIT_MAJOR >= 9 && ASC_DEVKIT_MINOR >= 1`). The version gating takes effect through the `TENSOR_API_OPS` CHERKX entry of `cmake/asc_devkit_version.cmake`: on earlier versions, the cherkx source files do not participate in compilation and the corresponding test cases are skipped. Single-operator build rule: `bash build.sh --ops=cherkx --soc=ascend950`.

#### Function Prototype

```cpp
aclblasStatus_t aclblasCherkx(
    aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans,
    int n, int k, const aclblasComplex* alpha,
    const aclblasComplex* A, int lda,
    const aclblasComplex* B, int ldb,
    const float* beta, aclblasComplex* C, int ldc);
```

The parameter order and type mapping align with cuBLAS 13.4 §2.7.16 `cublasCherkx` (`cuComplex` → `aclblasComplex`, `cublasFillMode_t` → `aclblasFillMode_t`, etc., bitwise identical); the valid values of trans are narrowed to {OP_N, OP_C}.

#### API Change Description (Breaking Change)

> **★ Breaking API change**: The alpha parameter is changed from `const float*` (real-valued scalar) to `const aclblasComplex*` (complex scalar) to align with the API convention of cuBLAS `cublasCherkx` (complex alpha + real-valued beta). This change is incompatible with old calling code, and callers must migrate accordingly; beta remains the `const float*` real-valued scalar unchanged.

**Migration guide**: callers who used the real-valued alpha only need to wrap the real value as a complex scalar with an imaginary part of 0, and the computation semantics are unchanged (when the imaginary part of alpha is 0, the cross-scaling degenerates to the original real-valued scaling):

```cpp
// Old API (real-valued alpha, no longer supported):
float alpha = 1.0f;
aclblasCherkx(handle, uplo, trans, n, k, &alpha, A, lda, B, ldb, &beta, C, ldc);

// New API (complex alpha)—pass the original real value val as {val, 0.0f}:
aclblasComplex alpha = {1.0f, 0.0f};
aclblasCherkx(handle, uplo, trans, n, k, &alpha, A, lda, B, ldb, &beta, C, ldc);
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| uplo | Input | aclblasFillMode_t | Storage mode of matrix C: ACLBLAS_UPPER(121) updates only the upper triangle, or ACLBLAS_LOWER(122) updates only the lower triangle, Host memory |
| trans | Input | aclblasOperation_t | Transposition mode of matrices A/B: ACLBLAS_OP_N(111) for no transposition or ACLBLAS_OP_C(113) for conjugate transposition (computing A^H/B^H); ACLBLAS_OP_T(112) is not supported, Host memory |
| n | Input | int | Order of matrix C, n >= 0, Host memory |
| k | Input | int | Valid dimension of matrices A/B: the number of columns when trans='N' and the number of rows when trans='C', k >= 0, Host memory |
| alpha | Input | const aclblasComplex* (complex FP32) | Complex scalar multiplier, cannot be nullptr, Host or Device memory (alpha and beta must be both Host or both Device pointers) |
| A | Input | const aclblasComplex* (complex FP32) | Input complex matrix A, with dimensions N×K when trans='N' and K×N when trans='C', stored in column-major order, Device memory; it can be nullptr when alpha==0 (both real and imaginary parts are 0) or k==0 |
| lda | Input | int | Leading dimension of matrix A. lda >= max(1, n) when trans='N', and lda >= max(1, k) when trans='C', Host memory |
| B | Input | const aclblasComplex* (complex FP32) | Input complex matrix B, with dimensions the same as A, stored in column-major order, Device memory; it can be nullptr when alpha==0 (both real and imaginary parts are 0) or k==0 |
| ldb | Input | int | Leading dimension of matrix B, with constraints the same as lda, Host memory |
| beta | Input | const float* (FP32) | Real-valued scalar multiplier, cannot be nullptr, Host or Device memory (alpha and beta must be both Host or both Device pointers) |
| C | Input/Output | aclblasComplex* (complex FP32) | N×N Hermitian complex matrix, taking the old value as input and the new value as output, with only the triangular region specified by uplo updated and the diagonal imaginary parts forcibly 0, stored in column-major order, Device memory; it can be nullptr when beta==0 (returns success directly, without updating any memory) |
| ldc | Input | int | Leading dimension of matrix C, ldc >= max(1, n), Host memory |

#### Supported Data Types

| Data Type | Description |
|----------|------|
| aclblasComplex (complex\<float\>) | Data type of matrices A, B, C and scalar alpha |
| float (FP32) | Data type of scalar beta (real-valued) |

> alpha is a complex scalar and beta is a real-valued scalar, which is the convention of cuBLAS `cublasCherkx` (the standard BLAS API set does not define CHERKX; the herkx of cuBLAS/MAGMA are both complex alpha + real-valued beta, consistent with the scalar convention of CHER2K, differing from the real-valued alpha of CHERK). The complex alpha cross-scales the real and imaginary parts of C according to the expansion in the operator overview; the real-valued beta scales the real and imaginary parts of C proportionally.

#### Constraint Description

- handle cannot be nullptr; otherwise, ACLBLAS_STATUS_HANDLE_IS_NULLPTR is returned
- uplo must be ACLBLAS_UPPER(121) or ACLBLAS_LOWER(122), and an invalid value returns ACLBLAS_STATUS_INVALID_ENUM
- trans must be ACLBLAS_OP_N(111) or ACLBLAS_OP_C(113); ACLBLAS_OP_T(112) is not supported (pure transposition without conjugation breaks Hermitian semantics, and the cuBLAS formula does not define OP_T; CHERK/CHER2K also reject OP_T, but "consistency" refers only to the rejection behavior—this operator uniformly returns ACLBLAS_STATUS_INVALID_ENUM for invalid enumerations (including OP_T), CHERK returns ACLBLAS_STATUS_INVALID_ENUM for OP_T, and CHER2K returns ACLBLAS_STATUS_INVALID_VALUE for OP_T. The in-family return code differences are documented intentional rules of each)
- n >= 0 and k >= 0, otherwise ACLBLAS_STATUS_INVALID_VALUE is returned
- When n == 0, ACLBLAS_STATUS_SUCCESS is returned directly, without accessing any pointers and without validating the ld parameters (BLAS standard; different from the rule "full validation precedes quick return" of the cherk/cher2k/ssyrk family in this repository, this operator returns SUCCESS when n=0 is combined with invalid ld/scalar pointers, which is a documented intentional difference)
- When trans='N': lda >= max(1, n) and ldb >= max(1, n); when trans='C': lda >= max(1, k) and ldb >= max(1, k), otherwise ACLBLAS_STATUS_INVALID_VALUE is returned
- ldc >= max(1, n), otherwise ACLBLAS_STATUS_INVALID_VALUE is returned
- alpha and beta cannot be nullptr, otherwise ACLBLAS_STATUS_INVALID_VALUE is returned
- alpha and beta must be both Host pointers or both Device pointers (unified pointer mode, mixing is prohibited), and mixed mode returns ACLBLAS_STATUS_INVALID_VALUE; Host mode dereferences directly (synchronization-free), and Device mode internally reads back the true scalar values through D2H copy before performing validation and computation
- When n>0 and alpha!=0 (it is 0 only when both real and imaginary parts are 0; a purely imaginary number does not count) and k>0, A and B cannot be nullptr, otherwise ACLBLAS_STATUS_INVALID_VALUE is returned; A and B can be nullptr when alpha==0 or k==0 (BLAS standard)
- When beta!=0, C cannot be nullptr, otherwise ACLBLAS_STATUS_INVALID_VALUE is returned; C can be nullptr when beta==0 (this operator relaxes the rule; see the note below), in which case success is returned directly without updating any memory; a Device beta is read back first for its true value before judging, and the beta==0 determination is consistent under both pointer modes. The same-family syrkx (ssyrkx) is intentionally stricter: C must be non-null whenever n > 0—its implementation reads C unconditionally (the non-uplo segment still writes back identically with C_old when beta = 0), and allowing a null pointer would trigger a null-pointer access (the root cause and basis of the difference are in the syrkx README; this dimensional difference between the two entries is a documented intentional rule of each)
- When alpha==0 (complex zero) or k==0, the matrix factorization and GEMM computation are skipped, and only the scaling update of C = beta * C is executed (the diagonal imaginary parts are still forcibly cleared). Even the combination with beta=1 does not quick-return: unlike the "quick return, C bytes untouched (including diagonal imaginary parts)" of cherk/cher2k, this operator has no quick return, always rewrites the uplo triangle, and always clears the diagonal imaginary parts, intentionally matching the literal commitment of cuBLAS "assumed and set to zero" (the in-family three-way divergence is a documented intentional difference of each; see the cherk/cher2k READMEs)
- When beta == 0, the old value of C is not read for scaling, and the uplo segment is written directly with the computation result; but when uplo='L', the non-uplo segment of the diagonal column is still restored from the old value of C
- To preserve the Hermitian update, the caller should ensure that alpha \* op(A) \* op(B)^H is Hermitian; when beta != 0, the input C must also be Hermitian (a valid old value of C is not needed when beta == 0). The operator updates only the uplo-specified triangle, and the other half keeps the old value of C without automatic mirroring. `ZeroDiagonal` forcibly clears the diagonal imaginary parts, but does not make a non-Hermitian off-diagonal result Hermitian
- Matrices A, B, and C are all stored in column-major order, with the complex element (row, col) stored at position col*ld + row, real part first and imaginary part second
- The computation is executed asynchronously, depending on the stream bound to the handle; the stream needs to be synchronized before reading back the Device result
- Inside the operator, the library workspace is applied for to stage 4 real-valued matrices (the real/imaginary planes of A/B) and 4 GEMM temporary matrices: the maximum shape (n=k=8192, lda=ldb=8192) requires about 2GB, touching the `ACLBLAS_MAX_WORKSPACE_SIZE` (2 GiB) limit, and when exceeded, `ACLBLAS_STATUS_ALLOC_FAILED` is returned with the required byte count given in the log; n=k<=4096 requires about 512MB, with no risk

> Note: Allowing C to be nullptr when beta==0 is an intentional relaxation aligning with the final state of cher2k arch35, not the cuBLAS behavior (cuBLAS has no nullptr convention for C; in the BLAS standard, the original meaning of beta==0 is only that the entry value of C does not participate in the computation, and C is still the output matrix); cherk and ssyrkx in this repository both require C to be non-null when n>0. Callers migrating from cherk/ssyrkx to cherkx should note this rule difference.

#### Return Values / Error Codes

| Return Value | Meaning |
|--------|------|
| ACLBLAS_STATUS_SUCCESS | Execution succeeds (including the quick return of n==0 and the direct success return when beta==0 and C is nullptr) |
| ACLBLAS_STATUS_HANDLE_IS_NULLPTR | handle is nullptr |
| ACLBLAS_STATUS_INVALID_ENUM | uplo or trans is an invalid enumeration value (including trans=ACLBLAS_OP_T) |
| ACLBLAS_STATUS_INVALID_VALUE | Parameter validation fails (n/k is negative, lda/ldb/ldc do not satisfy constraints, alpha/beta is nullptr, alpha and beta mix Host/Device pointer modes, A/B is nullptr when alpha!=0 and k>0, C is nullptr when beta!=0) |
| ACLBLAS_STATUS_ALLOC_FAILED | Workspace requirement exceeds the `ACLBLAS_MAX_WORKSPACE_SIZE` (2 GiB) limit |
| ACLBLAS_STATUS_INTERNAL_ERROR | Internal error (failure to obtain the core count, failure to read back the Device scalar D2H, etc.) |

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

Additional checks (operator-specific hard assertions beyond the mixed tolerance table): the magnitude of the diagonal imaginary parts is unconditionally <= 2^-16 (ZeroDiagonal is always executed, without relying on mathematical symmetry); the non-uplo triangle and ldc padding are bitwise identical to the old value of input C (not referenced means not polluted).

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

int aclblasCherkxTest(AclContext& ctx)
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
    // B = A*diag(1, 2) is an N×K column-major complex matrix, ensuring that A*B^H is Hermitian
    // B = [[1+1i, 4+0i], [3+0i, 8+0i]]; column-major storage: col0 = [1+1i, 3+0i], col1 = [4+0i, 8+0i]
    constexpr int n = 2;
    constexpr int k = 2;
    constexpr int lda = n;
    constexpr int ldb = n;
    constexpr int ldc = n;
    std::vector<aclblasComplex> hA = {{1.0f, 1.0f}, {3.0f, 0.0f}, {2.0f, 0.0f}, {4.0f, 0.0f}};
    std::vector<aclblasComplex> hB = {{1.0f, 1.0f}, {3.0f, 0.0f}, {4.0f, 0.0f}, {8.0f, 0.0f}};
    std::vector<aclblasComplex> hC(n * n, {0.0f, 0.0f});
    // alpha is a complex scalar (aligned with cuBLAS cublasCherkx), and beta is a real-valued scalar.
    // Host pointer mode: alpha/beta are passed as Host addresses directly (both must be Host or Device),
    // and the operator automatically detects the pointer location. Host mode is free of the Device→Host scalar read-back synchronization.
    aclblasComplex alpha = {1.0f, 0.0f};
    float beta = 0.0f;

    // 3. Allocate Device memory and copy data (matrix data only; alpha/beta are Host scalars and do not need to be uploaded)
    constexpr size_t aSize = n * k * sizeof(aclblasComplex);
    constexpr size_t bSize = n * k * sizeof(aclblasComplex);
    constexpr size_t cSize = n * n * sizeof(aclblasComplex);

    void* rawA = nullptr;
    aclError aclRet = aclrtMalloc(&rawA, aSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for A failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dAPtr(rawA, aclrtFree);

    void* rawB = nullptr;
    aclRet = aclrtMalloc(&rawB, bSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for B failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dBPtr(rawB, aclrtFree);

    void* rawC = nullptr;
    aclRet = aclrtMalloc(&rawC, cSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for C failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dCPtr(rawC, aclrtFree);

    aclRet = aclrtMemcpy(dAPtr.get(), aSize, hA.data(), aSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for A failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(dBPtr.get(), bSize, hB.data(), bSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for B failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(dCPtr.get(), cSize, hC.data(), cSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for C failed. ERROR: %d\n", aclRet); return aclRet);

    // 4. Invoke aclblasCherkx
    // Compute C = (1+0i) * A * B^H + 0.0 * C (trans='N', uplo=LOWER)
    // B^H = [[1-1i, 3+0i], [4+0i, 8+0i]]
    // A * B^H = [[10+0i, 19+3i], [19-3i, 41+0i]], which is Hermitian
    // uplo=LOWER: only the lower triangle is updated (C[0][0], C[1][0], C[1][1])
    // The diagonal imaginary parts are forcibly cleared: C[0][0] = 10+0i, C[1][1] = 41+0i
    // The upper triangle C[0][1] keeps the old value of C = 0+0i
    blasRet = aclblasCherkx(
        handlePtr.get(), ACLBLAS_LOWER, ACLBLAS_OP_N,
        n, k,
        &alpha,
        static_cast<const aclblasComplex*>(dAPtr.get()), lda,
        static_cast<const aclblasComplex*>(dBPtr.get()), ldb,
        &beta,
        static_cast<aclblasComplex*>(dCPtr.get()), ldc);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCherkx failed. ERROR: %d\n", blasRet);
              return blasRet);

    // 5. Synchronize and wait for the task execution to complete
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    // 6. Copy the result from the Device back to the Host and print it
    std::vector<aclblasComplex> cResult(n * n, {0.0f, 0.0f});
    aclRet = aclrtMemcpy(cResult.data(), cSize, dCPtr.get(), cSize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy result failed. ERROR: %d\n", aclRet); return aclRet);
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            aclblasComplex val = cResult[static_cast<size_t>(j) * ldc + i];
            LOG_PRINT("C[%d][%d] = %.4f + %.4fi\n", i, j, static_cast<double>(val.real), static_cast<double>(val.imag));
        }
    }
    // Expected output (column-major):
    // C[0][0] = 10.0000 + 0.0000i  (lower triangle, diagonal imaginary part cleared)
    // C[0][1] = 0.0000 + 0.0000i   (upper triangle, not updated, keeps the old value of C)
    // C[1][0] = 19.0000 + -3.0000i (lower triangle)
    // C[1][1] = 41.0000 + 0.0000i  (lower triangle, diagonal imaginary part cleared)

    LOG_PRINT("aclblasCherkx test passed\n");
    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasCherkxTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasCherkxTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

**Purely imaginary alpha example** (the complex alpha with a non-0 imaginary part triggers cross-scaling; the alpha==0 determination requires both the real and imaginary parts to be 0, so a purely imaginary alpha is not treated as 0):

```cpp
// Compute C = (0+1i) * A * B^H + 0.0 * C (trans='N', uplo=LOWER), letting B=(-i)A
// First construct B as -iA (column-major: [[1-1i, 0-2i], [0-3i, 0-4i]]), and then pass in dB.
std::vector<aclblasComplex> hBPure = {{1.0f, -1.0f}, {0.0f, -3.0f}, {0.0f, -2.0f}, {0.0f, -4.0f}};
aclRet = aclrtMemcpy(dB, bSize, hBPure.data(), bSize, ACL_MEMCPY_HOST_TO_DEVICE);
CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for B=(-i)A failed. ERROR: %d\n", aclRet); return aclRet);
aclblasComplex alphaPureImag = {0.0f, 1.0f};
blasRet = aclblasCherkx(handle, ACLBLAS_LOWER, ACLBLAS_OP_N, n, k,
    &alphaPureImag, dA, lda, dB, ldb, &beta, dC, ldc);
// A * B^H = i * A * A^H = [[0+6i, -3+11i], [3+11i, 0+25i]]
// (0+1i) * (A * B^H) = -A * A^H = [[-6+0i, -11-3i], [-11+3i, -25+0i]]
// After uplo=LOWER and the diagonal imaginary parts are forcibly cleared:
// C[0][0] = -6.0000 + 0.0000i  (lower triangle, diagonal imaginary part cleared)
// C[1][0] = -11.0000 + 3.0000i (lower triangle)
// C[1][1] = -25.0000 + 0.0000i (lower triangle, diagonal imaginary part cleared)
// The upper triangle C[0][1] keeps the old value of C
```

**Device pointer mode example** (alpha and beta must be both Host or both Device, and mixed mode returns ACLBLAS_STATUS_INVALID_VALUE; in Device mode, the operator internally reads back the true scalar values through D2H copy before performing validation and computation):

```cpp
aclblasComplex hAlpha = {1.0f, 0.0f};
float hBeta = 0.0f;
aclblasComplex* dAlpha = nullptr;
float* dBeta = nullptr;
aclrtMalloc(reinterpret_cast<void**>(&dAlpha), sizeof(aclblasComplex), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(reinterpret_cast<void**>(&dBeta), sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMemcpy(dAlpha, sizeof(aclblasComplex), &hAlpha, sizeof(aclblasComplex), ACL_MEMCPY_HOST_TO_DEVICE);
aclrtMemcpy(dBeta, sizeof(float), &hBeta, sizeof(float), ACL_MEMCPY_HOST_TO_DEVICE);
blasRet = aclblasCherkx(handle, ACLBLAS_LOWER, ACLBLAS_OP_N, n, k,
    dAlpha, dA, lda, dB, ldb, dBeta, dC, ldc);
```
