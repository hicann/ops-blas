# Symm/Chemm Operator

## Operator Overview

The Symm (Single-precision Symmetric Matrix Multiplication) operator implements the multiplication of a single-precision floating-point symmetric matrix and a normal matrix;
the Chemm (Single-precision Hermitian Matrix Multiplication) operator implements the multiplication of a single-precision complex Hermitian matrix and a normal matrix.

Mathematical expression:

```text
LEFT mode: C := alpha * A * B + beta * C
RIGHT mode: C := alpha * B * A + beta * C
```

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasSsymm | Single-precision floating-point symmetric matrix multiplication |
| aclblasCsymm | Single-precision complex symmetric matrix multiplication |
| aclblasChemm | Single-precision complex Hermitian matrix multiplication |

## Operator Execution APIs

### aclblasSsymm

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasSsymm(aclblasHandle_t handle, aclblasSideMode_t side, aclblasFillMode_t uplo, int m, int n, const float *alpha, const float *A, int lda, const float *B, int ldb, const float *beta, float *C, int ldc)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | ACL-BLAS handle, Host memory |
| side | Input | aclblasSideMode_t | Position of matrix A: ACLBLAS_SIDE_LEFT (left side) or ACLBLAS_SIDE_RIGHT (right side), Host memory |
| uplo | Input | aclblasFillMode_t | Storage mode of matrix A: ACLBLAS_LOWER (lower triangle) or ACLBLAS_UPPER (upper triangle), Host memory |
| m | Input | int | Number of rows of matrix C, m >= 0, Host memory |
| n | Input | int | Number of columns of matrix C, n >= 0, Host memory |
| alpha | Input | const float* (FP32) | Scalar alpha, cannot be nullptr, Host or Device memory (alpha and beta must be both Host or both Device) |
| A | Input | const float* (FP32) | Symmetric matrix, m×m when side=LEFT and n×n when side=RIGHT, Device memory |
| lda | Input | int | Leading dimension of matrix A, Host memory (see the constraint description for details) |
| B | Input | const float* (FP32) | m×n normal matrix, Device memory |
| ldb | Input | int | Leading dimension of matrix B, Host memory (see the constraint description for details) |
| beta | Input | const float* (FP32) | Scalar beta, cannot be nullptr, Host or Device memory (alpha and beta must be both Host or both Device) |
| C | Input/Output | float* (FP32) | m×n matrix, taking the old value as input and the new value as output, cannot be nullptr when beta!=0 and can be nullptr when beta==0, Device memory |
| ldc | Input | int | Leading dimension of matrix C, Host memory (see the constraint description for details) |

#### Constraint Description

**Common constraints:**

- handle cannot be nullptr; otherwise, ACLBLAS_STATUS_HANDLE_IS_NULLPTR is returned
- side must be ACLBLAS_SIDE_LEFT or ACLBLAS_SIDE_RIGHT, and uplo must be ACLBLAS_UPPER or ACLBLAS_LOWER; invalid values return ACLBLAS_STATUS_INVALID_ENUM
- When m==0 or n==0, ACLBLAS_STATUS_SUCCESS is returned directly, without accessing any pointers and without validating the ld parameters (BLAS standard)
- m >= 0 and n >= 0; otherwise, ACLBLAS_STATUS_INVALID_VALUE is returned
- When side=LEFT: lda >= max(1, m)
- When side=RIGHT: lda >= max(1, n)
- When m>0 and n>0, alpha and beta cannot be nullptr; otherwise, ACLBLAS_STATUS_INVALID_VALUE is returned

**arch35 (Ascend 950PR / Ascend 950DT) constraints:**

- Matrices A, B, and C are all stored in column-major order, with element (row, col) stored at position col*ld + row
- ldb >= max(1, m)
- ldc >= max(1, m)
- When m>0 and n>0, alpha and beta must be both Host pointers or both Device pointers (unified pointer mode, mixing is prohibited); otherwise, ACLBLAS_STATUS_INVALID_VALUE is returned
- When m>0 and n>0 and alpha!=0, A and B cannot be nullptr; A and B can be nullptr when alpha==0 (BLAS standard)
- C can be nullptr when beta==0 (BLAS standard: C does not need to be a valid input when beta==0; a Device beta reads back the value through ReadAlphaBetaFromDevice, and a Host beta is dereferenced directly. The beta value is resolved before validation in both modes, with beta==0 uniformly determined)
- The matrix multiplication is skipped when alpha==0, executing only C = beta * C (fast path)

**arch22 (Atlas A2 / Atlas A3) constraints:**

- Matrices A, B, and C are all stored in row-major order, with element (row, col) stored at position row*ld + col
- ldb >= n
- ldc >= n
- When m>0 and n>0, A, B, and C cannot be nullptr; otherwise, ACLBLAS_STATUS_INVALID_VALUE is returned
- alpha and beta support only Host pointers, not Device pointers

#### Accuracy Verification

The `MIXED_TOLERANCE` mixed tolerance policy is adopted (aligned with the [open-source accuracy standard for ecosystem operators](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md) §2.1):

| Data Type | rtol | atol | required_matched_ratio | max_abs_error_limit |
|----------|------|------|----------------------|-------------------|
| FLOAT32 | 2^-10 (9.77e-4) | 2^-16 (1.53e-5) | 0.99 | 1e-2 or 32·ULP |

When alpha == 0 (and alpha is non-null), `EXACT` bit-exact verification is used (the C = beta * C result should be bit-exact).

#### Invocation Example

```cpp
// arch35 (column-major) invocation example: C = alpha * A * B + beta * C
// side=LEFT, uplo=LOWER, m=4, n=4, alpha=1.0, beta=0.0

#include "acl/acl.h"
#include <vector>
#include "cann_ops_blas.h"

// 1. Initialization
aclInit(nullptr);
aclblasHandle_t handle;
aclblasCreate(&handle);

// 2. Prepare Host data (column-major storage)
int m = 4, n = 4;
int lda = m, ldb = m, ldc = m;
float alpha = 1.0f;
float beta = 0.0f;

// A (4x4 symmetric matrix, lower triangle, column-major, lda=4)
std::vector<float> hA = {
    1.0f, 2.0f, 3.0f, 4.0f,   // col 0
    2.0f, 5.0f, 6.0f, 7.0f,   // col 1
    3.0f, 6.0f, 8.0f, 9.0f,   // col 2
    4.0f, 7.0f, 9.0f, 10.0f   // col 3
};
// B (4x4 normal matrix, column-major, ldb=4)
std::vector<float> hB = {
    1.0f, 0.0f, 0.0f, 0.0f,   // col 0
    0.0f, 1.0f, 0.0f, 0.0f,   // col 1
    0.0f, 0.0f, 1.0f, 0.0f,   // col 2
    0.0f, 0.0f, 0.0f, 1.0f    // col 3
};
std::vector<float> hC(static_cast<size_t>(ldc) * n, 0.0f);

// 3. Allocate Device memory and copy data
size_t aBytes = hA.size() * sizeof(float);
size_t bBytes = hB.size() * sizeof(float);
size_t cBytes = hC.size() * sizeof(float);

void* dA = nullptr;
aclrtMalloc(&dA, aBytes, ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMemcpy(dA, aBytes, hA.data(), aBytes, ACL_MEMCPY_HOST_TO_DEVICE);

void* dB = nullptr;
aclrtMalloc(&dB, bBytes, ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMemcpy(dB, bBytes, hB.data(), bBytes, ACL_MEMCPY_HOST_TO_DEVICE);

void* dC = nullptr;
aclrtMalloc(&dC, cBytes, ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMemcpy(dC, cBytes, hC.data(), cBytes, ACL_MEMCPY_HOST_TO_DEVICE);

// 4. Execute the computation
aclblasSsymm(handle, ACLBLAS_SIDE_LEFT, ACLBLAS_LOWER,
    m, n, &alpha,
    static_cast<const float*>(dA), lda,
    static_cast<const float*>(dB), ldb,
    &beta,
    static_cast<float*>(dC), ldc);

// 5. Synchronize and copy the result back
aclrtStream stream;
aclblasGetStream(handle, &stream);
aclrtSynchronizeStream(stream);
aclrtMemcpy(hC.data(), cBytes, dC, cBytes, ACL_MEMCPY_DEVICE_TO_HOST);

// 6. Release resources
aclrtFree(dA);
aclrtFree(dB);
aclrtFree(dC);
aclblasDestroy(handle);
aclFinalize();
```

#### Optional Environment Switches (production code, disabled by default)

`blas/symm/ssymm_common_host.h` embeds the following debug switches (read via `std::getenv`; no behavioral difference is produced when they are
unset by default). The registration rule aligns with the environment switch table of `test/trmm/ctrmm/README.md`.

| Variable | Purpose | Values and Risks |
| --- | --- | --- |
| `SSYMM_DEBUG_PLAN` | Prints the actually executed backend information (`[ssymm-plan] side/uplo/backend`, output to stdout) | Only `1`/`true`/`TRUE` are accepted; **for diagnosis only**, appends output to stdout, and must not be enabled in production environments |

---

### aclblasCsymm

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: not supported
- Atlas A2 training products / Atlas A2 inference products: supported

> aclblasCsymm provides two implementations: arch35 (`blas/symm/arch35/`, for Ascend 950PR / Ascend 950DT) and arch22 (`blas/symm/arch22/`, for Atlas A2). The API declaration is located in the common header file `include/cann_ops_blas.h`, shared by all product lines, without product-line-private parallel APIs.

#### Function Prototype

```cpp
aclblasStatus_t aclblasCsymm(aclblasHandle_t handle, aclblasSideMode_t side, aclblasFillMode_t uplo, int m, int n, const aclblasComplex *alpha, const aclblasComplex *A, int lda, const aclblasComplex *B, int ldb, const aclblasComplex *beta, aclblasComplex *C, int ldc)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | ACL-BLAS handle, Host memory |
| side | Input | aclblasSideMode_t | Position of matrix A: ACLBLAS_SIDE_LEFT (left side) or ACLBLAS_SIDE_RIGHT (right side), Host memory |
| uplo | Input | aclblasFillMode_t | Storage mode of matrix A: ACLBLAS_LOWER (lower triangle) or ACLBLAS_UPPER (upper triangle), Host memory |
| m | Input | int | Number of rows of matrix C, m >= 0, Host memory |
| n | Input | int | Number of columns of matrix C, n >= 0, Host memory |
| alpha | Input | const aclblasComplex* (COMPLEX64) | Complex scalar alpha, cannot be nullptr; Host memory for arch35, Device memory for arch22 |
| A | Input | const aclblasComplex* (COMPLEX64) | Symmetric matrix (A = Aᵀ, no conjugation), m×m when side=LEFT and n×n when side=RIGHT, with only the uplo-specified triangle referenced, Device memory |
| lda | Input | int | Leading dimension of matrix A, Host memory (see the constraint description for details) |
| B | Input | const aclblasComplex* (COMPLEX64) | m×n normal matrix, Device memory |
| ldb | Input | int | Leading dimension of matrix B, Host memory (see the constraint description for details) |
| beta | Input | const aclblasComplex* (COMPLEX64) | Complex scalar beta, cannot be nullptr; Host memory for arch35, Device memory for arch22 |
| C | Input/Output | aclblasComplex* (COMPLEX64) | m×n matrix, taking the old value as input and overwriting the output in place with the new value, Device memory |
| ldc | Input | int | Leading dimension of matrix C, Host memory (see the constraint description for details) |

#### Constraint Description

- handle cannot be nullptr; otherwise, ACLBLAS_STATUS_HANDLE_IS_NULLPTR is returned
- side must be ACLBLAS_SIDE_LEFT or ACLBLAS_SIDE_RIGHT, and uplo must be ACLBLAS_UPPER or ACLBLAS_LOWER; invalid values return ACLBLAS_STATUS_INVALID_ENUM
- m >= 0 and n >= 0; otherwise, ACLBLAS_STATUS_INVALID_VALUE is returned
- arch35: after the handle, side/uplo, and non-negative m/n checks pass, ACLBLAS_STATUS_SUCCESS is returned directly for m==0 or n==0, without accessing any pointers and without validating the ld parameters (BLAS standard)
- arch22: after the handle, side/uplo, non-negative m/n, and lda/ldb/ldc checks pass, ACLBLAS_STATUS_SUCCESS is returned for m==0 or n==0; this path does not access alpha, beta, A, B, or C, but an invalid ld still returns ACLBLAS_STATUS_INVALID_VALUE
- In arch35 when m>0 and n>0, and in all arch22 invocations: lda >= max(1, m) when side=LEFT; lda >= max(1, n) when side=RIGHT
- In arch35 when m>0 and n>0, and in all arch22 invocations: ldb >= max(1, m) and ldc >= max(1, m), otherwise ACLBLAS_STATUS_INVALID_VALUE is returned
- When m>0 and n>0, alpha and beta cannot be nullptr; otherwise, ACLBLAS_STATUS_INVALID_VALUE is returned
- When m>0, n>0, and alpha!=(0,0), A and B cannot be nullptr. arch35 allows A and B to be nullptr when alpha==(0,0); arch22 requires A and B to be non-null even when alpha==(0,0).
- C can be nullptr when beta==(0,0) (BLAS standard: in that case, C does not need to be a valid input, and the implementation does not read C, avoiding pollution of the result by 0×NaN)
- When alpha==(0,0) and beta==(1,0), C remains unchanged (Netlib csymm quick return); the matrix multiplication is skipped when alpha==(0,0), executing only C = beta * C
- Matrices A, B, and C are all stored in column-major order, with complex element (row, col) stored at position col*ld + row, real part first and imaginary part second
- The symmetry of A (A = Aᵀ) is guaranteed by the caller, and the implementation does not validate it; the unreferenced triangle content does not participate in the computation; the diagonal imaginary parts are not zeroed or corrected (different from the Hermitian operator aclblasChemm)
- Non-contiguous tensors beyond the lda/ldb/ldc semantics are not supported
- The computation is executed asynchronously, depending on the stream bound to the handle; the stream needs to be synchronized before reading back the Device result
- uplo specifies the storage triangle of **A** (not C), with the other side completed by the operator as A\[i\]\[j\] = A\[j\]\[i\], and the diagonal imaginary parts participating in the computation as usual
- Both alpha and beta are complex, and the scaling phase is expanded as complex multiplication
- The output C is a general M×N matrix, without any symmetry, and all elements are written
- Inside the operator, the library workspace is applied for to stage the expanded A, the split B, and the GEMM intermediate results; when it exceeds `ACLBLAS_MAX_WORKSPACE_SIZE` (2 GiB), `ACLBLAS_STATUS_ALLOC_FAILED` is returned with the required byte count given in the log

#### Implementation Description (arch35)

Three-phase kernel pipeline (Ascend C kernel direct invocation):

1. **Prep (AIV, SIMT)**: mirrors the symmetric triangle into a full matrix according to uplo, and splits the COMPLEX64 A and B into four float planes: real / imag; the mirror only transposes indices, without conjugation
2. **GEMM (AIC, Cube)**: complex multiplication is expanded into 4 real-valued matrix multiplications, traversed with (tile × term) as work items within the same kernel launch, with results written into 4 temporary planes
   - term0 = Ar×Br, term1 = Ai×Bi, term2 = Ar×Bi, term3 = Ai×Br
   - prodReal = term0 − term1, prodImag = term2 + term3
   - Column-major adaptation: the Host side swaps m↔n and flips side, and the kernel internally computes Cᵀ in row-major order
3. **Scale (AIV, SIMT)**: C = alpha \* prod + beta \* C, traversing the flattened column-major element space to obtain the best AIV access merging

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

int aclblasCsymmTest(AclContext& ctx)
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

    // 2. Prepare Host data (side=LEFT, A is an M×M symmetric matrix, storing only the lower triangle)
    // Lower triangle of A: A[0][0] = 2+0i, A[1][0] = 3+1i, A[1][1] = 5+0i
    // The operator completes the upper triangle by symmetry, obtaining the complete A = [[2+0i, 3+1i], [3+1i, 5+0i]]
    // Column-major storage of A: col0 = [2+0i, 3+1i], col1 = [unreferenced, 5+0i]
    // B = [[1+0i, 2+0i], [0+1i, 1+0i]], column-major: col0 = [1+0i, 0+1i], col1 = [2+0i, 1+0i]
    constexpr int m = 2;
    constexpr int n = 2;
    constexpr int lda = m;
    constexpr int ldb = m;
    constexpr int ldc = m;
    std::vector<aclblasComplex> hA = {{2.0f, 0.0f}, {3.0f, 1.0f}, {0.0f, 0.0f}, {5.0f, 0.0f}};
    std::vector<aclblasComplex> hB = {{1.0f, 0.0f}, {0.0f, 1.0f}, {2.0f, 0.0f}, {1.0f, 0.0f}};
    std::vector<aclblasComplex> hC(m * n, {0.0f, 0.0f});
    aclblasComplex alpha = {1.0f, 0.0f};
    aclblasComplex beta = {0.0f, 0.0f};

    // 3. Allocate Device memory and copy data
    constexpr size_t aSize = m * m * sizeof(aclblasComplex);
    constexpr size_t bSize = m * n * sizeof(aclblasComplex);
    constexpr size_t cSize = m * n * sizeof(aclblasComplex);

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

    // arch35: alpha and beta are located on the Host; A, B, and C are located on the Device.
    // 4. Invoke aclblasCsymm
    // Compute C = 1.0 * A * B + 0.0 * C (side=LEFT, uplo=LOWER)
    // Expected result C = [[1+3i, 7+1i], [3+6i, 11+2i]]
    blasRet = aclblasCsymm(
        handlePtr.get(), ACLBLAS_SIDE_LEFT, ACLBLAS_LOWER,
        m, n,
        &alpha,
        static_cast<const aclblasComplex*>(dAPtr.get()), lda,
        static_cast<const aclblasComplex*>(dBPtr.get()), ldb,
        &beta,
        static_cast<aclblasComplex*>(dCPtr.get()), ldc);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCsymm failed. ERROR: %d\n", blasRet);
              return blasRet);

    // 5. Synchronize and wait for the task execution to complete
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    // 6. Copy the result from the Device back to the Host and print it (C is a general matrix, with all elements updated)
    std::vector<aclblasComplex> cResult(m * n, {0.0f, 0.0f});
    aclRet = aclrtMemcpy(cResult.data(), cSize, dCPtr.get(), cSize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy result failed. ERROR: %d\n", aclRet); return aclRet);
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            aclblasComplex val = cResult[static_cast<size_t>(j) * ldc + i];
            LOG_PRINT("C[%d][%d] = %.4f + %.4fi\n", i, j, static_cast<double>(val.real), static_cast<double>(val.imag));
        }
    }

    LOG_PRINT("aclblasCsymm test passed\n");
    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasCsymmTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasCsymmTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

---

### aclblasChemm

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

> This repository maintains both arch35 and arch22 implementations:
>
> - arch35: [`blas/hemm/arch35/chemm_host.cpp`](../hemm/arch35/chemm_host.cpp)
> - arch22: [`blas/hemm/arch22/chemm_host.cpp`](../hemm/arch22/chemm_host.cpp)
>
> The API declaration is located in the common header file `include/cann_ops_blas.h`, with the two product lines sharing the same API.

#### Function Prototype

```cpp
aclblasStatus_t aclblasChemm(aclblasHandle_t handle, aclblasSideMode_t side, aclblasFillMode_t uplo,
    int64_t m, int64_t n, const aclblasComplex *alpha, const aclblasComplex *A, int64_t lda,
    const aclblasComplex *B, int64_t ldb, const aclblasComplex *beta, aclblasComplex *C, int64_t ldc)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | ACL-BLAS handle, Host memory |
| side | Input | aclblasSideMode_t | Position of the Hermitian matrix A: ACLBLAS_SIDE_LEFT (left side) or ACLBLAS_SIDE_RIGHT (right side), Host memory |
| uplo | Input | aclblasFillMode_t | Storage triangle of A: ACLBLAS_UPPER (upper triangle) or ACLBLAS_LOWER (lower triangle), Host memory |
| m | Input | int64_t | Number of rows of matrix C, m >= 0, Host memory |
| n | Input | int64_t | Number of columns of matrix C, n >= 0, Host memory |
| alpha | Input | const aclblasComplex* (COMPLEX64) | Complex scalar alpha, Host memory |
| A | Input | const aclblasComplex* (COMPLEX64) | Hermitian matrix, m×m when side=LEFT and n×n when side=RIGHT, with only the uplo-specified triangle referenced, Device memory |
| lda | Input | int64_t | Leading dimension of matrix A, Host memory (see the constraint description for details) |
| B | Input | const aclblasComplex* (COMPLEX64) | m×n normal matrix, Device memory |
| ldb | Input | int64_t | Leading dimension of matrix B, Host memory (see the constraint description for details) |
| beta | Input | const aclblasComplex* (COMPLEX64) | Complex scalar beta, Host memory |
| C | Input/Output | aclblasComplex* (COMPLEX64) | m×n matrix, taking the old value as input and overwriting the output in place with the new value, Device memory |
| ldc | Input | int64_t | Leading dimension of matrix C, Host memory (see the constraint description for details) |

#### Constraint Description

- handle cannot be nullptr; otherwise, ACLBLAS_STATUS_HANDLE_IS_NULLPTR is returned
- side must be ACLBLAS_SIDE_LEFT or ACLBLAS_SIDE_RIGHT, and uplo must be ACLBLAS_UPPER or ACLBLAS_LOWER; an invalid value returns ACLBLAS_STATUS_INVALID_VALUE in the arch35 implementation and ACLBLAS_STATUS_INVALID_ENUM in the arch22 implementation
- m >= 0 and n >= 0; otherwise, ACLBLAS_STATUS_INVALID_VALUE is returned
- When m==0 or n==0, ACLBLAS_STATUS_SUCCESS is returned directly, without accessing any pointers and without validating the ld parameters (BLAS standard)
- When side=LEFT: lda >= max(1, m); when side=RIGHT: lda >= max(1, n)
- ldb >= max(1, m) and ldc >= max(1, m), otherwise ACLBLAS_STATUS_INVALID_VALUE is returned
- Atlas A2/A3 (arch22) also requires m, n, lda, ldb, and ldc to be no greater than INT32_MAX when m>0 and n>0, returning ACLBLAS_STATUS_INVALID_VALUE when exceeded; the no-op of m==0 or n==0 returns before this range check.
- When m>0 and n>0, alpha and beta cannot be nullptr; otherwise, ACLBLAS_STATUS_INVALID_VALUE is returned
- The non-null pointer requirement when m>0 and n>0 differs by architecture: arch22 (Atlas A2/A3) requires A, B, and C to be non-nullptr (even when alpha==(0,0) or beta==(0,0)); arch35 (Ascend 950) requires A and B to be non-nullptr when alpha!=(0,0), allows A and B to be nullptr when alpha==(0,0), and allows C to be nullptr when beta==(0,0) (BLAS standard)
- The matrix multiplication is skipped when alpha==(0,0), executing only C = beta * C (fast path)
- Matrices A, B, and C are all stored in column-major order, with complex element (row, col) stored at position col*ld + row, real part first and imaginary part second
- The Hermitian property of A (A = Aᴴ, with diagonal imaginary parts of 0) is guaranteed by the caller, and the implementation does not validate it; the unreferenced triangle content does not participate in the computation, and diagonal imaginary parts are treated as 0
- Non-contiguous tensors beyond the lda/ldb/ldc semantics are not supported
- The computation is executed asynchronously, depending on the stream bound to the handle; the stream needs to be synchronized before reading back the Device result

#### Implementation Description (arch35)

The Host selects the SIMT or Cube/AIV combined path according to the scale, scalars, address range, and workspace constraints. Cube inputs use real-valued three-plane decomposition, and the AIV merges in the original accumulation order and performs numerical risk checks; risky outputs retain the ordered recomputation path. For RIGHT/LOWER workloads with deep M and narrow N, the Host keeps the generic checked combine, while omitting queue initialization and fallback launches for short contraction dimensions, with sensitive outputs directly recomputed inline to avoid the extra scheduling overhead of near-threshold cases.

#### Invocation Example

The sample code is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

```cpp
// arch35 (column-major) invocation example: C = alpha * A * B + beta * C
// side=LEFT, uplo=LOWER, m=2, n=2, alpha=1+0i, beta=0+0i

#include <cstddef>

#include "acl/acl.h"
#include "cann_ops_blas.h"

int main()
{
    // A is a 2x2 Hermitian matrix, using only the lower triangle:
    // A = [[2+0i, 3-1i],
    //      [3+1i, 5+0i]]
    constexpr int64_t m = 2;
    constexpr int64_t n = 2;
    constexpr int64_t lda = m;
    constexpr int64_t ldb = m;
    constexpr int64_t ldc = m;
    constexpr std::size_t bytes = 4 * sizeof(aclblasComplex);

    const aclblasComplex alpha = {1.0f, 0.0f};
    const aclblasComplex beta = {0.0f, 0.0f};
    aclblasComplex hA[4] = {{2.0f, 0.0f}, {3.0f, 1.0f}, {0.0f, 0.0f}, {5.0f, 0.0f}};
    aclblasComplex hB[4] = {{1.0f, 0.0f}, {2.0f, 0.0f}, {3.0f, 0.0f}, {4.0f, 0.0f}};
    aclblasComplex hC[4] = {};

    aclInit(nullptr);
    aclrtSetDevice(0);
    aclrtStream stream = nullptr;
    aclrtCreateStream(&stream);

    aclblasHandle_t handle = nullptr;
    aclblasCreate(&handle);
    aclblasSetStream(handle, stream);

    void* dA = nullptr;
    void* dB = nullptr;
    void* dC = nullptr;
    aclrtMalloc(&dA, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dB, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dC, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(dA, bytes, hA, bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dB, bytes, hB, bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dC, bytes, hC, bytes, ACL_MEMCPY_HOST_TO_DEVICE);

    auto ret = aclblasChemm(
        handle, ACLBLAS_SIDE_LEFT, ACLBLAS_LOWER, m, n, &alpha,
        static_cast<const aclblasComplex*>(dA), lda,
        static_cast<const aclblasComplex*>(dB), ldb, &beta,
        static_cast<aclblasComplex*>(dC), ldc);
    int exitCode = 1;
    if (ret == ACLBLAS_STATUS_SUCCESS && aclrtSynchronizeStream(stream) == ACL_SUCCESS &&
        aclrtMemcpy(hC, bytes, dC, bytes, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS) {
        exitCode = 0;
    }

    aclrtFree(dA);
    aclrtFree(dB);
    aclrtFree(dC);
    aclblasDestroy(handle);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return exitCode;
}
```
