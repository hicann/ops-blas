# Trsv Operator

## Operator Overview

trsv (Triangular matrix Solve) solves triangular linear systems. This operator supports forward and backward solving, unit and non-unit diagonals, and transposition and conjugate transposition.

Mathematical expression:

```text
op(A) * x = b
```

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasStrsv | Single-precision triangular matrix solver |
| aclblasCtrsv | Single-precision complex triangular matrix solver |

## Operator Execution APIs

### aclblasStrsv

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasStrsv(aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, aclblasDiagType_t diag, int n, const float *A, int lda, float *x, int incx)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| uplo | Input | aclblasFillMode_t | ACLBLAS_UPPER(121) — A is an upper triangular matrix; ACLBLAS_LOWER(122) — A is a lower triangular matrix, Host memory |
| trans | Input | aclblasOperation_t | ACLBLAS_OP_N(111) — op(A) = A; ACLBLAS_OP_T(112) — op(A) = A^T; ACLBLAS_OP_C(113) — op(A) = A^H (equivalent to T for FP32), Host memory |
| diag | Input | aclblasDiagType_t | ACLBLAS_NON_UNIT(131) — diagonal elements are read from A; ACLBLAS_UNIT(132) — diagonal elements are fixed to 1, Host memory |
| n | Input | int | Matrix order, n >= 0. n == 0 is a no-op returning success directly, Host memory |
| A | Input | const float* (FP32) | Column-major triangular matrix, with physical storage shape lda x n (lda being the inter-column span), with only the relevant triangular part accessed, Device memory |
| lda | Input | int | Leading dimension of A, lda >= max(1, n), Host memory |
| x | Input/Output | float* (FP32) | Stores the right-hand vector b on input, and is overwritten in place with the solution vector x on output, Device memory |
| incx | Input | int | Storage increment of x, incx != 0 (can be positive or negative). x is stored in reverse when incx < 0, Host memory |

#### Constraint Description

- n >= 0, with n == 0 being a no-op returning success directly; but the parameter validations of the uplo/trans/diag enumerations, incx, and lda precede the n == 0 quick return, and ACLBLAS_STATUS_INVALID_VALUE is still returned when n == 0 with incx == 0 (consistent with the stpmv #748 contract)
- uplo must be ACLBLAS_UPPER or ACLBLAS_LOWER
- trans must be ACLBLAS_OP_N, ACLBLAS_OP_T, or ACLBLAS_OP_C
- diag must be ACLBLAS_NON_UNIT or ACLBLAS_UNIT
- lda >= max(1, n)
- incx != 0 and incx cannot be INT32_MIN (can be positive or negative; the INT32_MIN stride has no valid use case, issue #1406)
- A and x cannot be nullptr when n > 0; A and x are not accessed when n == 0, and both can be nullptr

#### Invocation Example

The sample code is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

```cpp
#include <cstdio>
#include <memory>
#include <type_traits>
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

int aclblasStrsvTest(AclContext& ctx)
{
    aclrtStream stream = ctx.Stream();

    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCreate failed. ERROR: %d\n", blasRet);
              return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasHandle_t>::type, BlasHandleDeleter> handlePtr(rawHandle);

    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handlePtr.get()), stream);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSetStream failed. ERROR: %d\n", blasRet);
              return blasRet);

    constexpr int n = 4;
    constexpr int incx = 1;
    constexpr int lda = 4;
    constexpr size_t aSize = n * lda * sizeof(float);
    constexpr size_t xSize = n * sizeof(float);

    std::vector<float> hA = {
        1.0f, 2.0f, 4.0f, 7.0f,
        0.0f, 3.0f, 5.0f, 8.0f,
        0.0f, 0.0f, 6.0f, 9.0f,
        0.0f, 0.0f, 0.0f, 10.0f};
    std::vector<float> hX = {1.0f, 4.0f, 9.0f, 16.0f};

    void* rawA = nullptr;
    aclError aclRet;
    aclRet = aclrtMalloc(&rawA, aSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for A failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dAPtr(rawA, aclrtFree);

    void* rawX = nullptr;
    aclRet = aclrtMalloc(&rawX, xSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for x failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dXPtr(rawX, aclrtFree);

    aclRet = aclrtMemcpy(dAPtr.get(), aSize, hA.data(), aSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for A failed. ERROR: %d\n", aclRet); return aclRet);

    aclRet = aclrtMemcpy(dXPtr.get(), xSize, hX.data(), xSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for x failed. ERROR: %d\n", aclRet); return aclRet);

    blasRet = aclblasStrsv(
        static_cast<aclblasHandle_t>(handlePtr.get()), ACLBLAS_LOWER, ACLBLAS_OP_N, ACLBLAS_NON_UNIT,
        n, static_cast<const float*>(dAPtr.get()), lda, static_cast<float*>(dXPtr.get()), incx);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasStrsv failed. ERROR: %d\n", blasRet);
              return blasRet);

    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    std::vector<float> xResult(n, 0.0f);
    aclRet = aclrtMemcpy(xResult.data(), xSize, dXPtr.get(), xSize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy result failed. ERROR: %d\n", aclRet); return aclRet);
    for (int i = 0; i < n; i++) {
        LOG_PRINT("x[%d] = %f\n", i, xResult[i]);
    }

    LOG_PRINT("aclblasStrsv test passed\n");
    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasStrsvTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasStrsvTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

### aclblasCtrsv

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported (arch22)
- Atlas A2 training products / Atlas A2 inference products: supported (arch22)

#### Function Prototype

```cpp
aclblasStatus_t aclblasCtrsv(aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, aclblasDiagType_t diag, int n, const aclblasComplex* A, int lda, aclblasComplex* x, int incx)
```

Solves `op(A) * x = b`, overwriting the input vector b in place with the solution x. A is stored in column-major order,
with `A[i + j * lda]` denoting row i, column j; both the real and imaginary parts of complex numbers are float32.

#### Parameter Description

| Parameter | Input/Output | Type | Description |
| --- | --- | --- | --- |
| handle | Input | aclblasHandle_t | Valid BLAS handle, bound to the execution stream through aclblasSetStream, Host memory |
| uplo | Input | aclblasFillMode_t | ACLBLAS_UPPER / ACLBLAS_LOWER, referencing only the corresponding triangle, Host memory |
| trans | Input | aclblasOperation_t | ACLBLAS_OP_N / ACLBLAS_OP_T / ACLBLAS_OP_C, denoting A / transposition / conjugate transposition respectively, Host memory |
| diag | Input | aclblasDiagType_t | ACLBLAS_NON_UNIT / ACLBLAS_UNIT; UNIT does not read the diagonal elements of A, Host memory |
| n | Input | int | Matrix order, n >= 0, Host memory |
| A | Input | const aclblasComplex* (COMPLEX64) | Read-only column-major matrix, with a physical capacity of at least lda*n elements, Device memory |
| lda | Input | int | lda >= max(1,n), supporting tail-column padding, Host memory |
| x | Input/Output | aclblasComplex* (COMPLEX64) | In-place vector, with a physical capacity of at least 1+(n-1)*abs(incx) elements when n>0, Device memory |
| incx | Input | int | Non-zero stride, which can be positive or negative; for a negative stride, x still points to the start of the allocation region, Host memory |

#### Constraint Description

- The scalar parameters satisfy the conditions in the table; for a negative stride, the i-th logical element is located at `(n-1-i)*abs(incx)`, with stride gaps unchanged.
- When n>0, A/x must point to independent device buffers with sufficient capacity. Capacity computation must use a sufficiently wide integer type.
- The caller must ensure that the NON_UNIT diagonal is non-zero; the operator detects no singularity or near-singularity; only the specified triangle is referenced.
- A null handle returns ACLBLAS_STATUS_HANDLE_IS_NULLPTR; invalid enumerations, n, lda, or incx, or null A/x when n>0 return ACLBLAS_STATUS_INVALID_VALUE.
- Success is returned when n=0 and the scalar parameters are valid, allowing null A/x, without accessing device data or dispatching the kernel.
- The API is executed asynchronously, and the stream corresponding to the handle must be synchronized before reading back x.
- The 950PR implementation selects the path by size, diag, and workspace at runtime. 4096 is a cache boundary, not an API size upper limit; it falls back to the path requiring no extra workspace when the workspace is insufficient.

#### Invocation Example

The following is a compilable example using AclContext and std::unique_ptr to manage resources.
For the build steps, see [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md), and for the ST steps, see [Ctrsv Test Description](../../test/trsv/ctrsv/README_en.md).

```cpp
#include <cmath>
#include <cstdio>
#include <memory>
#include <type_traits>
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
int aclblasCtrsvTest(AclContext& ctx)
{
    aclrtStream stream = ctx.Stream();

    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCreate failed. ERROR: %d\n", blasRet);
              return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasHandle_t>::type, decltype(&aclblasDestroy)> handlePtr(
        rawHandle, aclblasDestroy);

    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handlePtr.get()), stream);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSetStream failed. ERROR: %d\n", blasRet);
              return blasRet);

    constexpr int n = 2;
    constexpr int incx = 1;
    constexpr int lda = 2;
    constexpr size_t aSize = n * lda * sizeof(aclblasComplex);
    constexpr size_t xSize = n * sizeof(aclblasComplex);

    // Column-major lower triangle: [[2, 0], [1+i, 3]].
    std::vector<aclblasComplex> hA = {{2.0f, 0.0f}, {1.0f, 1.0f}, {0.0f, 0.0f}, {3.0f, 0.0f}};
    std::vector<aclblasComplex> hX = {{2.0f, 2.0f}, {6.0f, -1.0f}};

    void* rawA = nullptr;
    aclError aclRet;
    aclRet = aclrtMalloc(&rawA, aSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for A failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dAPtr(rawA, aclrtFree);

    void* rawX = nullptr;
    aclRet = aclrtMalloc(&rawX, xSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for x failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dXPtr(rawX, aclrtFree);

    aclRet = aclrtMemcpy(dAPtr.get(), aSize, hA.data(), aSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for A failed. ERROR: %d\n", aclRet); return aclRet);

    aclRet = aclrtMemcpy(dXPtr.get(), xSize, hX.data(), xSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for x failed. ERROR: %d\n", aclRet); return aclRet);

    blasRet = aclblasCtrsv(
        static_cast<aclblasHandle_t>(handlePtr.get()), ACLBLAS_LOWER, ACLBLAS_OP_N, ACLBLAS_NON_UNIT,
        n, static_cast<const aclblasComplex*>(dAPtr.get()), lda, static_cast<aclblasComplex*>(dXPtr.get()), incx);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCtrsv failed. ERROR: %d\n", blasRet);
              return blasRet);

    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    std::vector<aclblasComplex> xResult(n);
    aclRet = aclrtMemcpy(xResult.data(), xSize, dXPtr.get(), xSize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy result failed. ERROR: %d\n", aclRet); return aclRet);
    for (int i = 0; i < n; i++) {
        LOG_PRINT("x[%d] = (%f, %f)\n", i, xResult[i].real, xResult[i].imag);
    }

    CHECK_RET(std::abs(xResult[0].real - 1.0f) < 1e-5f && std::abs(xResult[0].imag - 1.0f) < 1e-5f &&
              std::abs(xResult[1].real - 2.0f) < 1e-5f && std::abs(xResult[1].imag + 1.0f) < 1e-5f,
              LOG_PRINT("Unexpected solution\n"); return 1);
    LOG_PRINT("aclblasCtrsv test passed\n");
    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasCtrsvTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasCtrsvTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

- Atlas A2/A3 (Arch22) also rejects `incx == INT_MIN` in addition to `incx != 0`, returning `ACLBLAS_STATUS_INVALID_VALUE`; the current implementation of Ascend 950 (Arch35) does not perform this special rejection.
