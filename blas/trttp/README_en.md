# Trttp Operator

## Operator Overview

The Trttp (Triangular matrix, Regular storage To Triangular matrix, Packed format) operator compresses a regular two-dimensional triangular matrix into packed format storage. It is a LAPACK-style format conversion operator.

Mathematical expression:

```text
A(lda x n) -> AP(n*(n+1)/2, packed format)
```

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasStrttp | Single-precision real-valued regular triangular matrix compressed to packed format |
| aclblasCtrttp | Single-precision complex (complex64) regular triangular matrix compressed to packed format |

## Operator Execution APIs

### aclblasStrttp

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasStrttp(aclblasHandle_t handle, aclblasFillMode_t uplo, int n, const float *A, int lda, float *AP)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| uplo | Input | aclblasFillMode_t | Triangular storage mode: ACLBLAS_UPPER(121), ACLBLAS_LOWER(122), Host memory |
| n | Input | int | Order of the square matrix, Host memory |
| A | Input | const float* (FP32) | Regular triangular matrix, with dimensions lda × n, Device memory |
| lda | Input | int | Leading dimension of A, lda >= max(1, n), Host memory |
| AP | Output | float* (FP32) | Output packed format, of length n*(n+1)/2, Device memory |

#### Constraint Description

- n >= 0
- lda >= max(1, n) when n > 0; success is returned when n == 0, without accessing A/AP and without validating lda
- uplo must be ACLBLAS_UPPER or ACLBLAS_LOWER; uplo is validated even when n == 0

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
    using pointer = aclblasHandle_t;

    void operator()(aclblasHandle_t handle) const
    {
        if (handle != nullptr) {
            aclblasDestroy(handle);
        }
    }
};

int aclblasStrttpTest(AclContext& ctx)
{
    constexpr int n = 3;
    constexpr int lda = 3;
    constexpr size_t aSize = lda * n * sizeof(float);
    constexpr size_t apSize = n * (n + 1) / 2 * sizeof(float);

    // A stores the upper triangular part in column-major order: [[1,2,3],[0,5,6],[0,0,9]]
    float hA[lda * n] = {
        1.0f, 0.0f, 0.0f,
        2.0f, 5.0f, 0.0f,
        3.0f, 6.0f, 9.0f
    };
    float hAP[n * (n + 1) / 2] = {0.0f};

    void *rawA = nullptr;
    auto aclRet = aclrtMalloc(&rawA, aSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dA(rawA);

    void *rawAP = nullptr;
    aclRet = aclrtMalloc(&rawAP, apSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dAP(rawAP);

    aclRet = aclrtMemcpy(dA.get(), aSize, hA, aSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasHandle_t>::type, AclblasHandleDeleter> handle(rawHandle);

    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handle.get()), ctx.Stream());
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    blasRet = aclblasStrttp(
        static_cast<aclblasHandle_t>(handle.get()), ACLBLAS_UPPER, n,
        static_cast<const float*>(dA.get()), lda, static_cast<float*>(dAP.get()));
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    aclRet = aclrtSynchronizeStream(ctx.Stream());
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    aclRet = aclrtMemcpy(hAP, apSize, dAP.get(), apSize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    // Expected result (packing the upper triangle by column): 1 2 5 3 6 9
    for (int i = 0; i < n * (n + 1) / 2; i++) {
        printf("AP[%d] = %f\n", i, hAP[i]);
    }

    return 0;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasStrttpTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    return 0;
}
```

### aclblasCtrttp

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: not supported
- Atlas A2 training products / Atlas A2 inference products: not supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasCtrttp(aclblasHandle_t handle, aclblasFillMode_t uplo, const int n, const aclblasComplex *A, const int lda, aclblasComplex *AP)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| uplo | Input | aclblasFillMode_t | Triangular storage mode: ACLBLAS_UPPER(121), ACLBLAS_LOWER(122), Host memory |
| n | Input | int | Order of the square matrix, Host memory |
| A | Input | const aclblasComplex* (COMPLEX64) | Regular triangular matrix, with dimensions lda × n, column-major, Device memory, referencing only the triangle specified by uplo |
| lda | Input | int | Leading dimension of A, lda >= max(1, n), Host memory |
| AP | Output | aclblasComplex* (COMPLEX64) | Output packed format, of length n*(n+1)/2, Device memory, not reusing the memory of A |

#### Constraint Description

- `n >= 0`, with `ACLBLAS_STATUS_INVALID_VALUE` returned when `n < 0`
- `lda >= max(1, n)`; `lda >= 1` is also required when `n = 0`, that is, `ACLBLAS_STATUS_INVALID_VALUE` is returned when `n = 0` and `lda = 0`
- `uplo` must be `ACLBLAS_UPPER` or `ACLBLAS_LOWER`, with `ACLBLAS_STATUS_INVALID_VALUE` returned for invalid enumerations (consistent with cuBLAS `cublasCtrttp`, not returning `ACLBLAS_STATUS_INVALID_ENUM`)
- `n = 0` with `lda >= 1` is a valid no-op, without accessing A / AP; `ACLBLAS_STATUS_INVALID_VALUE` is returned when A and AP are `nullptr` when `n > 0`
- Only the triangle specified by uplo is read, with the other triangle of A and the lda padding rows not read; AP writes the full n(n+1)/2 elements, with no out-of-bounds writes at the tail
- A and AP must not overlap; this operator is pure data movement, with the real/imaginary parts of the output bitwise equal to the input (including Inf/NaN payloads)
- Packed offsets: UPPER is `AP[j*(j+1)/2 + i] = A(i,j)` (i <= j), and LOWER is `AP[j*n - j*(j-1)/2 + (i-j)] = A(i,j)` (j <= i)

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
    using pointer = aclblasHandle_t;

    void operator()(aclblasHandle_t handle) const
    {
        if (handle != nullptr) {
            aclblasDestroy(handle);
        }
    }
};

int aclblasCtrttpTest(AclContext& ctx)
{
    constexpr int n = 3;
    constexpr int lda = 3;
    constexpr size_t aSize = static_cast<size_t>(lda) * n * sizeof(aclblasComplex);
    constexpr size_t apSize = static_cast<size_t>(n) * (n + 1) / 2 * sizeof(aclblasComplex);

    // A is stored in column-major order: column 0 is (1+1i, 0, 0), column 1 is (2+2i, 5+5i, 0), column 2 is (3+3i, 6+6i, 9+9i)
    aclblasComplex hA[lda * n] = {
        {1.0f, 1.0f}, {0.0f, 0.0f}, {0.0f, 0.0f},
        {2.0f, 2.0f}, {5.0f, 5.0f}, {0.0f, 0.0f},
        {3.0f, 3.0f}, {6.0f, 6.0f}, {9.0f, 9.0f}
    };
    aclblasComplex hAP[n * (n + 1) / 2] = {};

    void *rawA = nullptr;
    auto aclRet = aclrtMalloc(&rawA, aSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dA(rawA);

    void *rawAP = nullptr;
    aclRet = aclrtMalloc(&rawAP, apSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dAP(rawAP);

    aclRet = aclrtMemcpy(dA.get(), aSize, hA, aSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);
    std::unique_ptr<void, AclblasHandleDeleter> handle(rawHandle);

    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handle.get()), ctx.Stream());
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    blasRet = aclblasCtrttp(
        static_cast<aclblasHandle_t>(handle.get()), ACLBLAS_UPPER, n,
        static_cast<const aclblasComplex*>(dA.get()), lda, static_cast<aclblasComplex*>(dAP.get()));
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    aclRet = aclrtSynchronizeStream(ctx.Stream());
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    aclRet = aclrtMemcpy(hAP, apSize, dAP.get(), apSize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    // Expected result (packing the upper triangle by column): (1+1i) (2+2i) (5+5i) (3+3i) (6+6i) (9+9i)
    for (int i = 0; i < n * (n + 1) / 2; i++) {
        printf("AP[%d] = %f + %fi\n", i, hAP[i].real, hAP[i].imag);
    }

    return 0;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasCtrttpTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    return 0;
}
```
