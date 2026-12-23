# Gemv Operator

## Operator Overview

The Gemv (General Matrix-Vector multiplication) operator implements the multiplication of a general matrix and a vector.

Mathematical expression:

```text
y = alpha * op(A) * x + beta * y
```

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasSgemv | Single-precision floating-point matrix-vector multiplication |
| aclblasCgemv | Complex matrix-vector multiplication |

## Operator Execution APIs

### aclblasSgemv

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasSgemv(aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const float *alpha, const float *A, int lda, const float *x, int incx, const float *beta, float *y, int incy)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, Host memory |
| trans | Input | aclblasOperation_t | Operation type on the matrix: ACLBLAS_OP_N (no transposition), ACLBLAS_OP_T (transposition), ACLBLAS_OP_C (conjugate transposition, equivalent to transposition for real values), Host memory |
| m | Input | int | Number of rows of matrix A, m >= 0, Host memory |
| n | Input | int | Number of columns of matrix A, n >= 0, Host memory |
| alpha | Input | const float* (FP32) | Scalar alpha, cannot be nullptr, Host memory |
| A | Input | const float* (FP32) | Column-major m x n matrix, with dimensions lda x n, Device memory; it must be non-nullptr when m > 0 and n > 0, and can be nullptr otherwise |
| lda | Input | int | Leading dimension of matrix A, lda >= max(1, m), Host memory |
| x | Input | const float* (FP32) | Input vector, with logical length n when trans=N and m when trans=T/C; it must be non-nullptr when the logical length is greater than 0, and can be nullptr otherwise, Device memory |
| incx | Input | int | Element stride of vector x, incx != 0, supporting positive and negative values, Host memory |
| beta | Input | const float* (FP32) | Scalar beta, cannot be nullptr. If beta == 0, the input value of y is not used; a y of positive length is still the output buffer and must be writable, Host memory |
| y | Input/Output | float* (FP32) | Input/output vector, with logical length m when trans=N and n when trans=T/C; it must be non-nullptr when the logical length is greater than 0, and can be nullptr otherwise, Device memory |
| incy | Input | int | Element stride of vector y, incy != 0, supporting positive and negative values, Host memory |

#### Constraint Description

- m >= 0 and n >= 0
- lda >= max(1, m)
- incx and incy are non-zero and not `INT32_MIN`; the vector span `(len - 1) * |inc|` must not exceed `INT32_MAX`
- alpha and beta cannot be nullptr
- After parameter validation passes, if m == 0 or n == 0, ACLBLAS_STATUS_SUCCESS is returned with a quick return; the computation is not started, and y keeps its value before the invocation, even if its logical length is greater than 0
- On arch22, when alpha == 0, y = beta * y is computed and the A/x data read is skipped; when beta == 0, y is overwritten directly, and when beta == 1, y remains unchanged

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

int aclblasSgemvTest(AclContext& ctx)
{
    constexpr int m = 2;
    constexpr int n = 2;
    constexpr int lda = 2;
    constexpr int incx = 1;
    constexpr int incy = 1;
    constexpr size_t aSize = lda * n * sizeof(float);
    constexpr size_t xSize = n * sizeof(float);
    constexpr size_t ySize = m * sizeof(float);
    float alpha = 1.0f;
    float beta = 0.0f;

    // A is stored in column-major order: [[1,3],[2,4]]
    float hA[lda * n] = {1.0f, 2.0f, 3.0f, 4.0f};
    float hX[n] = {1.0f, 1.0f};
    float hY[m] = {0.0f, 0.0f};

    void *rawA = nullptr;
    auto aclRet = aclrtMalloc(&rawA, aSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dA(rawA);

    void *rawX = nullptr;
    aclRet = aclrtMalloc(&rawX, xSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dX(rawX);

    void *rawY = nullptr;
    aclRet = aclrtMalloc(&rawY, ySize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dY(rawY);

    aclRet = aclrtMemcpy(dA.get(), aSize, hA, aSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    aclRet = aclrtMemcpy(dX.get(), xSize, hX, xSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);
    std::unique_ptr<void, AclblasHandleDeleter> handle(rawHandle);

    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handle.get()), ctx.Stream());
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    blasRet = aclblasSgemv(
        static_cast<aclblasHandle_t>(handle.get()), ACLBLAS_OP_N, m, n, &alpha,
        static_cast<const float*>(dA.get()), lda,
        static_cast<const float*>(dX.get()), incx, &beta,
        static_cast<float*>(dY.get()), incy);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    aclRet = aclrtSynchronizeStream(ctx.Stream());
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    aclRet = aclrtMemcpy(hY, ySize, dY.get(), ySize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    // Expected result: y = A*x = {4, 6}
    for (int i = 0; i < m; i++) {
        printf("y[%d] = %f\n", i, hY[i]);
    }

    return 0;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasSgemvTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    return 0;
}
```

### aclblasCgemv

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasCgemv(aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const aclblasComplex *alpha, const aclblasComplex *A, int lda, const aclblasComplex *x, int incx, const aclblasComplex *beta, aclblasComplex *y, int incy)
```

`m`, `n`, `lda`, `incx`, and `incy` keep using the `int` type of the existing public API, consistent with the declarations in [cann_ops_blas.h](../../include/cann_ops_blas.h). When invoking the API, the values of these parameters must be within the value range of `int`.

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, Host memory |
| trans | Input | aclblasOperation_t | Operation type on the matrix: ACLBLAS_OP_N (no transposition), ACLBLAS_OP_T (transposition), ACLBLAS_OP_C (conjugate transposition, transposing first and then taking the conjugate element-wise), Host memory |
| m | Input | int | Number of rows of matrix A, m >= 0, Host memory |
| n | Input | int | Number of columns of matrix A, n >= 0, Host memory |
| alpha | Input | const aclblasComplex* (COMPLEX64) | Complex scalar alpha, cannot be nullptr; arch22 (Atlas A2/A3) can be located in Host or Device memory, while arch35 (Ascend 950PR/950DT) must be located in Host memory |
| A | Input | const aclblasComplex* (COMPLEX64) | Column-major complex matrix, with array dimensions lda x n, where the first m x n part is the valid coefficient matrix, Device memory |
| lda | Input | int | Leading dimension of matrix A, lda >= max(1, m), Host memory |
| x | Input | const aclblasComplex* (COMPLEX64) | Input vector, with logical length n when trans=N and m when trans=T/C, Device memory |
| incx | Input | int | Element stride of vector x, incx != 0, Host memory |
| beta | Input | const aclblasComplex* (COMPLEX64) | Complex scalar beta, cannot be nullptr. If beta == (0,0), the input value of y is not used; arch22 (Atlas A2/A3) can be located in Host or Device memory, while arch35 (Ascend 950PR/950DT) must be located in Host memory |
| y | Input/Output | aclblasComplex* (COMPLEX64) | Input/output vector, overwritten in place, with logical length m when trans=N and n when trans=T/C, Device memory |
| incy | Input | int | Element stride of vector y, incy != 0, Host memory |

#### Constraint Description

- m >= 0 and n >= 0
- lda >= max(1, m)
- incx != 0 and incy != 0
- For `x` or `y` with a logical length of `len`, the device buffer should contain at least `1 + (len - 1) * |inc|` `aclblasComplex` elements (`len > 0`; `x` uses `incx`, and `y` uses `incy`). For a positive stride, logical element `i` is located at `base[i * inc]`; for the negative stride supported by Ascend 950PR, logical element `i` is located at `base[(len - 1 - i) * |inc|]`. For example, when `trans=N`, `m=n=64`, `incx=2`, and `incy=3`, x and y require at least 127 and 190 complex elements respectively.
- alpha and beta cannot be nullptr
- Atlas A2/A3 (arch22) supports Host or Device scalars; a Device scalar is read D2H and synchronized by the stream bound to the handle, and the computation has been completed when the function returns.
- Ascend 950PR/950DT (arch35) supports only Host scalars; the computation task is asynchronously dispatched to the stream bound to the handle, and this stream must be synchronized before reading or reusing Device y after the function returns.
- Ascend 950PR supports positive and negative strides, with negative strides traversed in reverse according to Netlib semantics
- On Ascend 950PR, ACLBLAS_STATUS_INVALID_ENUM is returned when trans is not within {ACLBLAS_OP_N, ACLBLAS_OP_T, ACLBLAS_OP_C}
- On Ascend 950PR, m == 0 or n == 0 is a valid quick return; when alpha == (0,0) and beta == (1,0), y is not written; when alpha == (0,0) and beta != (1,0), only y = beta * y is computed, without reading A or x; when beta == (0,0), the input value of y is not read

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

int aclblasCgemvTest(AclContext& ctx)
{
    constexpr int m = 2;
    constexpr int n = 2;
    constexpr int lda = 2;
    constexpr int incx = 1;
    constexpr int incy = 1;
    constexpr size_t aSize = static_cast<size_t>(lda) * n * sizeof(aclblasComplex);
    constexpr size_t xSize = static_cast<size_t>(n) * sizeof(aclblasComplex);
    constexpr size_t ySize = static_cast<size_t>(m) * sizeof(aclblasComplex);
    aclblasComplex alpha = {1.0f, 0.0f};
    aclblasComplex beta = {0.0f, 0.0f};

    // A stores a complex matrix in column-major order: [[1+0i,3+0i],[2+0i,4+0i]]
    aclblasComplex hA[lda * n] = {{1.0f, 0.0f}, {2.0f, 0.0f}, {3.0f, 0.0f}, {4.0f, 0.0f}};
    aclblasComplex hX[n] = {{1.0f, 0.0f}, {1.0f, 0.0f}};
    aclblasComplex hY[m] = {{0.0f, 0.0f}, {0.0f, 0.0f}};

    void *rawA = nullptr;
    auto aclRet = aclrtMalloc(&rawA, aSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dA(rawA);

    void *rawX = nullptr;
    aclRet = aclrtMalloc(&rawX, xSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dX(rawX);

    void *rawY = nullptr;
    aclRet = aclrtMalloc(&rawY, ySize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dY(rawY);

    aclRet = aclrtMemcpy(dA.get(), aSize, hA, aSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    aclRet = aclrtMemcpy(dX.get(), xSize, hX, xSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);
    std::unique_ptr<void, AclblasHandleDeleter> handle(rawHandle);

    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handle.get()), ctx.Stream());
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    blasRet = aclblasCgemv(
        static_cast<aclblasHandle_t>(handle.get()), ACLBLAS_OP_N, m, n, &alpha,
        static_cast<const aclblasComplex*>(dA.get()), lda,
        static_cast<const aclblasComplex*>(dX.get()), incx, &beta,
        static_cast<aclblasComplex*>(dY.get()), incy);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    aclRet = aclrtSynchronizeStream(ctx.Stream());
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    aclRet = aclrtMemcpy(hY, ySize, dY.get(), ySize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    // Expected result: y = A*x = {(4,0), (6,0)}
    for (int64_t i = 0; i < m; i++) {
        printf("y[%lld] = (%f, %f)\n", static_cast<long long>(i), hY[i].real, hY[i].imag);
    }

    return 0;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasCgemvTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    return 0;
}
```

- ACLBLAS_STATUS_INVALID_VALUE is returned when trans is not within {ACLBLAS_OP_N, ACLBLAS_OP_T, ACLBLAS_OP_C}
