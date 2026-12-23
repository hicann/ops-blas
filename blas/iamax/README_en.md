# Iamax Operator

## Operator Overview

The Iamax operator implements the search for the index of the element with the maximum absolute value in a vector, with the core operation being traversing the vector, taking absolute values, and comparing magnitudes. This operator returns a 1-based index, following the BLAS convention, and is commonly used in pivot selection and iterative algorithms.

Mathematical expression (the return value uses a 1-based index):

```text
aclblasIsamax: result = 1 + argmax_i |x[i]|
aclblasIcamax: result = 1 + argmax_i (|Re(x[i])| + |Im(x[i])|)
```

When the comparison values of multiple elements are equal, both APIs return the index of the earliest-occurring element.

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasIsamax | Finds the 1-based index of the element with the maximum absolute value in an FP32 vector |
| aclblasIcamax | Finds the 1-based index of the element with the maximum complex absolute-value sum in a COMPLEX64 vector |

## Operator Execution APIs

### aclblasIsamax

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasIsamax(aclblasHandle_t handle, int n, const float *x, int incx, int *result)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| n | Input | int | Number of vector elements, Host memory |
| x | Input | const float* | Device pointer to a float vector, Device memory |
| incx | Input | int | Stride between adjacent elements in vector x, Host memory |
| result | Output | int* | 1-based index of the element with the maximum absolute value, Device memory |

#### Constraint Description

- ACLBLAS_STATUS_INVALID_VALUE is returned when n < 0
- When n = 0 or incx < 1, the device memory of result is written to 0 before the function returns, and ACLBLAS_STATUS_SUCCESS is returned
- handle cannot be nullptr
- x and result cannot be nullptr
- The kernel of Atlas A2 / Atlas A3 (Arch22) reads x as contiguous memory and supports only incx = 1; ACLBLAS_STATUS_INVALID_VALUE is returned when n > 0 and incx > 1, and the kernel is not launched. Arch35 supports any stride with incx >= 1
- In normal computation (n > 0 and incx >= 1), Arch22 synchronizes the stream bound to the handle before the function returns; Arch35 only enqueues the kernel into that stream and returns. Callers of Arch35 must synchronize that stream before reading result
- When multiple elements have the same absolute value, the element with the smallest index is returned
- The normal computation path of Ascend 950PR / 950DT (Arch35) (n > 0 and incx >= 1) requires `(n - 1) * incx <= INT32_MAX`; when this address span limit is exceeded, ACLBLAS_STATUS_INVALID_VALUE is returned before the kernel is dispatched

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

int aclblasIsamaxTest(AclContext& ctx)
{
    constexpr int n = 5;
    constexpr int incx = 1;
    constexpr size_t xBytes = n * sizeof(float);

    float hX[n] = {1.0f, -5.0f, 3.0f, -4.0f, 2.0f};

    void *rawX = nullptr;
    auto aclRet = aclrtMalloc(&rawX, xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dX(rawX);

    void *rawResult = nullptr;
    aclRet = aclrtMalloc(&rawResult, sizeof(int), ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dResult(rawResult);

    aclRet = aclrtMemcpy(dX.get(), xBytes, hX, xBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);
    std::unique_ptr<void, AclblasHandleDeleter> handle(rawHandle);

    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handle.get()), ctx.Stream());
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    blasRet = aclblasIsamax(
        static_cast<aclblasHandle_t>(handle.get()), n,
        static_cast<const float*>(dX.get()), incx,
        static_cast<int*>(dResult.get()));
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    aclRet = aclrtSynchronizeStream(ctx.Stream());
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    int result = 0;
    aclRet = aclrtMemcpy(&result, sizeof(int), dResult.get(), sizeof(int), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    // Expected result: 2 (1-based index, |-5| is the maximum)
    printf("isamax result = %d\n", result);

    return 0;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasIsamaxTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    return 0;
}
```

### aclblasIcamax

#### Product Support

| Product | Supported |
|------|:--------:|
| Ascend 950PR / Ascend 950DT | Supported |
| Atlas A3 training products / Atlas A3 inference products | Supported |
| Atlas A2 training products / Atlas A2 inference products | Supported |

#### Function Description

Finds the element with the maximum `|Re(x)| + |Im(x)|` in a single-precision complex vector, and asynchronously writes the 1-based
index of the earliest-occurring position into `result`. For example, for the input `[(1, -1), (-4, 2), (3, -3)]`, the comparison values
of the last two elements are both 6, and the API returns the index 2 of the earliest-occurring position.

#### Function Prototype

```cpp
aclblasStatus_t aclblasIcamax(
    aclblasHandle_t handle, int n, const aclblasComplex *x, int incx, int *result)
```

#### Parameter Description

| Parameter | Input/Output | Type | Location | Description |
|--------|----------|---------|----------|------|
| handle | Input | aclblasHandle_t | Host | Created ops-blas handle, carrying the execution stream |
| n | Input | int | Host | Number of logical complex elements in the vector, required to be `n >= 0` |
| x | Input | const aclblasComplex* | Device | COMPLEX64 input vector; adjacent logical elements are specified by `incx` |
| incx | Input | int | Host | Physical stride of adjacent logical elements within `x` |
| result | Output | int* | Device | A single INT32 result; in normal computation its range is `[1, n]` |

#### Constraint Description

- When `handle` is null, `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` is returned.
- When `n < 0`, `result` is null, or `x` is null in normal computation, `ACLBLAS_STATUS_INVALID_VALUE` is returned.
- When `n = 0` or `incx <= 0`, `x` is not read, `result` is asynchronously written to 0, and success is returned; in this case, `result` still cannot be null.
- Each element is compared by `|Re| + |Im|`, without using the Euclidean norm.
- When the comparison values are equal, the smallest logical index is returned.
- For NaN, the Netlib rule is followed: if the comparison value of the first term is NaN, 1 is returned; otherwise, subsequent NaN values are ignored, and the earliest-occurring maximum among the remaining elements is selected. For the reference library configuration, see `test/iamax/icamax/README_en.md`.
- When multiple Inf values are tied, the first Inf is returned.
- Before reading result, the caller needs to synchronize the stream bound to the handle.
- When `n > 0` and `incx > 0`, if `(n - 1) * incx` exceeds `INT32_MAX`, `ACLBLAS_STATUS_INVALID_VALUE` is returned and the kernel is not launched.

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
        }
        if (deviceSet_) {
            aclrtResetDevice(deviceId_);
        }
        if (aclInited_) {
            aclFinalize();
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

int aclblasIcamaxTest(AclContext& ctx)
{
    constexpr int n = 3;
    constexpr int incx = 1;
    aclblasComplex hX[n] = {{1.0F, -1.0F}, {-4.0F, 2.0F}, {3.0F, -3.0F}};
    constexpr size_t xBytes = sizeof(hX);

    void* rawX = nullptr;
    auto aclRet = aclrtMalloc(&rawX, xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dX(rawX);

    void* rawResult = nullptr;
    aclRet = aclrtMalloc(&rawResult, sizeof(int), ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dResult(rawResult);

    aclRet = aclrtMemcpy(dX.get(), xBytes, hX, xBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);
    std::unique_ptr<void, AclblasHandleDeleter> handle(rawHandle);

    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handle.get()), ctx.Stream());
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    blasRet = aclblasIcamax(
        static_cast<aclblasHandle_t>(handle.get()), n,
        static_cast<const aclblasComplex*>(dX.get()), incx,
        static_cast<int*>(dResult.get()));
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    aclRet = aclrtSynchronizeStream(ctx.Stream());
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    int result = 0;
    aclRet = aclrtMemcpy(&result, sizeof(int), dResult.get(), sizeof(int), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    // Expected result: 2 (the comparison values of the last two elements are both 6; the earliest-occurring position is returned)
    std::printf("icamax result = %d\n", result);
    return 0;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasIcamaxTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    return 0;
}
```
