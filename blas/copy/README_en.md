# Copy Operator

## Operator Overview

Vector copy operator that implements the vector data movement `Y = X`.

Mathematical expression:

```text
Y[i] = X[i],   for i = 0, 1, ..., N-1
```

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasScopy | Single-precision floating-point vector copy |
| aclblasCcopy | Bitwise copy of a single-precision complex vector |

## Operator Execution APIs

### aclblasCcopy

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasCcopy(aclblasHandle_t handle, int n, const aclblasComplex* x, int incx, aclblasComplex* y, int incy)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| n | Input | int | Number of complex elements, Host memory |
| x | Input | const aclblasComplex* (FP32 complex) | Source vector, read-only, Device memory |
| incx | Input | int | Stride of complex elements in X, which can be positive or negative, Host memory |
| y | Output | aclblasComplex* (FP32 complex) | Destination vector; only logical destination elements are overwritten, Device memory |
| incy | Input | int | Stride of complex elements in Y, which can be positive or negative, Host memory |

#### Constraint Description

- `n >= 0`; `n == 0` is a valid no-op, in which case handle, x, y, incx, and incy are not accessed.
- When `n > 0`, handle, x, and y cannot be nullptr, and `incx` and `incy` cannot be 0; when `n == 0`, strides are not validated (they can be 0).
- When `n > 0`, the physical lengths of x and y must each be at least `1 + (n - 1) * abs(incx)` and
  `1 + (n - 1) * abs(incy)` complex elements. A negative stride follows BLAS semantics: traversal goes from the logical first element at the high address of the physical span
  toward lower addresses, and the caller still passes in the base address of the physical span.

`aclblasCcopy` copies the two 32-bit components of each complex64 value in their original bit patterns, so NaN payload, Inf,
and signed zeros are all kept bit-exact. For strided writes, the stride gaps in `y` remain unchanged from their contents before the call.

The function is asynchronously dispatched on the stream bound to `handle`. Before reading the output, the caller must synchronize the corresponding stream.

### aclblasScopy

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasScopy(aclblasHandle_t handle, int n, const float *x, int incx, float *y, int incy)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| n | Input | int | Vector length (number of elements), Host memory |
| x | Input | const float* (FP32) | Source vector X, read-only, Device memory |
| incx | Input | int | Stride of elements in X (in units of float elements). It cannot be 0 when `n > 0`, Host memory |
| y | Output | float* (FP32) | Destination vector Y, writable, Device memory |
| incy | Input | int | Stride of elements in Y (in units of float elements). It cannot be 0 when `n > 0`, Host memory |

#### Constraint Description

- When `n < 0`, `ACLBLAS_STATUS_INVALID_VALUE` is returned.
- When `n == 0`, it is a valid no-op and `ACLBLAS_STATUS_SUCCESS` is returned directly; `handle`, `x`, `y`, `incx`, or `incy` is not accessed.
- When `n > 0`, `handle`, `x`, and `y` cannot be `nullptr`, and `incx` and `incy` must be non-zero.
- When `n > 0`, the physical lengths of x and y must each be at least
  `1 + (n - 1) * abs(incx)` and `1 + (n - 1) * abs(incy)` float elements.
  A negative stride follows BLAS semantics: traversal goes from the logical first element at the high address of the physical span toward lower addresses, and the caller passes in the base address of the physical span.

An `aclblasScopy` call with `n > 0` is executed asynchronously on the stream bound to the handle. Before reading or reusing y, the caller must synchronize the corresponding stream.

#### Invocation Example

The sample code is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

```cpp
#include <cstdio>
#include <memory>
#include <vector>
#include <type_traits>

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

int aclblasScopyTest(AclContext& ctx)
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
    int n = 5;
    int incx = 1;
    int incy = 1;
    std::vector<float> xHostData = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
    size_t dataBytes = n * sizeof(float);

    // 3. Allocate Device memory and copy data
    void* rawMemX = nullptr;
    auto aclRet = aclrtMalloc(&rawMemX, dataBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for x failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> xDevicePtr(rawMemX, aclrtFree);

    void* rawMemY = nullptr;
    aclRet = aclrtMalloc(&rawMemY, dataBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for y failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> yDevicePtr(rawMemY, aclrtFree);

    aclRet = aclrtMemcpy(xDevicePtr.get(), dataBytes, xHostData.data(), dataBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for x failed. ERROR: %d\n", aclRet); return aclRet);

    // 4. Invoke aclblasScopy
    blasRet = aclblasScopy(
        static_cast<aclblasHandle_t>(handlePtr.get()), n,
        static_cast<const float*>(xDevicePtr.get()), incx,
        static_cast<float*>(yDevicePtr.get()), incy);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasScopy failed. ERROR: %d\n", blasRet);
              return blasRet);

    // 5. Synchronize and wait for the task execution to complete
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    // 6. Copy the result from the Device back to the Host and print it
    std::vector<float> resultData(n, 0);
    aclRet = aclrtMemcpy(resultData.data(), dataBytes, yDevicePtr.get(), dataBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", aclRet);
              return aclRet);
    for (int i = 0; i < n; i++) {
        LOG_PRINT("result[%d] is: %f\n", i, resultData[i]);
    }

    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasScopyTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasScopyTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```
