# RotEx Operator

## Operator Overview

The RotEx (Givens Rotation) operator implements the Givens rotation of vectors, applying the rotation matrix to the corresponding element pairs of vectors x and y. The operator supports only symmetric types (xType==yType==csType), with x/y being FP32/BF16/FP16, and the computation is executed in FP32 precision. The SIMD contiguous path or the SIMT discrete path is automatically selected according to the stride mode.

Mathematical expression (Fortran 1-based indexing):

```text
x[k] = c * x[k] + s * y[j]
y[j] = -s * x[k] + c * y[j]

k = 1 + (i-1) * incx
j = 1 + (i-1) * incy
  for i = 1, 2, ..., n
```

`c = cos(theta)` and `s = sin(theta)` are the scalar parameters of the Givens rotation.

The computation of `y[j]` in the second equation uses the original `x[k]` value before the rotation (that is, the value before the update by the first formula), rather than the updated value.

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasRotEx | Givens rotation, supporting mixed precision (S group) |

## Operator Execution APIs

### aclblasRotEx

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasRotEx(
    aclblasHandle_t handle,
    int n,
    void *x,
    aclDataType xType,
    int incx,
    void *y,
    aclDataType yType,
    int incy,
    const void *c,
    const void *s,
    aclDataType csType,
    aclDataType executionType);
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| n | Input | int | Number of elements to rotate in vectors x and y, n >= 0, Host memory |
| x | Input/Output | void* | Device pointer to input/output vector x, interpreted by the xType type, Device memory |
| xType | Input | aclDataType | Data type enumeration of vector x. The S group supports FP32 / FP16 / BF16, Host memory |
| incx | Input | int | Stride of x elements (positive or negative, cannot be zero), Host memory |
| y | Input/Output | void* | Device pointer to input/output vector y, interpreted by the yType type, Device memory |
| yType | Input | aclDataType | Data type enumeration of vector y. The S group supports FP32 / FP16 / BF16, Host memory |
| incy | Input | int | Stride of y elements (positive or negative, cannot be zero), Host memory |
| c | Input | const void* | Cosine value scalar of the Givens rotation, interpreted by csType, Host or Device memory |
| s | Input | const void* | Sine value scalar of the Givens rotation, interpreted by csType, Host or Device memory |
| csType | Input | aclDataType | Data type enumeration of c and s. The S group supports FP32 / FP16 / BF16, Host memory |
| executionType | Input | aclDataType | Computation precision type enumeration. arch35 supports only FP32, Host memory |

#### Supported Data Types

| executionType | xType / yType | csType |
|---------------|---------------|--------|
| FP32 | FP32 | FP32 |
| FP32 | FP16 | FP16 |
| FP32 | BF16 | BF16 |

> arch35 chips support only the S group (executionType=FP32). The D group (FP64), C group (C64), and Z group (C128) are currently not supported on arch35, and passing the corresponding executionType returns `ACLBLAS_STATUS_NOT_SUPPORTED`.

#### Constraint Description

- `handle != nullptr`; otherwise, `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` is returned
- `n >= 0`; otherwise, `ACLBLAS_STATUS_INVALID_VALUE` is returned
- When `n == 0`, `ACLBLAS_STATUS_SUCCESS` is returned directly, without launching the kernel
- When `n > 0`, `x != nullptr`, `y != nullptr`, `c != nullptr`, and `s != nullptr` are required; otherwise, `ACLBLAS_STATUS_INVALID_VALUE` is returned
- `incx != 0` and `incy != 0`, and neither is `INT_MIN`; otherwise, `ACLBLAS_STATUS_INVALID_VALUE` is returned (issue #1371: arch35 rejects `INT_MIN` to align with arch22, with the same input and return code on both architectures)
- `executionType` must be FP32 (arch35 supports only the S group); otherwise, `ACLBLAS_STATUS_NOT_SUPPORTED` is returned
- `xType`, `yType`, and `csType` must be the same (symmetric types only), and must be one of FP32 / FP16 / BF16; otherwise, `ACLBLAS_STATUS_NOT_SUPPORTED` is returned
- The c/s scalar pointers can be Host or Device memory, automatically detected and processed at runtime; Device scalars are read back after an asynchronous copy on the stream bound to the handle with a stream synchronization (issue #1082). Therefore, operators previously submitted on the same stream (such as the c/s outputs of aclblasRotg) are visible to this invocation, and old values will not be read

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

int aclblasRotExTest(AclContext& ctx)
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
    aclDataType xType = ACL_FLOAT;
    aclDataType yType = ACL_FLOAT;
    aclDataType csType = ACL_FLOAT;
    aclDataType executionType = ACL_FLOAT;

    std::vector<float> hX = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
    std::vector<float> hY = {6.0f, 7.0f, 8.0f, 9.0f, 10.0f};
    float c = 0.8f;
    float s = 0.6f;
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

    aclRet = aclrtMemcpy(xDevicePtr.get(), dataBytes, hX.data(), dataBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for x failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(yDevicePtr.get(), dataBytes, hY.data(), dataBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for y failed. ERROR: %d\n", aclRet); return aclRet);

    // 4. Invoke aclblasRotEx
    blasRet = aclblasRotEx(
        static_cast<aclblasHandle_t>(handlePtr.get()), n,
        xDevicePtr.get(), xType, incx,
        yDevicePtr.get(), yType, incy,
        &c, &s, csType, executionType);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasRotEx failed. ERROR: %d\n", blasRet);
              return blasRet);

    // 5. Synchronize and wait for the task execution to complete
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    // 6. Copy the result from the Device back to the Host and print it
    std::vector<float> resultX(n, 0);
    std::vector<float> resultY(n, 0);
    aclRet = aclrtMemcpy(resultX.data(), dataBytes, xDevicePtr.get(), dataBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("copy x result from device to host failed. ERROR: %d\n", aclRet);
              return aclRet);
    aclRet = aclrtMemcpy(resultY.data(), dataBytes, yDevicePtr.get(), dataBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("copy y result from device to host failed. ERROR: %d\n", aclRet);
              return aclRet);
    for (int i = 0; i < n; i++) {
        LOG_PRINT("resultX[%d] is: %f, resultY[%d] is: %f\n", i, resultX[i], i, resultY[i]);
    }

    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasRotExTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasRotExTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```
