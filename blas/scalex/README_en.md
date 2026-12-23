# Scalex Operator

## Operator Overview

The Scalex (mixed-precision vector scalar multiplication) operator implements `x[j] = alpha * x[j]`, where `j = (i - 1) * incx` and `i = 1, 2, ..., n`, supporting mixed-precision computation.

Mathematical expression:

```text
x[j] = alpha * x[j], j = (i - 1) * incx, i = 1, 2, ..., n
```

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasScalex | Mixed-precision vector scalar multiplication (alpha=FP32, x in {FP16/BF16/FP32}, execution=FP32) |

## Operator Execution APIs

### aclblasScalex

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasScalex(aclblasHandle_t handle, int n, const void *alpha, aclDataType alphaType, void *x, aclDataType xType, int incx, aclDataType executionType)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| n | Input | int | Number of vector elements, Host memory |
| alpha | Input | const void* | Pointer to the scalar factor, with the actual type specified by alphaType, Host/Device memory |
| alphaType | Input | aclDataType | Data type of alpha, fixed to ACL_FLOAT, Host memory |
| x | Input/Output | void* | Device-side vector pointer, with the type specified by xType, Device memory |
| xType | Input | aclDataType | Data type of vector x, Host memory |
| incx | Input | int | Stride between adjacent elements in x, Host memory |
| executionType | Input | aclDataType | Computation precision type, fixed to ACL_FLOAT, Host memory |

#### Constraint Description

- n <= 0 is a no-op (returning ACLBLAS_STATUS_SUCCESS directly, without modifying x)
- incx == 0 is an invalid stride, returning ACLBLAS_STATUS_INVALID_VALUE; incx < 0 is not supported yet, returning ACLBLAS_STATUS_NOT_SUPPORTED (issue #749: no longer merged with n<=0 into silent success; negative stride support will be iterated separately if needed later); n <= 0 is a no-op (not modifying x, returning ACLBLAS_STATUS_SUCCESS directly)
- When incx != 1, kernel-side offsets are addressed in the uint32 index domain, and `ACLBLAS_STATUS_INVALID_VALUE` is returned when (n-1)*incx + 1 exceeds UINT32_MAX (issue #1080, aligned with the rules of sasum/scopy/strsv)
- alphaType is fixed to ACL_FLOAT
- executionType is fixed to ACL_FLOAT
- xType must be ACL_FLOAT, ACL_FLOAT16, or ACL_BF16

#### Invocation Example

The following example uses `xType = ACL_FLOAT` (also applicable to `ACL_FLOAT16` / `ACL_BF16`) and is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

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

struct AclMemDeleter {
    void operator()(void* p) const { aclrtFree(p); }
};
struct BlasHandleDeleter {
    void operator()(aclblasHandle_t h) const { aclblasDestroy(h); }
};

int aclblasScalexTest(AclContext& ctx)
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
    int n = 5;
    int incx = 1;
    float alpha = 2.0f;
    aclDataType alphaType = ACL_FLOAT;
    aclDataType xType = ACL_FLOAT;          // x can be ACL_FLOAT / ACL_FLOAT16 / ACL_BF16
    aclDataType executionType = ACL_FLOAT;  // executionType is fixed to ACL_FLOAT
    std::vector<float> xHostData = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};  // Expected {2,4,6,8,10} after scaling
    size_t xBytes = n * sizeof(float);

    // 3. Allocate Device memory and copy data
    void* rawMem = nullptr;
    auto aclRet = aclrtMalloc(&rawMem, xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for x failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, AclMemDeleter> xDevicePtr(rawMem);

    aclRet = aclrtMemcpy(xDevicePtr.get(), xBytes, xHostData.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for x failed. ERROR: %d\n", aclRet); return aclRet);

    // 4. Invoke aclblasScalex (scaling in place)
    blasRet = aclblasScalex(handlePtr.get(), n, &alpha, alphaType, xDevicePtr.get(), xType, incx, executionType);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasScalex failed. ERROR: %d\n", blasRet);
              return blasRet);

    // 5. Synchronize and wait for the task execution to complete
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    // 6. Copy the result from the Device back to the Host and print it
    std::vector<float> resultData(n, 0);
    aclRet = aclrtMemcpy(resultData.data(), xBytes, xDevicePtr.get(), xBytes, ACL_MEMCPY_DEVICE_TO_HOST);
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

    ret = aclblasScalexTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasScalexTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```
