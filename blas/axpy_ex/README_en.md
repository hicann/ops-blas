# AxpyEx Operator

## Operator Overview

The AxpyEx (mixed-precision vector AXPY) operator implements the extended version of the BLAS Level-1 vector operation `y = alpha * x + y`. It supports FP16/BF16/FP32 data types with FP32 computation precision, and supports strided access and negative-stride (reverse traversal) semantics.

Mathematical expression:

```text
y[j] = alpha * x[i] + y[j],    k = 0, 1, ..., n-1

*where:*
  i = ix_0 + k * incx
  j = iy_0 + k * incy
  ix_0 = (incx >= 0) ? 0 : (1 - n) * incx
  iy_0 = (incy >= 0) ? 0 : (1 - n) * incy
```

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasAxpyEx | Mixed-precision vector AXPY (alpha=FP32, x/y ∈ {FP16/BF16/FP32}, execution=FP32) |

## Operator Execution APIs

### aclblasAxpyEx

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasAxpyEx(aclblasHandle_t handle, int n, const void *alpha, aclDataType alphaType, const void *x, aclDataType xType, int incx, void *y, aclDataType yType, int incy, aclDataType executionType)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| n | Input | int | Number of vector elements, Host memory |
| alpha | Input | const void* | Pointer to the scalar multiplier. The actual type is specified by alphaType (fixed to FP32), Host/Device memory |
| alphaType | Input | aclDataType | Data type of alpha, fixed to ACL_FLOAT, Host memory |
| x | Input | const void* | Pointer to input vector x. The type is specified by xType, Device memory |
| xType | Input | aclDataType | Data type of vector x. ACL_FLOAT, ACL_FLOAT16, and ACL_BF16 are supported, Host memory |
| incx | Input | int | Stride between adjacent elements in vector x (element interval, not bytes). A negative value indicates reverse traversal, Host memory |
| y | Input/Output | void* | Pointer to input/output vector y. The type is specified by yType, Device memory |
| yType | Input | aclDataType | Data type of vector y. ACL_FLOAT, ACL_FLOAT16, and ACL_BF16 are supported, Host memory |
| incy | Input | int | Stride between adjacent elements in vector y (element interval, not bytes). A negative value indicates reverse traversal, Host memory |
| executionType | Input | aclDataType | Computation precision type, fixed to ACL_FLOAT (FP32 precision computation), Host memory |

#### Constraint Description

- n >= 0 (ACLBLAS_STATUS_INVALID_VALUE is returned when n < 0; n == 0 is a no-op and ACLBLAS_STATUS_SUCCESS is returned directly)
- incx != 0 (ACLBLAS_STATUS_INVALID_VALUE is returned when incx == 0 or INT32_MIN; negative strides are supported, indicating reverse traversal; issue #1326: arch35 rejects INT32_MIN to align with arch22)
- incy != 0 (ACLBLAS_STATUS_INVALID_VALUE is returned when incy == 0 or INT32_MIN; negative strides are supported, indicating reverse traversal)
- alphaType is fixed to ACL_FLOAT (otherwise, ACLBLAS_STATUS_NOT_SUPPORTED is returned)
- executionType is fixed to ACL_FLOAT (otherwise, ACLBLAS_STATUS_NOT_SUPPORTED is returned)
- xType must be ACL_FLOAT, ACL_FLOAT16, or ACL_BF16 (otherwise, ACLBLAS_STATUS_NOT_SUPPORTED is returned)
- yType must be ACL_FLOAT, ACL_FLOAT16, or ACL_BF16 (otherwise, ACLBLAS_STATUS_NOT_SUPPORTED is returned)
- xType == yType (ACLBLAS_STATUS_NOT_SUPPORTED is returned when xType != yType)
- When n > 0, the alpha, x, and y pointers cannot be nullptr (otherwise, ACLBLAS_STATUS_INVALID_VALUE is returned)
- alpha can reside in Host or Device memory, which is automatically determined inside the operator through aclrtPointerGetAttributes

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

int aclblasAxpyExTest(AclContext& ctx)
{
    constexpr int n = 4;
    constexpr int incx = 1;
    constexpr int incy = 1;
    constexpr size_t bytes = n * sizeof(float);
    float alpha = 2.0f;

    float hX[n] = {1.0f, 2.0f, 3.0f, 4.0f};
    float hY[n] = {10.0f, 20.0f, 30.0f, 40.0f};

    void *rawX = nullptr;
    auto aclRet = aclrtMalloc(&rawX, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dX(rawX);

    void *rawY = nullptr;
    aclRet = aclrtMalloc(&rawY, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dY(rawY);

    aclRet = aclrtMemcpy(dX.get(), bytes, hX, bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    aclRet = aclrtMemcpy(dY.get(), bytes, hY, bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);
    std::unique_ptr<void, AclblasHandleDeleter> handle(rawHandle);

    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handle.get()), ctx.Stream());
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    blasRet = aclblasAxpyEx(
        static_cast<aclblasHandle_t>(handle.get()), n,
        static_cast<const void*>(&alpha), ACL_FLOAT,
        static_cast<const void*>(dX.get()), ACL_FLOAT, incx,
        static_cast<void*>(dY.get()), ACL_FLOAT, incy,
        ACL_FLOAT);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    aclRet = aclrtSynchronizeStream(ctx.Stream());
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    aclRet = aclrtMemcpy(hY, bytes, dY.get(), bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    // Expected result: y = alpha*x + y = {12, 24, 36, 48}
    for (int i = 0; i < n; i++) {
        printf("y[%d] = %f\n", i, hY[i]);
    }

    return 0;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasAxpyExTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    return 0;
}
```
