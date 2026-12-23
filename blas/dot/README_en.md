# Dot Operator

## Operator Overview

The Dot operator implements vector dot product operations, with the core operation being the inner product accumulation of two vectors. It contains two types of APIs: real-valued dot product (Sdot) and complex dot product (Cdotu/Cdotc), which are widely used in signal processing, statistics, quantum computing, linear algebra, and other fields.

Mathematical expression:

```text
Sdot:   result = x · y = Σ(x[i] * y[i])  for i = 0 to n-1

Cdotu:  result = x · y = Σ(x[i] * y[i])  for i = 0 to n-1        (*no conjugation*)

Cdotc:  result = conj(x) · y = Σ(conj(x[i]) * y[i])  for i = 0 to n-1  (*conjugation*)
```

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasSdot | Real-valued vector dot product |
| aclblasCdotu | Complex dot product without conjugation |
| aclblasCdotc | Conjugated complex dot product |

## Operator Execution APIs

### aclblasSdot

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasSdot(aclblasHandle_t handle, int n, const float* x, int incx, const float* y, int incy, float* result);
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, internally carrying the stream and workspace, Host memory |
| n | Input | int | Number of vector elements, n >= 0, Host memory |
| x | Input | const float* (FP32) | Real-valued vector containing n float elements, Device memory |
| incx | Input | int | Stride of vector x; Atlas A2/A3 (arch22) only supports `1`, while Ascend 950PR/950DT (arch35) supports any non-zero signed stride, Host memory |
| y | Input | const float* (FP32) | Real-valued vector containing n float elements, Device memory |
| incy | Input | int | Stride of vector y; Atlas A2/A3 (arch22) only supports `1`, while Ascend 950PR/950DT (arch35) supports any non-zero signed stride, Host memory |
| result | Output | float* (FP32) | Dot product result, containing 1 float element, Device memory |

#### Constraint Description

- n >= 0; when n == 0, ACLBLAS_STATUS_SUCCESS is returned directly and result is set to 0
- incx != 0 and incy != 0; incx/incy cannot be INT32_MIN (the stride has no valid use case, and it is explicitly rejected to align with arch22 and snrm2_ex, issue #1325)
- cdotu/cdotc (arch35): incx/incy cannot be 0 or INT32_MIN, and all other non-zero strides (including negative strides) are supported (issue #1404)
- Atlas A2/A3 (arch22) only supports incx = 1 and incy = 1, and a non-unit stride returns `ACLBLAS_STATUS_INVALID_VALUE`; Ascend 950PR/950DT (arch35) supports any non-zero signed stride (excluding `INT32_MIN`, which is rejected under the same rule)
- When n > 0, x, y, and result cannot be nullptr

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

int aclblasSdotTest(AclContext& ctx)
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
    int64_t n = 8;
    int64_t incx = 1;
    int64_t incy = 1;
    std::vector<float> hX = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    std::vector<float> hY = {8.0f, 7.0f, 6.0f, 5.0f, 4.0f, 3.0f, 2.0f, 1.0f};
    size_t bytes = static_cast<size_t>(n) * sizeof(float);

    // 3. Allocate Device memory and copy data
    void *dX = nullptr, *dY = nullptr, *dResult = nullptr;
    auto aclRet = aclrtMalloc(&dX, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc dX failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dXPtr(dX, aclrtFree);

    aclRet = aclrtMalloc(&dY, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc dY failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dYPtr(dY, aclrtFree);

    aclRet = aclrtMalloc(&dResult, sizeof(float), ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc dResult failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dResultPtr(dResult, aclrtFree);

    aclRet = aclrtMemcpy(dX, bytes, hX.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy H2D dX failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(dY, bytes, hY.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy H2D dY failed. ERROR: %d\n", aclRet); return aclRet);

    // 4. Invoke aclblasSdot
    blasRet = aclblasSdot(
        static_cast<aclblasHandle_t>(handlePtr.get()), n,
        static_cast<const float*>(dX), incx,
        static_cast<const float*>(dY), incy,
        static_cast<float*>(dResult));
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS,
              LOG_PRINT("aclblasSdot failed. ERROR: %d\n", blasRet); return blasRet);

    // 5. Synchronize and wait for the task execution to complete
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    // 6. Copy the result from the Device back to the Host and print it
    float hResult = 0.0f;
    aclRet = aclrtMemcpy(&hResult, sizeof(float), dResult, sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy D2H result failed. ERROR: %d\n", aclRet); return aclRet);
    LOG_PRINT("sdot result = %.4f\n", static_cast<double>(hResult));

    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasSdotTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasSdotTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

### aclblasCdotu

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: not supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasCdotu(aclblasHandle_t handle, int n, const aclblasComplex* x, int incx, const aclblasComplex* y, int incy, aclblasComplex* result);
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, internally carrying the stream and workspace, Host memory |
| n | Input | int | Number of elements in the complex vector, n >= 0, Host memory |
| x | Input | const aclblasComplex* (complex FP32) | Complex vector with a physical length of 1+(n-1)*\|incx\|, Device memory. This operator does not take the conjugate of x |
| incx | Input | int | Stride of vector x (in units of complex elements); it must be non-zero when n > 0. Arch35 supports positive and negative values, and Arch22 only supports 1, Host memory |
| y | Input | const aclblasComplex* (complex FP32) | Complex vector with a physical length of 1+(n-1)*\|incy\|, Device memory |
| incy | Input | int | Stride of vector y (in units of complex elements); it must be non-zero when n > 0. Arch35 supports positive and negative values, and Arch22 only supports 1, Host memory |
| result | Output | aclblasComplex* (complex FP32) | Complex dot product result, containing 1 aclblasComplex element, Device memory |

#### Constraint Description

> The constraints of aclblasCdotu differ depending on the architecture implementation. Read the section corresponding to the target product:

**Ascend 950PR / Ascend 950DT (arch35 implementation)**

- ACLBLAS_STATUS_HANDLE_IS_NULLPTR is returned when handle is nullptr
- n >= 0; the parameter check order of Arch35 is handle → n → incx/incy → result → (when n > 0) x/y and the alignment check for the contiguous path
- For Arch35, n == 0 still requires incx and incy to be non-zero and result to be non-null; x and y are not checked, result is written as (0, 0), and ACLBLAS_STATUS_SUCCESS is returned
- For Arch35, when n > 0, incx and incy must be non-zero; any non-zero stride is supported (including negative strides; the negative-stride semantics align with Netlib cdotu and are not treated as a no-op), and result, x, and y cannot be nullptr
- When incx == 1 and incy == 1, the Device base addresses of x and y must be 16-byte aligned (buffers allocated by aclrtMalloc naturally satisfy this; an 8-byte-aligned internal pointer, such as base + 1 complex element, must not be passed in); otherwise, ACLBLAS_STATUS_INVALID_VALUE is returned
- Complex multiplication semantics: result = Σ(x[k] × y[j]), where k = 1+(i-1)*incx and j = 1+(i-1)*incy (no conjugation)
- The reduction accumulation order is not guaranteed to be consistent across runs (no deterministic computation requirement)

**Atlas A2 training products / Atlas A2 inference products (arch22 implementation)**

- ACLBLAS_STATUS_NOT_INITIALIZED is returned when handle is nullptr
- When handle is valid and n <= 0, (0, 0) is written directly after checking that result is non-null, and ACLBLAS_STATUS_SUCCESS is returned; incx, incy, x, and y are not checked
- The current implementation dispatches n as uint32. When n exceeds UINT32_MAX, ACLBLAS_STATUS_NOT_SUPPORTED is returned (issue #1081, aligned with srotm), instead of silently truncating
- When n > 0, only incx == 1 and incy == 1 are supported, and a non-unit stride returns ACLBLAS_STATUS_INVALID_VALUE (negative strides are not supported)
- result cannot be nullptr; x and y cannot be nullptr when n > 0 (ACLBLAS_STATUS_INVALID_VALUE is returned if they are null)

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

int aclblasCdotuTest(AclContext& ctx)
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
    int n = 4;  // Number of complex elements
    int incx = 1;
    int incy = 1;
    // x = [1+0.5i, 2+1i, 3+1.5i, 4+2i]
    std::vector<aclblasComplex> hX = {{1.0f, 0.5f}, {2.0f, 1.0f}, {3.0f, 1.5f}, {4.0f, 2.0f}};
    // y = [3+2i, 1+0.5i, 2+1i, 1+3i]
    std::vector<aclblasComplex> hY = {{3.0f, 2.0f}, {1.0f, 0.5f}, {2.0f, 1.0f}, {1.0f, 3.0f}};
    size_t inputBytes = static_cast<size_t>(n) * sizeof(aclblasComplex);
    size_t outputBytes = sizeof(aclblasComplex);

    // 3. Allocate Device memory and copy data
    void *dX = nullptr, *dY = nullptr, *dResult = nullptr;
    auto aclRet = aclrtMalloc(&dX, inputBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc dX failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dXPtr(dX, aclrtFree);

    aclRet = aclrtMalloc(&dY, inputBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc dY failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dYPtr(dY, aclrtFree);

    aclRet = aclrtMalloc(&dResult, outputBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc dResult failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dResultPtr(dResult, aclrtFree);

    aclRet = aclrtMemcpy(dX, inputBytes, hX.data(), inputBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy H2D dX failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(dY, inputBytes, hY.data(), inputBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy H2D dY failed. ERROR: %d\n", aclRet); return aclRet);

    // 4. Invoke aclblasCdotu
    blasRet = aclblasCdotu(
        static_cast<aclblasHandle_t>(handlePtr.get()), n,
        static_cast<const aclblasComplex*>(dX), incx,
        static_cast<const aclblasComplex*>(dY), incy,
        static_cast<aclblasComplex*>(dResult));
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS,
              LOG_PRINT("aclblasCdotu failed. ERROR: %d\n", blasRet); return blasRet);

    // 5. Synchronize and wait for the task execution to complete
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    // 6. Copy the result from the Device back to the Host and print it
    aclblasComplex hResult = {0.0f, 0.0f};
    aclRet = aclrtMemcpy(&hResult, outputBytes, dResult, outputBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy D2H result failed. ERROR: %d\n", aclRet); return aclRet);
    LOG_PRINT("cdotu result = %.4f + %.4fi\n", static_cast<double>(hResult.real), static_cast<double>(hResult.imag));

    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasCdotuTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasCdotuTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

### aclblasCdotc

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasCdotc(aclblasHandle_t handle, int n, const aclblasComplex* x, int incx, const aclblasComplex* y, int incy, aclblasComplex* result);
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, internally carrying the stream and workspace, Host memory |
| n | Input | int | Number of elements in the complex vector, n >= 0, Host memory |
| x | Input | const aclblasComplex* (complex FP32) | Complex vector containing n aclblasComplex elements, Device memory |
| incx | Input | int | Stride of vector x (in units of complex elements); Arch22 only supports 1, while Ascend 950 (Arch35) supports any non-0 positive or negative stride, Host memory |
| y | Input | const aclblasComplex* (complex FP32) | Complex vector containing n aclblasComplex elements, Device memory |
| incy | Input | int | Stride of vector y (in units of complex elements); Arch22 only supports 1, while Ascend 950 (Arch35) supports any non-0 positive or negative stride, Host memory |
| result | Output | aclblasComplex* (complex FP32) | Complex dot product result, containing 1 aclblasComplex element, Device memory |

#### Constraint Description

- n >= 0; when n == 0, result is first checked to be non-null, result is asynchronously set to (0, 0), and ACLBLAS_STATUS_SUCCESS is returned directly. In this case, x, y, incx, and incy are not checked (a zero stride is valid)
- When n > 0, incx != 0 and incy != 0 are required, and the x and y pointers are validated
- Atlas A2/A3 (Arch22) only supports incx == 1 and incy == 1; other strides return ACLBLAS_STATUS_INVALID_VALUE
- The Ascend 950 implementation supports any non-0 incx/incy (including negative strides)
- When n > 0, x, y, and result cannot be nullptr

#### Ascend 950 Implementation Description

- Forward unit-stride input is computed by multi-core RegBase, using up to 48 AIVs. The partial sums of each core are computed first, and then the final reduction is completed.
- Other supported stride combinations are moved in chunks by one AIV, and complex multiplication-accumulation is completed using RegBase vector instructions, supporting positive, negative, and mixed strides.
- Chunked transfer uses double buffering, and the necessary LocalMemory safety space is reserved for RegBase computation.

#### Invocation Example

The invocation method is the same as that of aclblasCdotu. You only need to replace the invocation of `aclblasCdotu` with `aclblasCdotc`. Cdotc takes the conjugate of vector x before performing the dot product. For the complete RAII framework code, refer to the invocation example of aclblasCdotu above.
