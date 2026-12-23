# Scal Operator

## Operator Overview

Vector scaling operator, implementing the operation of multiplying a vector by a scalar. It contains real-valued vector scaling (Sscal) and complex vector scaling (Cscal).

Mathematical expression:

```text
x[i] = alpha * x[i]  (i = 0 .. n-1, with stride incx)
```

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasSscal | Real-valued vector multiplied by a scalar |
| aclblasCscal | Complex vector multiplied by a complex scalar |
| aclblasCsscal | Complex vector multiplied by a real-valued scalar |

## Operator Execution APIs

### aclblasSscal

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported (arch22 implementation)
- Atlas A2 training products / Atlas A2 inference products: supported (arch22 implementation)

#### Function Prototype

```cpp
aclblasStatus_t aclblasSscal(aclblasHandle_t handle, int n, const float* alpha, float* x, int incx);
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| n | Input | int | Number of elements in vector x, Host memory |
| alpha | Input | const float* (FP32) | Pointer to the scalar multiplier, supporting both Host/Device memory (a Device pointer is read through a synchronous D2H) |
| x | Input/Output | float* (FP32) | float vector containing n elements, Device memory |
| incx | Input | int | Stride between consecutive elements in x, Host memory |

#### Constraint Description

**Ascend 950PR / Ascend 950DT (arch35):**

- n is an integer; n <= 0 is a no-op (returning ACLBLAS_STATUS_SUCCESS directly, without modifying x)
- incx is an integer; incx < 0 returns ACLBLAS_STATUS_NOT_SUPPORTED, incx == 0 returns ACLBLAS_STATUS_INVALID_VALUE, and incx > 0 supports positive strides, but when `(n - 1) * incx` exceeds `UINT32_MAX`, `ACLBLAS_STATUS_INVALID_VALUE` is returned (issue #1093: incx<=0 is no longer silently treated as a no-op)
- handle cannot be nullptr; otherwise, ACLBLAS_STATUS_HANDLE_IS_NULLPTR is returned
- When n > 0, alpha and x cannot be nullptr; otherwise, ACLBLAS_STATUS_INVALID_VALUE is returned
- arch35 supports the dual locations of the alpha pointer, Host/Device: a Host pointer is read directly, and a Device pointer is read through a synchronous D2H (aligned with the same-family rule of scalex)

**Atlas A2 / Atlas A3 series products (arch22):**

- The incx parameter is not enabled in the current implementation (always treated as a contiguous vector with incx=1, and the passed-in incx value has no effect)
- n < 0 returns ACLBLAS_STATUS_INVALID_VALUE; n == 0 is a no-op (returning ACLBLAS_STATUS_SUCCESS directly, without accessing alpha / x)
- handle cannot be nullptr; otherwise, ACLBLAS_STATUS_HANDLE_IS_NULLPTR is returned
- When n > 0, alpha and x cannot be nullptr; otherwise, ACLBLAS_STATUS_INVALID_VALUE is returned
- arch22 supports the dual locations of the alpha pointer, Host/Device: a Host pointer is read directly, and a Device pointer is read through a synchronous D2H (aligned with the same-family rule of arch35, issue #1324)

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

struct AclMemDeleter {
    void operator()(void* p) const { aclrtFree(p); }
};
struct BlasHandleDeleter {
    void operator()(aclblasHandle_t h) const { aclblasDestroy(h); }
};

int aclblasSscalTest(AclContext& ctx)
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
    std::vector<float> xHostData = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};  // Expected {2,4,6,8,10} after scaling
    size_t xBytes = n * sizeof(float);

    // 3. Allocate Device memory and copy data
    void* rawMem = nullptr;
    auto aclRet = aclrtMalloc(&rawMem, xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for x failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<float, AclMemDeleter> xDevicePtr(static_cast<float*>(rawMem));

    aclRet = aclrtMemcpy(xDevicePtr.get(), xBytes, xHostData.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for x failed. ERROR: %d\n", aclRet); return aclRet);

    // 4. Invoke aclblasSscal (alpha is a Host pointer, scaling in place)
    blasRet = aclblasSscal(handlePtr.get(), n, &alpha, xDevicePtr.get(), incx);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSscal failed. ERROR: %d\n", blasRet);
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

    ret = aclblasSscalTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasSscalTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

### aclblasCscal

#### Product Support

- Ascend 950PR: supported (CANN 9.1.0, arch35)
- Ascend 950DT: not supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasCscal(
    aclblasHandle_t handle, int n, const aclblasComplex* alpha,
    aclblasComplex* x, int incx);
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| n | Input | int | Number of logical complex elements in vector x, Host scalar; n≤0 is a no-op |
| alpha | Input | const aclblasComplex* | Pointer to a Host complex64 scalar; not a by-value parameter or a Device pointer |
| x | Input/Output | aclblasComplex* | Device complex64 vector; elements are selected by incx and written back in place |
| incx | Input | int | Complex element stride; incx>0 supports positive strides, and incx≤0 is a no-op |

#### Constraint Description

- The behaviors and test descriptions newly added in this section target Ascend 950PR / arch35; the support status of other architectures follows the upstream and was not re-tested this time.
- The definition of `aclblasComplex` is subject to the common `include/cann_ops_blas_common.h`, with a float32 for each of the real and imaginary parts, interleaved as real/imag, occupying 8 bytes. This API is not `aclblasCsscal`.
- For `i=0,...,n-1`, execute `x[i*incx] = alpha * x[i*incx]`; the two original components must be read first, and then `(a*c-b*d, a*d+b*c)` is written back. Stride gaps are not changed.
- For positive parameters, the valid physical storage of x is at least `1+(n-1)*incx` complex numbers; runtime n is supported, with no extra leading dimension, broadcast, or view output. The internal 64-bit span check cannot substitute for the caller's guarantee that the pointers and allocations are valid.
- arch35 (Ascend 950PR) parameter handling priority: null handle → non-positive n/incx no-op → alpha/x null pointer check → alpha=(1,0) no-op → address span check → launch computation. A non-positive incx is not a reverse traversal.
- arch22 (Atlas A2/A3) checks whether alpha/x are null first, and then handles the no-ops of n<=0 and incx<=0; therefore, even when the no-op conditions are satisfied, alpha/x still need to be non-null, otherwise ACLBLAS_STATUS_INVALID_VALUE is returned.
- alpha=(0,0) is not a no-op; according to the text of this task, the two components of the selected elements are set to positive zero, with other in-place stored positions unchanged. This convention differs from the original Netlib results for some Inf/NaN/zero-sign inputs, and the raw CBLAS differences are listed separately in the tests; the design review needs to confirm this convention.
- The real and imaginary components of alpha support the FLOAT32 value range, including Inf/NaN; NaN categories are compared, and the NaN payload is not guaranteed. alpha=(1,0) keeps the input bytes unchanged.
- The stream bound in the handle must be valid; the computation is executed asynchronously, and no stream synchronization is performed inside the API. Before reading back, releasing, or reusing x, or consuming it across streams, the caller is responsible for synchronization and dependencies.
- No extra GM workspace parameter is needed; no Device auxiliary buffer is applied for inside this API.

#### Return Values

| Return Code | 950PR Behavior |
|---|---|
| ACLBLAS_STATUS_SUCCESS | A valid no-op, or the Host has submitted the asynchronous computation; it does not mean that the device-synchronized execution has succeeded |
| ACLBLAS_STATUS_HANDLE_IS_NULLPTR | handle is null, with priority over other checks |
| ACLBLAS_STATUS_INVALID_VALUE | alpha/x is null in an active invocation, or the byte span/address arithmetic overflows |
| ACLBLAS_STATUS_EXECUTION_FAILED | A valid execution plan cannot be produced, for example, the obtained AIV core count is 0 |

Asynchronous device errors need to be checked through the return values of ACL calls such as `aclrtSynchronizeStream`.

#### Invocation Example

The following shows the minimal complete lifecycle on 950PR. The expectation is `(2-3i)*(1+2i)=8+i` and `(2-3i)*(-1+i)=1+5i`.

```cpp
#include <cstdio>
#include <stdexcept>
#include "acl/acl.h"
#include "cann_ops_blas.h"

int main() {
    aclrtStream stream = nullptr;
    aclblasHandle_t handle = nullptr;
    void* device = nullptr;
    bool initialized = false, selected = false;
    auto aclCheck = [](aclError e) {
        if (e != ACL_SUCCESS) throw std::runtime_error("ACL call failed");
    };
    auto blasCheck = [](aclblasStatus_t e) {
        if (e != ACLBLAS_STATUS_SUCCESS) throw std::runtime_error("BLAS call failed");
    };
    auto cleanup = [&] {
        if (stream) aclrtSynchronizeStream(stream);
        if (device) aclrtFree(device);
        if (handle) aclblasDestroy(handle);
        if (stream) aclrtDestroyStream(stream);
        if (selected) aclrtResetDevice(0);
        if (initialized) aclFinalize();
    };
    try {
        aclCheck(aclInit(nullptr)); initialized = true;
        aclCheck(aclrtSetDevice(0)); selected = true;
        aclCheck(aclrtCreateStream(&stream));
        blasCheck(aclblasCreate(&handle));
        blasCheck(aclblasSetStream(handle, stream));
        aclblasComplex alpha{2.0f, -3.0f}; // Host
        aclblasComplex x[2]{{1.0f, 2.0f}, {-1.0f, 1.0f}};
        aclCheck(aclrtMalloc(&device, sizeof(x), ACL_MEM_MALLOC_HUGE_FIRST));
        aclCheck(aclrtMemcpy(device, sizeof(x), x, sizeof(x), ACL_MEMCPY_HOST_TO_DEVICE));
        blasCheck(aclblasCscal(handle, 2, &alpha,
                              static_cast<aclblasComplex*>(device), 1));
        aclCheck(aclrtSynchronizeStream(stream));
        aclCheck(aclrtMemcpy(x, sizeof(x), device, sizeof(x), ACL_MEMCPY_DEVICE_TO_HOST));
        std::printf("(%g,%g) (%g,%g)\n", x[0].real, x[0].imag, x[1].real, x[1].imag);
        cleanup(); return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what()); cleanup(); return 1;
    }
}
```

Save the example as `example.cpp`. Execute in the repository root directory where `bash build.sh --ops=cscal --soc=ascend950` has been run (adjust the library directory according to the actual build):

```bash
source /usr/local/Ascend/cann/set_env.sh
# When CANN is installed in another directory, use the actual installation path instead: source ${install_path}/cann/set_env.sh
g++ -std=c++17 example.cpp -Iinclude -I"$ASCEND_HOME_PATH/include" \
  -Lbuild -Wl,-rpath,"$PWD/build" \
  -L"$ASCEND_HOME_PATH/lib64" -Wl,-rpath,"$ASCEND_HOME_PATH/lib64" \
  -lops_blas -lascendcl -o example
./example
```

## Tests and Verified Configurations

See [Cscal Test Description](../../test/scal/cscal/README_en.md). The original delivery branch recorded 1000/1000 original accuracy cases, 181/181 supplementary accuracy cases, and 200/200 performance cases passing on Ascend 950PR with CANN 9.1.0; timing uses a single ACL timeline stream interval, with 10 warm-ups and 64 valid samples, and restores the input before each timing. Re-testing under the same conditions still fluctuates, and the current upstream baseline has not been re-tested on the device. The complete result summary and build hashes are retained in the official repository [acceptance record directory](../../test/scal/cscal/acceptance/20260915) (acceptance revision report and source code version list), and the support claim is not extended to 950DT or untested toolchains.

### aclblasCsscal

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasCsscal(
    aclblasHandle_t handle,
    int n,
    const float* alpha,
    aclblasComplex* x,
    int incx)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| n | Input | int | Number of complex elements in vector x, Host memory; n ≤ 0 is a no-op |
| alpha | Input | const float* (FP32) | Pointer to the real-valued scalar multiplier, Host or Device memory (a Device pointer is read through a synchronous D2H on the handle stream) |
| x | Input/Output | aclblasComplex* (FP32 complex) | Complex vector, Device memory, updated in place |
| incx | Input | int | Stride between consecutive complex elements in x, Host memory. Under arch35, incx < 0 returns ACLBLAS_STATUS_NOT_SUPPORTED and incx == 0 returns ACLBLAS_STATUS_INVALID_VALUE, while arch22 does not validate and treats it as incx=1 |

#### Constraint Description

- n ≤ 0 is a no-op (returning ACLBLAS_STATUS_SUCCESS, without modifying x); under arch35, incx < 0 returns ACLBLAS_STATUS_NOT_SUPPORTED, incx == 0 returns ACLBLAS_STATUS_INVALID_VALUE, and incx > 1 takes the strided access path (aligned with the scalex rule)
- The arch22 (Atlas A2/A3) implementation has not enabled the incx parameter, always treating it as a contiguous vector with incx=1, without incx validation (consistent with the arch22 convention at the end of this section)
- alpha=0.0 is a zeroing operation (not a no-op)
- alpha=1.0 allows an early return
- When n > 0 and incx > 0, alpha and x must not be nullptr
- The implementation of Atlas A2 / Atlas A3 series products (arch22) follows the arch22 convention of aclblasSscal in the same file: n < 0 returns ACLBLAS_STATUS_INVALID_VALUE and n == 0 is a no-op; handle cannot be nullptr; when n > 0, alpha and x must not be nullptr; alpha supports dual-location Host/Device reads; the incx parameter is not enabled in the current implementation, always treated as a contiguous vector with incx=1 (issues #1323/#1324)
