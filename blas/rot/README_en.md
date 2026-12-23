# Rot Operator

## Operator Overview

Vector rotation operator, implementing the planar rotation (Givens rotation) of two equal-length vectors. It is commonly used in numerical algorithms such as QR factorization, solving linear systems, and eigenvalue computation. The rot operator family supports Givens rotations for both real-valued (FP32) and complex (FP32 complex) data types.

Mathematical expression:

```text
x[i] = c * x[i] + s * y[i]
y[i] = c * y[i] - s * x[i] (*using the original x[i]*)
```

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasCsrot | Planar rotation of a complex (FP32 complex) vector |
| aclblasSrot | Planar rotation of a single-precision (FP32) real-valued vector |
| aclblasCrot | Planar rotation of a complex (FP32 complex) vector, where the rotation sine is complex and the y update uses its conjugate |

## Operator Execution APIs

### aclblasCsrot

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasCsrot(
    aclblasHandle_t handle, int n, aclblasComplex* x, int incx, aclblasComplex* y,
    int incy, const float* c, const float* s);
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| n | Input | int | Number of elements participating in the rotation, Host memory |
| x | Input/Output | aclblasComplex* (FP32 complex) | Complex vector, modified in place, accessed by the incx stride (see the per-arch difference note below for the stride semantics), Device memory |
| incx | Input | int | Stride between consecutive elements in vector x, which can be positive/negative/zero (whether a zero stride is allowed or intercepted differs by arch; see the note below), Host memory |
| y | Input/Output | aclblasComplex* (FP32 complex) | Complex vector, modified in place, accessed by the incy stride (see the per-arch difference note below for the stride semantics), Device memory |
| incy | Input | int | Stride between consecutive elements in vector y, which can be positive/negative/zero (whether a zero stride is allowed or intercepted differs by arch; see the note below), Host memory |
| c | Input | const float* | Real-valued scalar pointer to the Givens rotation parameter cos(θ), Host or Device memory, cannot be nullptr; the operator automatically determines its memory location through aclrtPointerGetAttributes at runtime |
| s | Input | const float* | Real-valued scalar pointer to the Givens rotation parameter sin(θ), Host or Device memory, cannot be nullptr; the operator automatically determines its memory location through aclrtPointerGetAttributes at runtime |

> **Stride note (issue #827: explicit declaration of per-arch behavioral differences)**: The **non-zero** stride semantics of incx/incy (non-1 positive strides, negative strides counted from the tail) take effect on both arch sides (for the arch22 side, see the stride regression cases in `test/rot/csrot/arch22/csrot_test.cpp`); **zero strides and INT_MIN strides are allowed only on Ascend 950PR / Ascend 950DT (arch35 implementation)**—a zero stride rotates the same element repeatedly per the reference implementation semantics; Atlas A2/A3 (the existing arch22 implementation) returns ACLBLAS_STATUS_INVALID_VALUE for zero strides and INT_MIN strides. When running the same code across SoCs, the caller must branch according to the table below.

**Cross-arch input parameter return code comparison (aclblasCsrot):**

| Input Scenario | Ascend 950PR / 950DT (arch35) | Atlas A2 / A3 (arch22) |
|----------|-------------------------------|------------------------|
| n < 0 | ACLBLAS_STATUS_SUCCESS (no-op, aligned with the reference BLAS `IF (N.LE.0) RETURN`) | ACLBLAS_STATUS_INVALID_VALUE |
| n == 0 | ACLBLAS_STATUS_SUCCESS (no-op, quick return) | ACLBLAS_STATUS_SUCCESS (no-op, quick return) |
| incx/incy == 0 | Allowed (the zero stride rotates the same element repeatedly) | ACLBLAS_STATUS_INVALID_VALUE |
| incx/incy == INT_MIN | Allowed (executed within the int32 domain guard range) | ACLBLAS_STATUS_INVALID_VALUE |
| (n-1)*\|incx\| or (n-1)*\|incy\| > INT32_MAX | ACLBLAS_STATUS_INVALID_VALUE | ACLBLAS_STATUS_INVALID_VALUE (issue #1151, synchronized with the #866 rule of the same family) |
| n > INT32_MAX/2 | Allowed (the kernel addresses with uint32 lanes, so 2n does not wrap) | ACLBLAS_STATUS_INVALID_VALUE (issue #1151: the kernel element count is int32 2*n, and wrapping to negative would silently skip the computation) |

The tests on both sides solidify the contracts of their respective arches: the negative-check cases of arch22 (`csrot negative n not rejected` / `csrot zero stride not rejected`) and the `QuickReturnSkipsDataPointerValidation` case of arch35 have opposite expectations, which **is a declared per-arch difference, not a defect**. Aligning the behaviors of both sides is a public API semantic decision that requires separate maintainer review and is not within the scope of a unilateral modification in this repository.

#### Constraint Description

**Ascend 950PR / Ascend 950DT (arch35):**

- handle cannot be nullptr; otherwise, ACLBLAS_STATUS_HANDLE_IS_NULLPTR is returned
- n is an integer; n <= 0 is a no-op (returning ACLBLAS_STATUS_SUCCESS directly, without modifying x or y, aligned with the `IF (N.LE.0) RETURN` semantics of the reference BLAS)
- When n > 0, x and y cannot be nullptr; otherwise, ACLBLAS_STATUS_INVALID_VALUE is returned
- incx and incy are integers, which can be positive, negative, or zero, none of which is intercepted:
  - The contiguous path is taken when incx == 1 and incy == 1
  - All other stride combinations (including positive non-1, negative, zero, and their mixtures) take the stride path; for a zero stride, the same element is rotated repeatedly per the reference implementation semantics, and for a negative stride, stepping proceeds in the negative direction from the vector tail
- When the product of (n-1) * stride exceeds the int32 representable range, ACLBLAS_STATUS_INVALID_VALUE is returned to avoid address offset overflow on the kernel side
- c and s can be host memory pointers or device memory pointers, pointing to the cos/sin real-valued scalar values, with the memory location automatically determined by the operator at runtime through aclrtPointerGetAttributes; ACLBLAS_STATUS_INVALID_VALUE is returned when c or s is nullptr
- The scalar values pointed to by c and s can be any FP32 value (including the identity rotation with c == 1 and s == 0, which is not short-circuited and executes the rotation formula normally)
- The semantics of a real-valued scalar multiplying a complex number is multiplying the real and imaginary parts by that real value respectively (a complex s belongs to crot and is out of the scope of this operator)
- Accuracy standard: FP32 single benchmark (MARE ≤ 10·2⁻¹³, MERE ≤ 2⁻¹³), with complex numbers judged separately by real/imaginary parts

**Atlas A2 / Atlas A3 series products (arch22):**

- Supported (the existing arch22 implementation, with behavior keeping the existing semantics unchanged): n == 0 quickly returns ACLBLAS_STATUS_SUCCESS; n < 0 returns ACLBLAS_STATUS_INVALID_VALUE; when n > 0, x, y, c, and s cannot be nullptr, otherwise ACLBLAS_STATUS_INVALID_VALUE is returned
- Stride semantics: non-zero positive/negative strides take effect (a negative stride counts from the vector tail; see the stride regression cases); when incx/incy is 0 or INT_MIN, ACLBLAS_STATUS_INVALID_VALUE is returned (different from the allowed rule of arch35, which is a declared per-arch difference; see the cross-arch input parameter return code comparison table above)
- Overflow protection (issue #1151, aligned with the #866 rule of the same-family crot): ACLBLAS_STATUS_INVALID_VALUE is returned when (n-1)*|incx| or (n-1)*|incy| exceeds the int32 representable range; ACLBLAS_STATUS_INVALID_VALUE is returned when n > INT32_MAX/2 (the kernel element count is int32 2*n, and wrapping to negative would cause the rotation computation to be silently skipped while still returning success)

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
    bool deviceSet_ = false;
    bool aclInited_ = false;
};

struct AclMemDeleter {
    void operator()(void* p) const { aclrtFree(p); }
};
struct BlasHandleDeleter {
    void operator()(aclblasHandle_t h) const { aclblasDestroy(h); }
};

int aclblasCsrotTest(AclContext& ctx)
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

    // 2. Prepare Host data (complex vectors)
    int n = 4;
    int incx = 1;
    int incy = 1;
    float c = 0.8f;
    float s = 0.6f;
    std::vector<aclblasComplex> xHostData = {{1.0f, 0.0f}, {2.0f, 1.0f}, {3.0f, 0.0f}, {4.0f, -1.0f}};
    std::vector<aclblasComplex> yHostData = {{5.0f, 0.0f}, {6.0f, -1.0f}, {7.0f, 0.0f}, {8.0f, 1.0f}};
    size_t xBytes = n * sizeof(aclblasComplex);
    size_t yBytes = n * sizeof(aclblasComplex);

    // 3. Allocate Device memory and copy data
    void* rawXMem = nullptr;
    auto aclRet = aclrtMalloc(&rawXMem, xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for x failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<aclblasComplex, AclMemDeleter> xDevicePtr(static_cast<aclblasComplex*>(rawXMem));

    void* rawYMem = nullptr;
    aclRet = aclrtMalloc(&rawYMem, yBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for y failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<aclblasComplex, AclMemDeleter> yDevicePtr(static_cast<aclblasComplex*>(rawYMem));

    aclRet = aclrtMemcpy(xDevicePtr.get(), xBytes, xHostData.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("copy x to device failed. ERROR: %d\n", aclRet); return aclRet);

    aclRet = aclrtMemcpy(yDevicePtr.get(), yBytes, yHostData.data(), yBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("copy y to device failed. ERROR: %d\n", aclRet); return aclRet);

    // 4. Invoke aclblasCsrot (c and s are Host pointers, rotating in place)
    blasRet = aclblasCsrot(handlePtr.get(), n, xDevicePtr.get(), incx, yDevicePtr.get(), incy, &c, &s);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCsrot failed. ERROR: %d\n", blasRet);
              return blasRet);

    // 5. Synchronize and wait for the task execution to complete
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    // 6. Copy the result from the Device back to the Host and print it
    std::vector<aclblasComplex> resultX(n);
    aclRet = aclrtMemcpy(resultX.data(), xBytes, xDevicePtr.get(), xBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("copy x from device to host failed. ERROR: %d\n", aclRet);
              return aclRet);
    for (int i = 0; i < n; i++) {
        LOG_PRINT("x[%d] is: %f + %fi\n", i, resultX[i].real, resultX[i].imag);
    }

    std::vector<aclblasComplex> resultY(n);
    aclRet = aclrtMemcpy(resultY.data(), yBytes, yDevicePtr.get(), yBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("copy y from device to host failed. ERROR: %d\n", aclRet);
              return aclRet);
    for (int i = 0; i < n; i++) {
        LOG_PRINT("y[%d] is: %f + %fi\n", i, resultY[i].real, resultY[i].imag);
    }

    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasCsrotTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasCsrotTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

### aclblasSrot

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasSrot(
    aclblasHandle_t handle, int n, float* x, int incx, float* y, int incy, const float* c, const float* s);
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| n | Input | int | Number of elements participating in the rotation, Host memory |
| x | Input/Output | float* (FP32) | FP32 vector, modified in place, accessed by the incx stride, Device memory |
| incx | Input | int | Stride between consecutive elements in vector x, which can be positive, negative, or zero, Host memory |
| y | Input/Output | float* (FP32) | FP32 vector, modified in place, accessed by the incy stride, Device memory |
| incy | Input | int | Stride between consecutive elements in vector y, which can be positive, negative, or zero, Host memory |
| c | Input | const float* | Scalar pointer to the Givens rotation parameter cos(θ), Host or Device memory, cannot be nullptr; the operator automatically determines its memory location through aclrtPointerGetAttributes at runtime |
| s | Input | const float* | Scalar pointer to the Givens rotation parameter sin(θ), Host or Device memory, cannot be nullptr; the operator automatically determines its memory location through aclrtPointerGetAttributes at runtime |

#### Constraint Description

**Ascend 950PR / Ascend 950DT (arch35):**

- handle cannot be nullptr; otherwise, ACLBLAS_STATUS_HANDLE_IS_NULLPTR is returned
- n is an integer; n <= 0 is a no-op (returning ACLBLAS_STATUS_SUCCESS directly, without modifying x or y, aligned with the `IF (N.LE.0) RETURN` semantics of the reference BLAS)
- When n > 0, x and y cannot be nullptr; otherwise, ACLBLAS_STATUS_INVALID_VALUE is returned
- incx and incy are integers, which can be positive, negative, or zero, none of which is intercepted:
  - The contiguous path is taken when incx == 1 and incy == 1
  - All other stride combinations (positive non-1, negative, and their mixtures) take the stride path; when either stride is 0, the independent zero-stride serial path is taken (always single-core), rotating the same element repeatedly per the reference implementation semantics; for a negative stride, stepping proceeds in the negative direction from the vector tail
- When the product of (n-1) * stride exceeds the int32 representable range, ACLBLAS_STATUS_INVALID_VALUE is returned to avoid address offset overflow on the kernel side
- c and s can be host memory pointers or device memory pointers, pointing to the cos/sin scalar values, with the memory location automatically determined by the operator at runtime through aclrtPointerGetAttributes; ACLBLAS_STATUS_INVALID_VALUE is returned when c or s is nullptr
- The scalar values pointed to by c and s can be any FP32 value (including the identity rotation with c == 1 and s == 0, which is not short-circuited and executes the rotation formula normally)
- Accuracy standard: FP32 single benchmark (MARE ≤ 10·2⁻¹³, MERE ≤ 2⁻¹³)

**Atlas A2 / Atlas A3 series products (arch22):**

- A null handle returns `ACLBLAS_STATUS_HANDLE_IS_NULLPTR`, with priority over other parameter checks.
- n < 0 returns `ACLBLAS_STATUS_INVALID_VALUE`; n == 0 quickly returns success, without accessing data or launching the kernel.
- When n > 0, x/y/c/s must not be null; incx/incy must not be INT_MIN; the 64-bit-computed `(n-1)*abs(inc)` must not exceed INT32_MAX, and invalid parameters return `ACLBLAS_STATUS_INVALID_VALUE`.
- Both positive and negative strides take effect, with a negative stride counting from the physical vector tail, and strided elements keeping their original values. Both outputs use the x/y before this rotation.
- When either stride is 0, updates are performed one by one in Netlib order, consistent with arch35: that vector repeatedly accesses the first element, with each rotation using the result written back by the previous one; when both strides are 0, the same pair of elements is rotated n times consecutively.
- c/s can each independently be a Host or Device pointer. Device scalars are read directly by the kernel on the handle stream, without D2H synchronization. A successful return means it has been submitted, and the stream needs to be synchronized before reading the result.
- No special short-circuit is applied to scalar values, and Inf/NaN propagate naturally according to the formula. Accuracy follows the task mixed tolerance: atol=rtol=2^-13, matched ratio >=0.99, with the maximum absolute error upper limit of `max(1e-2, 32 * ULP(golden_at_max_error))`; non-finite values are judged separately.
- The contiguous path (incx == incy == 1) executes multi-core with 4096-element tiles when n > 4096, and single-core when n <= 4096; the non-zero stride path (multi-core when n > 256) uses exact 4-byte bursts and negative-stride Gather; when either stride is 0, an independent serial kernel is used, always single-core sequential computation to preserve the repeated update dependency. The tail does not exceed the read/write range, and there is no GM workspace.
- The negative-n and INT_MIN return codes of A2/A3 differ from the existing behavior of arch35, keeping the declared contracts of each architecture.

Functional tests are located in `test/rot/srot/arch22/` and are run through the repository GTest entry. `TC_PF_*` provides the execution entry for performance collection, and GTest success only means the invocation succeeded; the performance threshold of community tasks is verified by the external `msprof op` acceptance on the specified device, with results in the code PR description.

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

int aclblasSrotTest(AclContext& ctx)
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
    int n = 4;
    int incx = 1;
    int incy = 1;
    float c = 0.8f;
    float s = 0.6f;
    std::vector<float> xHostData = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> yHostData = {5.0f, 6.0f, 7.0f, 8.0f};
    size_t xBytes = n * sizeof(float);
    size_t yBytes = n * sizeof(float);

    // 3. Allocate Device memory and copy data
    void* rawXMem = nullptr;
    auto aclRet = aclrtMalloc(&rawXMem, xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for x failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<float, AclMemDeleter> xDevicePtr(static_cast<float*>(rawXMem));

    void* rawYMem = nullptr;
    aclRet = aclrtMalloc(&rawYMem, yBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for y failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<float, AclMemDeleter> yDevicePtr(static_cast<float*>(rawYMem));

    aclRet = aclrtMemcpy(xDevicePtr.get(), xBytes, xHostData.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for x failed. ERROR: %d\n", aclRet); return aclRet);

    aclRet = aclrtMemcpy(yDevicePtr.get(), yBytes, yHostData.data(), yBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for y failed. ERROR: %d\n", aclRet); return aclRet);

    // 4. Invoke aclblasSrot (c and s are Host pointers, rotating in place)
    blasRet = aclblasSrot(handlePtr.get(), n, xDevicePtr.get(), incx, yDevicePtr.get(), incy, &c, &s);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSrot failed. ERROR: %d\n", blasRet);
              return blasRet);

    // 5. Synchronize and wait for the task execution to complete
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    // 6. Copy the result from the Device back to the Host and print it
    std::vector<float> resultX(n, 0);
    aclRet = aclrtMemcpy(resultX.data(), xBytes, xDevicePtr.get(), xBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("copy x from device to host failed. ERROR: %d\n", aclRet);
              return aclRet);
    for (int i = 0; i < n; i++) {
        LOG_PRINT("x[%d] is: %f\n", i, resultX[i]);
    }

    std::vector<float> resultY(n, 0);
    aclRet = aclrtMemcpy(resultY.data(), yBytes, yDevicePtr.get(), yBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("copy y from device to host failed. ERROR: %d\n", aclRet);
              return aclRet);
    for (int i = 0; i < n; i++) {
        LOG_PRINT("y[%d] is: %f\n", i, resultY[i]);
    }

    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasSrotTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasSrotTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

### aclblasCrot

#### Product Support

- Ascend 950PR: supported
- Ascend 950DT: not supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasCrot(
    aclblasHandle_t handle, int n, aclblasComplex* x, int incx, aclblasComplex* y, int incy,
    const float* c, const aclblasComplex* s);
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| n | Input | int | Number of elements participating in the rotation, Host memory |
| x | Input/Output | aclblasComplex* (FP32 complex) | Complex vector, modified in place to `c*x + s*y`, accessed by the incx stride, Device memory |
| incx | Input | int | Stride between consecutive elements in vector x, which can be positive/negative/zero, Host memory |
| y | Input/Output | aclblasComplex* (FP32 complex) | Complex vector, modified in place to `c*y - conj(s)*x`, accessed by the incy stride, Device memory |
| incy | Input | int | Stride between consecutive elements in vector y, which can be positive/negative/zero, Host memory |
| c | Input | const float* | Real-valued scalar pointer to the rotation cosine cos(θ), Host or Device memory, cannot be nullptr; the operator automatically determines its memory location through aclrtPointerGetAttributes at runtime |
| s | Input | const aclblasComplex* | Complex scalar pointer to the rotation sine sin(θ) (FP32 for each of the real and imaginary parts), Host or Device memory, cannot be nullptr; the operator automatically determines its memory location through aclrtPointerGetAttributes at runtime, independent of the location of c (mixing is allowed) |

#### Constraint Description

**Ascend 950PR (arch35):**

- handle cannot be nullptr; otherwise, ACLBLAS_STATUS_HANDLE_IS_NULLPTR is returned
- n is an integer; n <= 0 is a no-op (returning ACLBLAS_STATUS_SUCCESS directly, without modifying x or y; this convention comes from the n ≤ 0 description of the task specification §2.4)
- When n > 0, if any of x, y, c, or s is nullptr, ACLBLAS_STATUS_INVALID_VALUE is returned
- incx and incy are integers, which can be positive, negative, or zero, none of which is intercepted:
  - The contiguous path (SIMD) is taken when incx == 1 and incy == 1
  - All other stride combinations (including positive non-1, negative, zero, and their mixtures) take the stride path (SIMT); for a negative stride, stepping proceeds in the negative direction from the vector tail
  - For a zero stride, the same element is rotated repeatedly per the convention of the task specification §2.1.4 (each iteration re-reads the same address, with N serial accumulations; the reference BLAS csrot explicitly requires INCX to be non-zero, so this convention can only come from the task specification)
- When the product of (n-1) * |stride| exceeds the int32 representable range, ACLBLAS_STATUS_INVALID_VALUE is returned to avoid address offset overflow on the kernel side
- c and s can be host memory pointers or device memory pointers, with the memory location automatically determined by the operator at runtime through aclrtPointerGetAttributes
- The scalar values pointed to by c and s can be any FP32 value (including the identity rotation with c == 1 and s == 0, which is not short-circuited and executes the rotation formula normally)
- **Semantic differences from aclblasCsrot**: the rotation sine s of `aclblasCrot` is complex, and the update of y uses the conjugate of s:

  ```text
  x'[k] = c*x[k] + s*y[j]
  y'[j] = c*y[j] - conj(s)*x[k]        (*using the x[k] before the rotation*)
  ```

  whereas the s of `aclblasCsrot` is real-valued, and the update of y is `c*y - s*x`.
- In-place semantics: both x and y are updated in place; y' must use the x value before the rotation, and the implementation side reads the original value into registers/UB first and then writes it back
- **Aliased inputs**: when `x == y` (the same base address) and `incx == incy`, elements are processed independently, with deterministic results; when `x == y` and
  `incx != incy`, the host side detects the same base address and forces the single-threaded serial path (`serialOnly`), evaluating chained by logical index order,
  consistent with the golden data. Partially overlapping buffers (different base addresses but intersecting ranges) are not detected and are not within the contract
- **Reference source**: the complex s and `conj(s)` update is the extended semantics specified by the task specification §2.1.1; §2.1.5 clarifies that the reference BLAS has no
  crot routine, and the task specification references the LAPACK auxiliary routine archive (`reference/cublas_docs/netlib/crot.f`).
  It should not be extrapolated from `aclblasCsrot` (real s, no conjugation)
- Accuracy standard: COMPLEX64 (real/imaginary parts judged separately per FP32, `atol = rtol = 2^-13`, `required_matched_ratio = 0.99`)
- Performance standard (Ascend 950PR, kernel average per-invocation elapsed time): n=1048576 ≤ 21.96us, n=2097152 ≤ 43.70us, n=4194304 ≤ 119.52us

**Atlas A2 / Atlas A3 series products (arch22):**

- Validation in the following order: a null handle returns `ACLBLAS_STATUS_HANDLE_IS_NULLPTR`; n < 0 returns
  `ACLBLAS_STATUS_INVALID_VALUE`; n == 0 returns success, without accessing other pointers or checking strides.
- When n > 0, x, y, c, and s must all be non-null; when incx/incy is 0 or INT32_MIN,
  `ACLBLAS_STATUS_INVALID_VALUE` is returned. The Host computes `(n-1)*abs(inc)` in int64,
  and exceeding INT32_MAX also returns that error code. These restrictions differ from the negative n and zero stride semantics of arch35.
- Non-zero positive and negative strides are supported, with a negative stride counting from the tail of the corresponding physical span. x/y are updated in place respectively,
  with both results using the input before the rotation; stride gaps keep their original values. The caller provides x/y storage regions that do not overlap with each other.
- The locations of c/s are determined respectively through `aclrtPointerGetAttributes`, supporting Host, Device, and both mixed combinations.
  Host scalars are dispatched by value, and Device scalars are read by the kernel on the stream bound to the handle.
  The API does not allocate a workspace or perform stream synchronization; the caller synchronizes before reading the output and releasing Device parameters.
- The contiguous path uses 2048 complex numbers as a tile, with double-buffered transfer and vector instructions for computation; cores are allocated by complete tiles.
  Each tile reorganizes the real/imaginary parts through a 16×8 FLOAT32 block transposition, computes with masks and then inverse-transposes, with UB totaling 160 KiB;
  the FLOAT32 rounding order of independent multiplication and addition/subtraction is retained.
  The stride path reads the original values by logical index and writes back element by element; unaligned base addresses and stride scenarios use a single core to avoid DMA write granularity overlap.
- The real and imaginary parts each use the FLOAT32 mixed tolerance: atol = rtol = 2^-13, with a matched ratio of at least 0.99,
  and per-element errors not exceeding max(1e-2, 32×ULP). Non-finite values are counted separately: NaN/NaN, same-sign Inf/Inf,
  and NaN/Inf are equivalent; finite/non-finite or opposite-sign Inf are not equivalent.
- Performance acceptance uses the Task Duration(us) of msprof op on 910B3, taking the mean of at least 10 valid samples after 5 warm-ups,
  with each case not exceeding 1.25 times the corresponding GPU benchmark. For the implementation and test steps, see
  [A2/A3 Self-Verification Description](../../test/rot/crot/arch22/README_en.md). The 910B3 self-verification result is 200/200 performance cases passing.

#### Invocation Example

```cpp
#include "acl/acl.h"
#include "cann_ops_blas.h"

// Handle creation and stream binding
aclblasHandle_t handle = nullptr;
aclrtStream stream = nullptr;
aclrtCreateStream(&stream);
aclblasCreate(&handle);
aclblasSetStream(handle, stream);

// x and y are complex64 vectors in Device memory, each with n elements (accessed by the incx/incy strides)
const float c = 0.6f;                        // Rotation cosine (real-valued)
aclblasComplex s{0.8f, 0.1f};                // Rotation sine (complex)

aclblasStatus_t ret = aclblasCrot(handle, n, x, incx, y, incy, &c, &s);
// The stream needs to be synchronized before reading back the result
aclrtSynchronizeStream(stream);
```

- `c` and `s` can also be placed in Device memory: pass the corresponding device pointers directly, and the operator identifies them automatically (the two locations can differ).
- For a complete compilable project example, see [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).
