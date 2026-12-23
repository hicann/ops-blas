# Tpsv Operator

## Operator Overview

tpsv (Triangular Packed matrix Solve) solves triangular linear systems. This operator is optimized for the packed storage format of triangular matrices, supporting forward and backward solving.

Mathematical expression:

```text
op(A) * x = b
```

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasStpsv | Single-precision triangular packed matrix solver |
| aclblasCtpsv | Single-precision complex triangular packed matrix solver |

## Operator Execution APIs

### aclblasStpsv

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasStpsv(aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, aclblasDiagType_t diag, int n, const float *AP, float *x, int incx)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| uplo | Input | aclblasFillMode_t | ACLBLAS_UPPER(121) — A is an upper triangular matrix; ACLBLAS_LOWER(122) — A is a lower triangular matrix, Host memory |
| trans | Input | aclblasOperation_t | ACLBLAS_OP_N(111) — op(A) = A; ACLBLAS_OP_T(112) — op(A) = A^T; ACLBLAS_OP_C(113) — op(A) = A^H (equivalent to T for FP32), Host memory |
| diag | Input | aclblasDiagType_t | ACLBLAS_NON_UNIT(131) — diagonal elements are read from AP; ACLBLAS_UNIT(132) — diagonal elements are fixed to 1, Host memory |
| n | Input | int | Matrix order, n >= 0. n == 0 is a no-op returning success directly, Host memory |
| AP | Input | const float* (FP32) | Packed triangular matrix pointer, with a total of n*(n+1)/2 elements, Device memory |
| x | Input/Output | float* (FP32) | Stores the right-hand vector b on input, and is overwritten in place with the solution vector x on output, Device memory |
| incx | Input | int | Storage increment of x, incx != 0 (can be positive or negative). x is stored in reverse when incx < 0, Host memory |

#### Constraint Description

- n >= 0, with n == 0 being a no-op returning success directly
- uplo must be ACLBLAS_UPPER or ACLBLAS_LOWER
- trans must be ACLBLAS_OP_N, ACLBLAS_OP_T, or ACLBLAS_OP_C
- diag must be ACLBLAS_NON_UNIT or ACLBLAS_UNIT
- incx != 0 (can be positive or negative)
- arch35 (Ascend 950PR / Ascend 950DT) requires the index span of x to satisfy `(n - 1) * |incx| < UINT32_MAX`; `ACLBLAS_STATUS_NOT_SUPPORTED` is returned when the span reaches or exceeds `UINT32_MAX`, avoiding device-side uint32 index wrapping
- AP and x cannot be nullptr when n > 0
- No singular/near-singular detection: the caller must ensure that the diagonal elements are non-zero when diag = ACLBLAS_NON_UNIT

#### Return Values

| Scenario | Return Value |
|--------|---------|
| Normal execution / n == 0 no-op | `ACLBLAS_STATUS_SUCCESS` |
| handle is nullptr | `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` |
| n < 0 / incx == 0 / invalid enumeration values of uplo, trans, diag / AP or x being nullptr when n > 0 | `ACLBLAS_STATUS_INVALID_VALUE` |
| arch22 implementation: n > 32768 (capacity upper bound of the whole-solution-vector UB resident policy) | `ACLBLAS_STATUS_NOT_SUPPORTED` |
| arch35 implementation: `(n - 1) * abs(incx) >= UINT32_MAX` (the x index span reaching the device uint32 representation limit) | `ACLBLAS_STATUS_NOT_SUPPORTED` |

> The arch22 (Atlas A2 / Atlas A3) implementation adopts the "whole-solution-vector UB resident" policy, constrained by the UB capacity with an order upper bound
> of `n <= 32768`; when exceeded, the host side returns `ACLBLAS_STATUS_NOT_SUPPORTED` directly, without producing UB overflow.

#### Invocation Example

The sample code is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

```cpp
#include <cstdio>
#include <memory>
#include <type_traits>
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

int aclblasStpsvTest(AclContext& ctx)
{
    aclrtStream stream = ctx.Stream();

    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCreate failed. ERROR: %d\n", blasRet);
              return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasHandle_t>::type, BlasHandleDeleter> handlePtr(rawHandle);

    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handlePtr.get()), stream);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSetStream failed. ERROR: %d\n", blasRet);
              return blasRet);

    constexpr int n = 2;
    constexpr int incx = 1;
    constexpr int apSize = n * (n + 1) / 2;
    constexpr size_t apBytes = apSize * sizeof(float);
    constexpr size_t xBytes = n * sizeof(float);

    std::vector<float> hAP = {1.0f, 2.0f, 3.0f};
    std::vector<float> hX = {1.0f, 8.0f};

    void* rawAP = nullptr;
    aclError aclRet;
    aclRet = aclrtMalloc(&rawAP, apBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for AP failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dAPtr(rawAP, aclrtFree);

    void* rawX = nullptr;
    aclRet = aclrtMalloc(&rawX, xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for x failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dXPtr(rawX, aclrtFree);

    aclRet = aclrtMemcpy(dAPtr.get(), apBytes, hAP.data(), apBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for AP failed. ERROR: %d\n", aclRet); return aclRet);

    aclRet = aclrtMemcpy(dXPtr.get(), xBytes, hX.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for x failed. ERROR: %d\n", aclRet); return aclRet);

    blasRet = aclblasStpsv(
        static_cast<aclblasHandle_t>(handlePtr.get()), ACLBLAS_LOWER, ACLBLAS_OP_N, ACLBLAS_NON_UNIT,
        n, static_cast<const float*>(dAPtr.get()), static_cast<float*>(dXPtr.get()), incx);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasStpsv failed. ERROR: %d\n", blasRet);
              return blasRet);

    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    std::vector<float> xResult(n, 0.0f);
    aclRet = aclrtMemcpy(xResult.data(), xBytes, dXPtr.get(), xBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy result failed. ERROR: %d\n", aclRet); return aclRet);
    for (int i = 0; i < n; i++) {
        LOG_PRINT("x[%d] = %f\n", i, xResult[i]);
    }

    LOG_PRINT("aclblasStpsv test passed\n");
    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasStpsvTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasStpsvTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

### aclblasCtpsv

#### Product Support

- Ascend 950PR / Ascend 950DT: supported (arch35)
- Atlas A3 training products / Atlas A3 inference products: supported (arch22)
- Atlas A2 training products / Atlas A2 inference products: supported (arch22)

- Ascend 950PR / 950DT is supported by the implementation in `blas/tpsv/arch35/`; the Atlas A2/A3 series products are supported by the implementation in `blas/tpsv/arch22/` (same family and directory as the already-merged real-valued aclblasStpsv), and the arch22 accuracy/performance acceptance environment is Atlas 800I A2 (Ascend 910B3) + CANN 9.1.0.

#### Function Prototype

```cpp
aclblasStatus_t aclblasCtpsv(aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, aclblasDiagType_t diag, int n, const aclblasComplex *AP, aclblasComplex *x, int incx)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| uplo | Input | aclblasFillMode_t | ACLBLAS_UPPER(121) — A is an upper triangular matrix; ACLBLAS_LOWER(122) — A is a lower triangular matrix, Host memory |
| trans | Input | aclblasOperation_t | ACLBLAS_OP_N(111) — op(A) = A; ACLBLAS_OP_T(112) — op(A) = A^T; ACLBLAS_OP_C(113) — op(A) = A^H, Host memory |
| diag | Input | aclblasDiagType_t | ACLBLAS_NON_UNIT(131) — diagonal elements are read from AP; ACLBLAS_UNIT(132) — diagonal elements are fixed to 1, Host memory |
| n | Input | int | Matrix order, n >= 0. n == 0 is a no-op returning success directly, Host memory |
| AP | Input | const aclblasComplex* (COMPLEX64) | Packed triangular matrix pointer, with a total of n*(n+1)/2 complex elements, Device memory |
| x | Input/Output | aclblasComplex* (COMPLEX64) | Stores the right-hand vector b on input, and is overwritten in place with the solution vector x on output, Device memory |
| incx | Input | int | Storage increment of x, incx != 0 (can be positive or negative). x is stored in reverse when incx < 0, Host memory |

#### Constraint Description

- n >= 0, with n == 0 being a no-op returning success directly (n = 0 precedes the AP/x null pointer check, and AP and x can be nullptr in this case)
- uplo must be ACLBLAS_UPPER or ACLBLAS_LOWER
- trans must be ACLBLAS_OP_N, ACLBLAS_OP_T, or ACLBLAS_OP_C (for complex numbers, the pure transposition OP_T and the conjugate transposition OP_C are two different semantics, not folded by the host side)
- diag must be ACLBLAS_NON_UNIT or ACLBLAS_UNIT
- incx != 0 (can be positive or negative)
- arch35 (Ascend 950PR / Ascend 950DT) requires the x index span `(n - 1) * |incx| < UINT32_MAX`; `ACLBLAS_STATUS_NOT_SUPPORTED` is returned when it reaches or exceeds this boundary, avoiding device-side uint32 view length and element offset wrapping
- AP and x cannot be nullptr
- Packed storage indices (0-based): A(i,j) (i <= j) is stored at AP[i + j*(j+1)/2] when uplo = ACLBLAS_UPPER; A(i,j) (i >= j) is stored at AP[i + (2*n-j-1)*j/2] when uplo = ACLBLAS_LOWER
- Diagonal elements are not accessed when diag = ACLBLAS_UNIT, assuming the diagonal is always (1,0)
- This operator performs no singular or near-singular detection, and the caller is required to ensure that the diagonal elements are non-zero when diag = ACLBLAS_NON_UNIT; Inf/NaN inputs are not intercepted early, propagating along the dependency chain per IEEE floating-point rules
- Invalid uplo/trans/diag enumerations, n < 0, incx == 0, or AP/x being nullptr when n > 0 return ACLBLAS_STATUS_INVALID_VALUE; a nullptr handle returns ACLBLAS_STATUS_HANDLE_IS_NULLPTR
- arch35 (Ascend 950PR / Ascend 950DT) returns `ACLBLAS_STATUS_NOT_SUPPORTED` when the x index span `(n - 1) * |incx| >= UINT32_MAX`
- **Dual-layer semantics of the arch22 (Atlas A2/A3) support domain**:
  - **Index safety domain n ∈ [1, 65535]**: the uint32 index domain upper limit of n(n+1)/2 < 2^31 (ACLBLAS_STATUS_INVALID_VALUE is returned when n > 65535);
  - **UB capability domain**: the tier of the super-vector Unified Buffer resident budget (about n > 10K, floating with the trans/incx combination; the host-side guard-style joint inequality is the authoritative determination, with the same formula as the kernel side) returns ACLBLAS_STATUS_NOT_SUPPORTED;
  - (4096, ~10K] is the functionally correct window without performance optimization (x plane segmented resident path); the test and accuracy/performance acceptance coverage scope is n ≤ 4096 (accuracy [0,2048] / performance [1,4096])

#### Invocation Example

The sample code is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

```cpp
#include <cstdio>
#include <memory>
#include <type_traits>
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

int aclblasCtpsvTest(AclContext& ctx)
{
    aclrtStream stream = ctx.Stream();

    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCreate failed. ERROR: %d\n", blasRet);
              return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasHandle_t>::type, BlasHandleDeleter> handlePtr(rawHandle);

    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handlePtr.get()), stream);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSetStream failed. ERROR: %d\n", blasRet);
              return blasRet);

    constexpr int n = 2;
    constexpr int incx = 1;
    constexpr int apSize = n * (n + 1) / 2;
    constexpr size_t apBytes = apSize * sizeof(aclblasComplex);
    constexpr size_t xBytes = n * sizeof(aclblasComplex);

    // lower packed: A = [[(1,0), 0], [(2,1), (3,0)]]
    std::vector<aclblasComplex> hAP = {{1.0f, 0.0f}, {2.0f, 1.0f}, {3.0f, 0.0f}};
    std::vector<aclblasComplex> hX = {{1.0f, 0.0f}, {8.0f, 3.0f}};

    void* rawAP = nullptr;
    aclError aclRet;
    aclRet = aclrtMalloc(&rawAP, apBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for AP failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dAPtr(rawAP, aclrtFree);

    void* rawX = nullptr;
    aclRet = aclrtMalloc(&rawX, xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for x failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dXPtr(rawX, aclrtFree);

    aclRet = aclrtMemcpy(dAPtr.get(), apBytes, hAP.data(), apBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for AP failed. ERROR: %d\n", aclRet); return aclRet);

    aclRet = aclrtMemcpy(dXPtr.get(), xBytes, hX.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for x failed. ERROR: %d\n", aclRet); return aclRet);

    blasRet = aclblasCtpsv(
        static_cast<aclblasHandle_t>(handlePtr.get()), ACLBLAS_LOWER, ACLBLAS_OP_N, ACLBLAS_NON_UNIT,
        n, static_cast<const aclblasComplex*>(dAPtr.get()), static_cast<aclblasComplex*>(dXPtr.get()), incx);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCtpsv failed. ERROR: %d\n", blasRet);
              return blasRet);

    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    std::vector<aclblasComplex> xResult(n, {0.0f, 0.0f});
    aclRet = aclrtMemcpy(xResult.data(), xBytes, dXPtr.get(), xBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy result failed. ERROR: %d\n", aclRet); return aclRet);
    for (int i = 0; i < n; i++) {
        LOG_PRINT("x[%d] = (%f, %f)\n", i, xResult[i].real, xResult[i].imag);
    }

    LOG_PRINT("aclblasCtpsv test passed\n");
    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasCtpsvTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasCtpsvTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```
