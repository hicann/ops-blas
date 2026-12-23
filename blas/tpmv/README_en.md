# Tpmv Operator

## Operator Overview

tpmv (Triangular Packed Matrix-Vector Multiplication) implements the multiplication of a triangular packed matrix and a vector. This operator is optimized for the packed storage characteristics of triangular matrices, adopting a compressed storage format to save memory space and efficiently completing the matrix-vector multiplication-accumulation.

Mathematical expression:

```text
x = op(A) * x
```

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasStpmv | Single-precision triangular packed matrix-vector multiplication (standard API) |
| aclblasStpmv_legacy | Single-precision triangular packed matrix-vector multiplication (early API) |
| aclblasCtpmv | Single-precision complex triangular packed matrix-vector multiplication |

## Operator Execution APIs

### aclblasStpmv

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: not supported
- Atlas A2 training products / Atlas A2 inference products: not supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasStpmv(aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, aclblasDiagType_t diag, int n, const float *AP, float *x, int incx)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| uplo | Input | aclblasFillMode_t | Matrix fill type: ACLBLAS_UPPER (upper triangle), ACLBLAS_LOWER (lower triangle), Host memory |
| trans | Input | aclblasOperation_t | Operation type on the matrix: ACLBLAS_OP_N (no transposition), ACLBLAS_OP_T (transposition), ACLBLAS_OP_C (conjugate transposition), Host memory |
| diag | Input | aclblasDiagType_t | Diagonal type: ACLBLAS_NON_UNIT (non-unit diagonal), ACLBLAS_UNIT (unit diagonal), Host memory |
| n | Input | int | Number of rows and columns of the triangular packed matrix, Host memory |
| AP | Input | const float* (FP32) | Triangular packed matrix, stored packed by column, with a total of n*(n+1)/2 elements, Device memory |
| x | Input/Output | float* (FP32) | Contains n logical elements; when n > 0, the physical span is at least 1+(n-1)*\|incx\| elements, Device memory |
| incx | Input | int | Stride between logical elements in x, which can be positive or negative but not 0, Host memory |

#### Constraint Description

- n >= 0
- incx != 0

#### Storage Layout

- AP uses 0-based column-compressed indices: when uplo = ACLBLAS_UPPER, A(i,j) (0 <= i <= j < n) is located at AP[i + j*(j+1)/2]; when uplo = ACLBLAS_LOWER, A(i,j) (0 <= j <= i < n) is located at AP[i + j*(2*n-j-1)/2].
- x contains n logical elements. When incx > 0, logical element i is located at x[i*incx]; when incx < 0, it is located at x[(n-1-i)*|incx|]. Therefore, when n > 0, the physical storage contains at least 1+(n-1)*|incx| elements.

#### Invocation Example

The sample code is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

```cpp
#include <cstdio>
#include <memory>
#include <type_traits>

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

int aclblasStpmvTest(AclContext& ctx)
{
    constexpr int n = 3;
    constexpr int incx = 1;
    constexpr size_t apSize = n * (n + 1) / 2 * sizeof(float);
    constexpr size_t xSize = n * sizeof(float);

    // Upper triangular packed matrix (packed by column): [[1,2,3],[0,5,6],[0,0,9]]
    float hAP[n * (n + 1) / 2] = {1.0f, 2.0f, 5.0f, 3.0f, 6.0f, 9.0f};
    float hX[n] = {1.0f, 1.0f, 1.0f};

    void *rawAP = nullptr;
    auto aclRet = aclrtMalloc(&rawAP, apSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dAP(rawAP);

    void *rawX = nullptr;
    aclRet = aclrtMalloc(&rawX, xSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dX(rawX);

    aclRet = aclrtMemcpy(dAP.get(), apSize, hAP, apSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    aclRet = aclrtMemcpy(dX.get(), xSize, hX, xSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasHandle_t>::type, AclblasHandleDeleter> handle(rawHandle);

    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handle.get()), ctx.Stream());
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    blasRet = aclblasStpmv(
        static_cast<aclblasHandle_t>(handle.get()), ACLBLAS_UPPER, ACLBLAS_OP_N, ACLBLAS_NON_UNIT, n,
        static_cast<const float*>(dAP.get()), static_cast<float*>(dX.get()), incx);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    aclRet = aclrtSynchronizeStream(ctx.Stream());
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    aclRet = aclrtMemcpy(hX, xSize, dX.get(), xSize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    // Expected result: x = A*x = {6, 11, 9}
    for (int i = 0; i < n; i++) {
        printf("x[%d] = %f\n", i, hX[i]);
    }

    return 0;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasStpmvTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    return 0;
}
```

### aclblasCtpmv

#### Product Support

- Ascend 950PR / Ascend 950DT: supported (arch35)
- Atlas A3 training products / Atlas A3 inference products: supported (arch22)
- Atlas A2 training products / Atlas A2 inference products: supported (arch22)

The following workspace allocation description targets arch35; for the scope and test description of arch22, see the [A2/A3 Test Description](../../test/tpmv/ctpmv/README.md).

#### Function Prototype

```cpp
aclblasStatus_t aclblasCtpmv(aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, aclblasDiagType_t diag, int n, const aclblasComplex *AP, aclblasComplex *x, int incx)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| uplo | Input | aclblasFillMode_t | Matrix fill type: ACLBLAS_UPPER (upper triangle), ACLBLAS_LOWER (lower triangle), Host memory |
| trans | Input | aclblasOperation_t | Operation type on the matrix: ACLBLAS_OP_N (no transposition), ACLBLAS_OP_T (transposition), ACLBLAS_OP_C (conjugate transposition), Host memory |
| diag | Input | aclblasDiagType_t | Diagonal type: ACLBLAS_NON_UNIT (non-unit diagonal), ACLBLAS_UNIT (unit diagonal, with the diagonal assumed to be 1 and the AP diagonal positions not read), Host memory |
| n | Input | int | Number of rows and columns of the triangular packed matrix, Host memory |
| AP | Input | const aclblasComplex* (COMPLEX64) | Triangular packed matrix, stored packed by column, with a total of n*(n+1)/2 complex elements, Device memory |
| x | Input/Output | aclblasComplex* (COMPLEX64) | Contains n logical elements; when n > 0, the physical span is at least 1+(n-1)*\|incx\| complex elements, Device memory |
| incx | Input | int | Stride between logical elements in x, which can be positive or negative but not 0, Host memory |

#### Constraint Description

- n >= 0 (n = 0 is a valid no-op, returning success directly)
- Arch22 (Atlas A2/A3): `n <= 4096`; `ACLBLAS_STATUS_NOT_SUPPORTED` is returned when `n > 4096`. This upper limit comes from the Arch22 implementation and does not apply to Arch35.
- Arch35 (Ascend 950): the current Host parameter validation does not perform the preceding `n <= 4096` upper limit check; the actually usable range is still constrained by the Arch35 implementation, device resources, and workspace capacity.
- incx != 0 and incx cannot be INT32_MIN (the stride has no valid use case, explicitly rejected to align with the ctpsv rule, issue #1401)
- The physical span of x must satisfy 2×(1+(n-1)×|incx|) <= UINT32_MAX (the kernel addresses x at uint32 float granularity, with ACLBLAS_STATUS_NOT_SUPPORTED returned when exceeded, issue #1401)
- The diagonal positions of AP are not read when diag = ACLBLAS_UNIT (diagonal elements participate in the computation as 1)
- The API asynchronously submits zeroing, copying, and computation on the stream bound to `handle`, and a successful return does not mean that the Device computation has completed. That stream must be synchronized before reading or releasing `AP` or `x`, and the synchronization return value must be checked.
- The temporary storage reuses the workspace of the handle, with no allocation or release inside the operator and no implicit synchronization. Consecutive invocations must be submitted in order on the same stream; sharing data across streams requires the caller to establish dependencies.
- Let `S = n * sizeof(aclblasComplex)`: T/C with `incx=1 and n>=8` requires `3*S+32768` bytes; N with `n<=32` requires `2*S`; N with `32<n<=128` requires `33*S`; and the remaining paths require `(B+9)*S`, where `B=1` when `n<=8`, and `B=min(n, number of AIV cores)` otherwise.
- A 32 MiB default workspace is pre-allocated when the handle is created. `ACLBLAS_STATUS_EXECUTION_FAILED` is returned when the capacity is insufficient, and you can configure a sufficiently large device buffer with `aclblasSetWorkspace` first and retry. The user workspace must remain valid until the associated stream completes, and the library does not release it.
- AP uses 0-based column-compressed indices: when uplo = ACLBLAS_UPPER, A(i,j) (0 <= i <= j < n) is located at AP[i + j*(j+1)/2]; when uplo = ACLBLAS_LOWER, A(i,j) (0 <= j <= i < n) is located at AP[i + j*(2*n-j-1)/2].
- x contains n logical elements. When incx > 0, logical element i is located at x[i*incx]; when incx < 0, it is located at x[(n-1-i)*|incx|]. incx != 0; when n > 0, the physical storage contains at least 1+(n-1)*|incx| complex elements.

#### Invocation Example

The sample code is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

```cpp
#include <cstdio>
#include <vector>

#include "acl/acl.h"
#include "cann_ops_blas.h"

int main()
{
    int32_t deviceId = 0;
    auto ret = aclInit(nullptr);
    ret = aclrtSetDevice(deviceId);
    aclrtStream stream = nullptr;
    ret = aclrtCreateStream(&stream);
    aclblasHandle_t handle = nullptr;
    ret = aclblasCreate(&handle);
    ret = aclblasSetStream(handle, stream);

    // n=4 upper triangular complex packed matrix, op(A)=A, non-unit diagonal, with x updated in place
    constexpr int n = 4;
    std::vector<aclblasComplex> ap(n * (n + 1) / 2);
    std::vector<aclblasComplex> x(n);
    // ... fill in ap (packed column-major) and x ...
    aclblasComplex *apDev = nullptr;
    aclblasComplex *xDev = nullptr;
    aclrtMalloc(reinterpret_cast<void **>(&apDev), ap.size() * sizeof(aclblasComplex), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(reinterpret_cast<void **>(&xDev), x.size() * sizeof(aclblasComplex), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(apDev, ap.size() * sizeof(aclblasComplex), ap.data(), ap.size() * sizeof(aclblasComplex),
                ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(xDev, x.size() * sizeof(aclblasComplex), x.data(), x.size() * sizeof(aclblasComplex),
                ACL_MEMCPY_HOST_TO_DEVICE);

    ret = aclblasCtpmv(handle, ACLBLAS_UPPER, ACLBLAS_OP_N, ACLBLAS_NON_UNIT, n, apDev, xDev, 1);
    if (ret != ACLBLAS_STATUS_SUCCESS) {
        printf("aclblasCtpmv failed, ret=%d\n", static_cast<int>(ret));
    }

    // AP, x, and the workspace must survive until the asynchronous tasks of this stream complete.
    ret = aclrtSynchronizeStream(stream);
    if (ret != ACL_SUCCESS) {
        printf("stream synchronization failed, ret=%d\n", static_cast<int>(ret));
        return 1;
    }

    aclrtFree(apDev);
    aclrtFree(xDev);
    aclblasDestroy(handle);
    aclrtDestroyStream(stream);
    ret = aclrtResetDevice(deviceId);
    ret = aclFinalize();
    return 0;
}
```

### aclblasStpmv_legacy

#### Product Support

- Ascend 950PR / Ascend 950DT: not supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasStpmv_legacy(aclblasHandle_t handle, aclblasFillMode_t uplo, aclblasOperation_t trans, aclblasDiagType_t diag, int64_t n, const float *aPacked, const float *x, float *y, int64_t incx)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| uplo | Input | aclblasFillMode_t | Matrix fill type: ACLBLAS_UPPER or ACLBLAS_LOWER, Host memory |
| trans | Input | aclblasOperation_t | Operation type on the matrix, Host memory |
| diag | Input | aclblasDiagType_t | Diagonal type, Host memory |
| n | Input | int64_t | Number of rows and columns of the triangular packed matrix A, Host memory |
| aPacked | Input | const float* (FP32) | Triangular packed matrix float array, Device memory |
| x | Input | const float* (FP32) | float input vector, containing n elements, Device memory |
| y | Output | float* (FP32) | float output vector, containing n elements, Device memory |
| incx | Input | int64_t | Stride between consecutive elements in x, Host memory |

#### Constraint Description

- n >= 0
- incx != 0

#### Invocation Example

The sample code is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

```cpp
#include <cstdio>
#include <memory>
#include <type_traits>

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

int aclblasStpmvLegacyTest(AclContext& ctx)
{
    constexpr int64_t n = 3;
    constexpr int64_t incx = 1;
    constexpr size_t apSize = static_cast<size_t>(n) * (n + 1) / 2 * sizeof(float);
    constexpr size_t xSize = static_cast<size_t>(n) * sizeof(float);

    // Upper triangular packed matrix (packed by column): [[1,2,3],[0,5,6],[0,0,9]]
    float hAP[n * (n + 1) / 2] = {1.0f, 2.0f, 5.0f, 3.0f, 6.0f, 9.0f};
    float hX[n] = {1.0f, 1.0f, 1.0f};
    float hY[n] = {0.0f, 0.0f, 0.0f};

    void *rawAP = nullptr;
    auto aclRet = aclrtMalloc(&rawAP, apSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dAP(rawAP);

    void *rawX = nullptr;
    aclRet = aclrtMalloc(&rawX, xSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dX(rawX);

    void *rawY = nullptr;
    aclRet = aclrtMalloc(&rawY, xSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dY(rawY);

    aclRet = aclrtMemcpy(dAP.get(), apSize, hAP, apSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    aclRet = aclrtMemcpy(dX.get(), xSize, hX, xSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasHandle_t>::type, AclblasHandleDeleter> handle(rawHandle);

    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handle.get()), ctx.Stream());
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    blasRet = aclblasStpmv_legacy(
        static_cast<aclblasHandle_t>(handle.get()), ACLBLAS_UPPER, ACLBLAS_OP_N, ACLBLAS_NON_UNIT, n,
        static_cast<const float*>(dAP.get()), static_cast<const float*>(dX.get()),
        static_cast<float*>(dY.get()), incx);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    aclRet = aclrtSynchronizeStream(ctx.Stream());
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    aclRet = aclrtMemcpy(hY, xSize, dY.get(), xSize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    // Expected result: y = A*x = {6, 11, 9}
    for (int64_t i = 0; i < n; i++) {
        printf("y[%lld] = %f\n", static_cast<long long>(i), hY[i]);
    }

    return 0;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasStpmvLegacyTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    return 0;
}
```
