# Trsm Operator

## Operator Overview

The trsm (Triangular Solve with Multiple Right-hand sides) operator implements the triangular matrix linear system solver, with the core operation being op(A) \* X = alpha \* B (side=LEFT) or X \* op(A) = alpha \* B (side=RIGHT), where A is a triangular matrix, B is the right-hand matrix, and X is the solution matrix (overwriting B in place).

Mathematical expression:

```text
side == LEFT:  op(A) * X = alpha * B
side == RIGHT: X * op(A) = alpha * B
```

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasStrsm | Single-precision triangular matrix linear system solver |
| aclblasCtrsm | Single-precision complex triangular matrix linear system solver |

## Operator Execution APIs

### aclblasStrsm

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: not supported
- Atlas A2 training products / Atlas A2 inference products: not supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasStrsm(aclblasHandle_t handle, aclblasSideMode_t side, aclblasFillMode_t uplo, aclblasOperation_t trans, aclblasDiagType_t diag, int m, int n, const float* alpha, const float* A, int lda, float* B, int ldb)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| side | Input | aclblasSideMode_t | A on the left side of the equation (ACLBLAS_SIDE_LEFT) or the right side (ACLBLAS_SIDE_RIGHT), Host memory |
| uplo | Input | aclblasFillMode_t | A is an upper triangle (ACLBLAS_UPPER) or lower triangle (ACLBLAS_LOWER), referencing only the specified triangular part, Host memory |
| trans | Input | aclblasOperation_t | op(A) type: ACLBLAS_OP_N (no transposition), ACLBLAS_OP_T (transposition), ACLBLAS_OP_C (conjugate transposition, same as T for real values), Host memory |
| diag | Input | aclblasDiagType_t | Diagonal type: ACLBLAS_NON_UNIT (non-unit diagonal), ACLBLAS_UNIT (unit diagonal); UNIT is treated as 1 and the diagonal elements of A are not read, Host memory |
| m | Input | int | Number of rows of B, m >= 0, Host memory |
| n | Input | int | Number of columns of B, n >= 0, Host memory |
| alpha | Input | const float* (FP32) | Scalar coefficient, supporting only Host pointers; B is zeroed directly when alpha == 0, Host memory |
| A | Input | const float* (FP32) | Column-major triangular matrix, with dimensions m×m when side==LEFT and n×n when side==RIGHT, Device memory |
| lda | Input | int | Leading dimension of A (element count). lda >= max(1, m) when side==LEFT, and lda >= max(1, n) when side==RIGHT, Host memory |
| B | Input/Output | float* (FP32) | Column-major m×n matrix, taking the right-hand matrix as input and being overwritten in place with the solution matrix X as output, Device memory |
| ldb | Input | int | Leading dimension of B (element count), ldb >= max(1, m), Host memory |

#### Constraint Description

- `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` is returned when handle is nullptr
- m >= 0 and n >= 0; side must be ACLBLAS_SIDE_LEFT or ACLBLAS_SIDE_RIGHT, and `ACLBLAS_STATUS_INVALID_VALUE` is returned when m or n is negative
- uplo must be ACLBLAS_UPPER or ACLBLAS_LOWER; trans must be ACLBLAS_OP_N, ACLBLAS_OP_T, or ACLBLAS_OP_C; diag must be ACLBLAS_NON_UNIT or ACLBLAS_UNIT, with `ACLBLAS_STATUS_INVALID_VALUE` returned when invalid
- alpha cannot be nullptr, supporting only Host pointers, with `ACLBLAS_STATUS_INVALID_VALUE` returned when it is nullptr
- After the preceding checks pass, `ACLBLAS_STATUS_SUCCESS` is returned directly when `m == 0` or `n == 0`, without checking lda / ldb / A / B
- B cannot be nullptr for non-empty matrices; A cannot be nullptr when `alpha != 0`; `lda >= max(1, m)` when side == LEFT, `lda >= max(1, n)` when side == RIGHT, and `ldb >= max(1, m)`; `ACLBLAS_STATUS_INVALID_VALUE` is returned when these are not satisfied
- A is not referenced when `alpha == 0`, with the valid `m * n` region of B zeroed
- The caller must ensure that the diagonal elements of A are non-zero when `alpha != 0` and `diag == ACLBLAS_NON_UNIT`; this API performs no singularity detection
- The blocked and RIGHT large-n paths use an internal workspace to store transposition and blocking intermediate results, automatically expanded when the default workspace is insufficient; the derived matrix byte size and workspace size are computed in 64 bits
- The operator is executed asynchronously on the stream bound to the handle, and that stream needs to be synchronized before reading back the result
- Returning `ACLBLAS_STATUS_SUCCESS` only means the parameter checks, resource preparation, and task dispatch succeeded, and does not mean that B has completed the update; the caller must synchronize that stream before reading or reusing B. When the library workspace is insufficient and is automatically expanded, the stream bound to the handle is synchronized first; configuring a sufficient workspace in advance avoids this expansion synchronization

#### Invocation Example

The sample code is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md); for the tests and accuracy verification, see the [Test Guide](../../test/trsm/strsm/README_en.md).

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

int aclblasStrsmTest(AclContext& ctx)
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
    constexpr int m = 4;
    constexpr int n = 2;
    constexpr int lda = 4;
    constexpr int ldb = 4;
    constexpr size_t aSize = static_cast<size_t>(lda) * m * sizeof(float);
    constexpr size_t bSize = static_cast<size_t>(ldb) * n * sizeof(float);

    // Lower triangular matrix A (column-major):
    // [[2, 0, 0, 0],
    //  [1, 3, 0, 0],
    //  [0.5, 1.5, 4, 0],
    //  [0.25, 0.75, 2, 5]]
    float hA[lda * m] = {
        2.0f, 1.0f, 0.5f, 0.25f,
        0.0f, 3.0f, 1.5f, 0.75f,
        0.0f, 0.0f, 4.0f, 2.0f,
        0.0f, 0.0f, 0.0f, 5.0f
    };
    // Right-hand matrix B (column-major):
    // [[4, 8],
    //  [7, 14],
    //  [10, 20],
    //  [13, 26]]
    float hB[ldb * n] = {
        4.0f, 7.0f, 10.0f, 13.0f,
        8.0f, 14.0f, 20.0f, 26.0f
    };
    float alpha = 1.0f;

    // 3. Allocate Device memory and copy data
    void *rawA = nullptr;
    auto aclRet = aclrtMalloc(&rawA, aSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc A failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, void (*)(void*)> dA(rawA, [](void* p) { aclrtFree(p); });

    void *rawB = nullptr;
    aclRet = aclrtMalloc(&rawB, bSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc B failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, void (*)(void*)> dB(rawB, [](void* p) { aclrtFree(p); });

    aclRet = aclrtMemcpy(dA.get(), aSize, hA, aSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy H2D A failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(dB.get(), bSize, hB, bSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy H2D B failed. ERROR: %d\n", aclRet); return aclRet);

    // 4. Invoke aclblasStrsm
    blasRet = aclblasStrsm(
        static_cast<aclblasHandle_t>(handlePtr.get()), ACLBLAS_SIDE_LEFT, ACLBLAS_LOWER, ACLBLAS_OP_N,
        ACLBLAS_NON_UNIT, m, n, &alpha, static_cast<const float*>(dA.get()), lda,
        static_cast<float*>(dB.get()), ldb);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasStrsm failed. ERROR: %d\n", blasRet);
              return blasRet);

    // 5. Synchronize and wait for the task execution to complete
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    // 6. Copy the result from the Device back to the Host and print it
    aclRet = aclrtMemcpy(hB, bSize, dB.get(), bSize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy D2H B failed. ERROR: %d\n", aclRet); return aclRet);

    // Expected result: X = A^{-1} * B = [[2, 4], [1.6667, 3.3333], [1.625, 3.25], [1.6, 3.2]]
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            LOG_PRINT("X[%d][%d] = %f\n", i, j, hB[i + j * ldb]);
        }
    }

    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasStrsmTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasStrsmTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

### aclblasCtrsm

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: not supported
- Atlas A2 training products / Atlas A2 inference products: not supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasCtrsm(aclblasHandle_t handle, aclblasSideMode_t side, aclblasFillMode_t uplo, aclblasOperation_t trans, aclblasDiagType_t diag, int m, int n, const aclblasComplex* alpha, const aclblasComplex* A, int lda, aclblasComplex* B, int ldb)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| side | Input | aclblasSideMode_t | `ACLBLAS_SIDE_LEFT` solves `op(A) * X = alpha * B`; `ACLBLAS_SIDE_RIGHT` solves `X * op(A) = alpha * B` |
| uplo | Input | aclblasFillMode_t | `ACLBLAS_UPPER` or `ACLBLAS_LOWER`, referencing only the specified triangular part |
| trans | Input | aclblasOperation_t | `ACLBLAS_OP_N`, `ACLBLAS_OP_T`, or `ACLBLAS_OP_C`, denoting no transposition, transposition, and conjugate transposition respectively |
| diag | Input | aclblasDiagType_t | `ACLBLAS_NON_UNIT` or `ACLBLAS_UNIT`; UNIT mode does not read the diagonal elements of A |
| m | Input | int | Number of rows of B, `m >= 0` |
| n | Input | int | Number of columns of B, `n >= 0` |
| alpha | Input | const aclblasComplex* | Host-side COMPLEX64 scalar; cannot be nullptr |
| A | Input | const aclblasComplex* | Device-side COMPLEX64 triangular matrix, column-major; cannot be nullptr when `alpha != 0` |
| lda | Input | int | Leading dimension of A (element count); `lda >= max(1,m)` for LEFT, and `lda >= max(1,n)` for RIGHT |
| B | Input/Output | aclblasComplex* | Device-side COMPLEX64 matrix, column-major; the output X overwrites B in place |
| ldb | Input | int | Leading dimension of B (element count), `ldb >= max(1,m)` |

#### Constraint Description

- `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` is returned when handle is nullptr
- `ACLBLAS_STATUS_INVALID_VALUE` is returned when side / uplo / trans / diag is invalid
- `ACLBLAS_STATUS_INVALID_VALUE` is returned when m or n is negative or alpha is nullptr
- After the preceding checks pass, `ACLBLAS_STATUS_SUCCESS` is returned directly when `m == 0` or `n == 0`, without checking lda / ldb / A / B
- `ACLBLAS_STATUS_INVALID_VALUE` is returned when the lda / ldb of non-empty matrices do not satisfy the constraints, when B is nullptr, or when alpha is non-zero and A is nullptr
- A is not referenced when `alpha == (0,0)`, with the valid `m * n` region of B zeroed
- The caller must ensure that the diagonal elements of A are non-zero when `alpha != (0,0)` and `diag == ACLBLAS_NON_UNIT`; this API performs no singularity detection
- The operator is executed asynchronously on the stream bound to the handle, and that stream needs to be synchronized before reading back the result
- Returning `ACLBLAS_STATUS_SUCCESS` only means the parameter checks, resource preparation, and task dispatch succeeded, and does not mean that B has completed the update; the caller must synchronize that stream before reading or reusing B. When the library workspace is insufficient and is automatically expanded, the stream bound to the handle is synchronized first; configuring a sufficient workspace in advance avoids this expansion synchronization
- The derived matrix byte size, workspace size, and row stride are computed in 64 bits; `ACLBLAS_STATUS_INVALID_VALUE` is returned for unrepresentable storage sizes or when exceeding the signed integer row stride range of the Matmul API, without launching the kernel

#### Invocation Example

The following complete example uses RAII to manage resources; the imaginary parts of the example matrices are zero, and the imaginary parts of the expected solution are also zero.
For the build method, see [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md); for the accuracy and performance verification, see the [Test Guide](../../test/trsm/ctrsm/README_en.md).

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

int aclblasCtrsmTest(AclContext& ctx)
{
    aclrtStream stream = ctx.Stream();

    // 1. Create the ops-blas handle
    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCreate failed. ERROR: %d\n", blasRet);
              return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasHandle_t>::type, decltype(&aclblasDestroy)> handlePtr(
        rawHandle, aclblasDestroy);

    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handlePtr.get()), stream);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSetStream failed. ERROR: %d\n", blasRet);
              return blasRet);

    // 2. Prepare Host data
    constexpr int m = 4;
    constexpr int n = 2;
    constexpr int lda = 4;
    constexpr int ldb = 4;
    constexpr size_t aSize = static_cast<size_t>(lda) * m * sizeof(aclblasComplex);
    constexpr size_t bSize = static_cast<size_t>(ldb) * n * sizeof(aclblasComplex);

    // Lower triangular matrix A (column-major):
    // [[2, 0, 0, 0],
    //  [1, 3, 0, 0],
    //  [0.5, 1.5, 4, 0],
    //  [0.25, 0.75, 2, 5]]
    aclblasComplex hA[lda * m] = {
        {2.0f, 0.0f}, {1.0f, 0.0f}, {0.5f, 0.0f}, {0.25f, 0.0f},
        {0.0f, 0.0f}, {3.0f, 0.0f}, {1.5f, 0.0f}, {0.75f, 0.0f},
        {0.0f, 0.0f}, {0.0f, 0.0f}, {4.0f, 0.0f}, {2.0f, 0.0f},
        {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {5.0f, 0.0f}
    };
    // Right-hand matrix B (column-major):
    // [[4, 8],
    //  [7, 14],
    //  [10, 20],
    //  [13, 26]]
    aclblasComplex hB[ldb * n] = {
        {4.0f, 0.0f}, {7.0f, 0.0f}, {10.0f, 0.0f}, {13.0f, 0.0f},
        {8.0f, 0.0f}, {14.0f, 0.0f}, {20.0f, 0.0f}, {26.0f, 0.0f}
    };
    aclblasComplex alpha{1.0f, 0.0f};

    // 3. Allocate Device memory and copy data
    void *rawA = nullptr;
    auto aclRet = aclrtMalloc(&rawA, aSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc A failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, void (*)(void*)> dA(rawA, [](void* p) { aclrtFree(p); });

    void *rawB = nullptr;
    aclRet = aclrtMalloc(&rawB, bSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc B failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, void (*)(void*)> dB(rawB, [](void* p) { aclrtFree(p); });

    aclRet = aclrtMemcpy(dA.get(), aSize, hA, aSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy H2D A failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(dB.get(), bSize, hB, bSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy H2D B failed. ERROR: %d\n", aclRet); return aclRet);

    // 4. Invoke aclblasCtrsm
    blasRet = aclblasCtrsm(
        static_cast<aclblasHandle_t>(handlePtr.get()), ACLBLAS_SIDE_LEFT, ACLBLAS_LOWER, ACLBLAS_OP_N,
        ACLBLAS_NON_UNIT, m, n, &alpha, static_cast<const aclblasComplex*>(dA.get()), lda,
        static_cast<aclblasComplex*>(dB.get()), ldb);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCtrsm failed. ERROR: %d\n", blasRet);
              return blasRet);

    // 5. Synchronize and wait for the task execution to complete
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    // 6. Copy the result from the Device back to the Host and print it
    aclRet = aclrtMemcpy(hB, bSize, dB.get(), bSize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy D2H B failed. ERROR: %d\n", aclRet); return aclRet);

    // Expected result: X = A^{-1} * B = [[2, 4], [1.6667, 3.3333], [1.625, 3.25], [1.6, 3.2]]
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            LOG_PRINT("X[%d][%d] = (%f, %f)\n", i, j, hB[i + j * ldb].real, hB[i + j * ldb].imag);
        }
    }

    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasCtrsmTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasCtrsmTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```
