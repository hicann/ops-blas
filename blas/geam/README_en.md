# Geam Operator

## Operator Overview

The Geam (General Matrix Add) operator performs matrix addition with scalar scaling, supporting optional Transpose or ConjTrans operations on input matrices A and B respectively. The mathematical definition is:

```txt
C[i, j] = alpha * op(A)[i, j] + beta * op(B)[i, j],  i ∈ [0, m), j ∈ [0, n)
```

`op(X)` is `X` (NoTrans), `X^T` (Trans), or `X^H` (ConjTrans, meaningful only for complex numbers and equivalent to Trans for floating-point numbers) depending on the transposition parameter. Matrices are stored in column-major order, and the physical address of `X[i, j]` is `X[i + j * ldX]`.

This operator provides two APIs, covering real-valued and complex matrix addition scenarios:

| API Name | Brief Description |
|--------|----------|
| aclblasSgeam | Single-precision floating-point GEAM (General Matrix Add) |
| aclblasCgeam | Single-precision complex GEAM (General Matrix Add) |

## Operator Execution APIs

### aclblasSgeam

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasSgeam(aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, const float* alpha, const float* A, int lda, const float* beta, const float* B, int ldb, float* C, int ldc)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| transa | Input | aclblasOperation_t | Transposition operation on matrix A: ACLBLAS_OP_N (no transposition), ACLBLAS_OP_T (transposition), ACLBLAS_OP_C (conjugate transposition, equivalent to transposition for FP32 real values), Host memory |
| transb | Input | aclblasOperation_t | Transposition operation on matrix B (same as transa), Host memory |
| m | Input | int | Number of rows of output matrix C (and op(A)), m >= 0, Host memory |
| n | Input | int | Number of columns of output matrix C (and op(B)), n >= 0, Host memory |
| alpha | Input | const float* (FP32) | Pointer to the scaling factor of A, pointing to a single scalar on the Host side; cannot be nullptr, Host memory |
| A | Input | const float* (FP32) | Input matrix A, stored in column-major order; cannot be nullptr when *alpha != 0, Device memory |
| lda | Input | int | Leading dimension of matrix A. lda >= max(1, m) when transa=N, and lda >= max(1, n) when transa=T/C, Host memory |
| beta | Input | const float* (FP32) | Pointer to the scaling factor of B, pointing to a single scalar on the Host side; cannot be nullptr, Host memory |
| B | Input | const float* (FP32) | Input matrix B, stored in column-major order; cannot be nullptr when *beta != 0, Device memory |
| ldb | Input | int | Leading dimension of matrix B. ldb >= max(1, m) when transb=N, and ldb >= max(1, n) when transb=T/C, Host memory |
| C | Output | float* (FP32) | Output matrix C, stored in column-major order; cannot be nullptr (including invocations with m == 0 or n == 0), Device memory |
| ldc | Input | int | Leading dimension of matrix C, ldc >= max(1, m), Host memory |

#### Constraint Description

- handle cannot be nullptr; otherwise, ACLBLAS_STATUS_HANDLE_IS_NULLPTR is returned
- transa / transb must be ACLBLAS_OP_N, ACLBLAS_OP_T, or ACLBLAS_OP_C; otherwise, ACLBLAS_STATUS_INVALID_ENUM is returned
- m >= 0 and n >= 0 are required; otherwise, ACLBLAS_STATUS_INVALID_VALUE is returned
- lda >= max(1, m) when transa = N; lda >= max(1, n) when transa = T/C
- ldb >= max(1, m) when transb = N; ldb >= max(1, n) when transb = T/C
- ldc >= max(1, m)
- alpha cannot be nullptr; otherwise, ACLBLAS_STATUS_INVALID_VALUE is returned
- beta cannot be nullptr; otherwise, ACLBLAS_STATUS_INVALID_VALUE is returned
- When *alpha == 0, A is not referenced and can be nullptr
- When *beta == 0, B is not referenced and can be nullptr
- When *alpha != 0, A cannot be nullptr
- When *beta != 0, B cannot be nullptr
- C cannot be nullptr (including zero-dimension invocations)
- In-place is supported: C == A requires transa == N and lda == ldc; C == B requires transb == N and ldb == ldc
- After all parameters, pointers, leading dimensions, and in-place constraints are validated, if m == 0 or n == 0, ACLBLAS_STATUS_SUCCESS is returned and the computation is not started

#### Invocation Example

The sample code is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

The following example demonstrates the NN mode (NoTrans/NoTrans), with m=4, n=3, alpha=1.0, and beta=0.5, computing C(4x3) = 1.0 \* A(4x3) + 0.5 \* B(4x3):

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

struct AclMemDeleter {
    void operator()(void* p) const { aclrtFree(p); }
};

struct BlasHandleDeleter {
    void operator()(aclblasHandle_t h) const { aclblasDestroy(h); }
};

int aclblasSgeamTest(AclContext& ctx)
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
    // C(4x3) = 1.0 * A(4x3) + 0.5 * B(4x3), NN mode
    int m = 4, n = 3;
    int lda = m, ldb = m, ldc = m;
    float alpha = 1.0f;
    float beta = 0.5f;

    // A (m=4, n=3, column-major): column 0=[1,2,3,4], column 1=[5,6,7,8], column 2=[9,10,11,12]
    std::vector<float> hA = {1.0f, 2.0f, 3.0f, 4.0f,
                              5.0f, 6.0f, 7.0f, 8.0f,
                              9.0f, 10.0f, 11.0f, 12.0f};
    // B (m=4, n=3, column-major): column 0=[2,4,6,8], column 1=[10,12,14,16], column 2=[18,20,22,24]
    std::vector<float> hB = {2.0f, 4.0f, 6.0f, 8.0f,
                              10.0f, 12.0f, 14.0f, 16.0f,
                              18.0f, 20.0f, 22.0f, 24.0f};

    size_t aBytes = hA.size() * sizeof(float);
    size_t bBytes = hB.size() * sizeof(float);
    size_t cBytes = static_cast<size_t>(ldc) * static_cast<size_t>(n) * sizeof(float);

    // 3. Allocate Device memory and copy data
    void* rawA = nullptr;
    auto aclRet = aclrtMalloc(&rawA, aBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for A failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<float, AclMemDeleter> aDevicePtr(static_cast<float*>(rawA));

    void* rawB = nullptr;
    aclRet = aclrtMalloc(&rawB, bBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for B failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<float, AclMemDeleter> bDevicePtr(static_cast<float*>(rawB));

    void* rawC = nullptr;
    aclRet = aclrtMalloc(&rawC, cBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for C failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<float, AclMemDeleter> cDevicePtr(static_cast<float*>(rawC));

    aclRet = aclrtMemcpy(aDevicePtr.get(), aBytes, hA.data(), aBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for A failed. ERROR: %d\n", aclRet); return aclRet);

    aclRet = aclrtMemcpy(bDevicePtr.get(), bBytes, hB.data(), bBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for B failed. ERROR: %d\n", aclRet); return aclRet);

    // 4. Invoke aclblasSgeam
    blasRet = aclblasSgeam(static_cast<aclblasHandle_t>(handlePtr.get()),
                            ACLBLAS_OP_N, ACLBLAS_OP_N, m, n,
                            &alpha, aDevicePtr.get(), lda,
                            &beta, bDevicePtr.get(), ldb,
                            static_cast<float*>(cDevicePtr.get()), ldc);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSgeam failed. ERROR: %d\n", blasRet);
              return blasRet);

    // 5. Synchronize and wait for the task execution to complete
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    // 6. Copy the result from the Device back to the Host and print it
    // Expected C = alpha*A + beta*B (column-major)
    //   column 0=[1+1, 2+2, 3+3, 4+4]=[2,4,6,8]
    //   column 1=[5+5, 6+6, 7+7, 8+8]=[10,12,14,16]
    //   column 2=[9+9, 10+10, 11+11, 12+12]=[18,20,22,24]
    std::vector<float> hC(static_cast<size_t>(ldc) * static_cast<size_t>(n), 0.0f);
    aclRet = aclrtMemcpy(hC.data(), cBytes, cDevicePtr.get(), cBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", aclRet); return aclRet);

    LOG_PRINT("result C (column-major):\n");
    for (int col = 0; col < n; col++) {
        for (int row = 0; row < m; row++) {
            LOG_PRINT("  C[%d][%d] = %f\n", row, col, hC[static_cast<size_t>(col) * ldc + row]);
        }
    }

    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasSgeamTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasSgeamTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

Expected output:

```text
result C (column-major):
  C[0][0] = 2.000000
  C[1][0] = 4.000000
  C[2][0] = 6.000000
  C[3][0] = 8.000000
  C[0][1] = 10.000000
  C[1][1] = 12.000000
  C[2][1] = 14.000000
  C[3][1] = 16.000000
  C[0][2] = 18.000000
  C[1][2] = 20.000000
  C[2][2] = 22.000000
  C[3][2] = 24.000000
```

### aclblasCgeam

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasCgeam(aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, const aclblasComplex* alpha, const aclblasComplex* A, int lda, const aclblasComplex* beta, const aclblasComplex* B, int ldb, aclblasComplex* C, int ldc)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| transa | Input | aclblasOperation_t | Transposition operation on matrix A: ACLBLAS_OP_N (no transposition), ACLBLAS_OP_T (transposition), ACLBLAS_OP_C (conjugate transposition), Host memory |
| transb | Input | aclblasOperation_t | Transposition operation on matrix B (same as transa), Host memory |
| m | Input | int | Number of rows of output matrix C (and op(A)), m >= 0, Host memory |
| n | Input | int | Number of columns of output matrix C (and op(B)), n >= 0, Host memory |
| alpha | Input | const aclblasComplex* | Pointer to the scaling factor of A, pointing to a single scalar on the Host side; cannot be nullptr, Host memory |
| A | Input | const aclblasComplex* | Input matrix A, stored in column-major order; cannot be nullptr when *alpha != 0, Device memory |
| lda | Input | int | Leading dimension of matrix A. lda >= max(1, m) when transa=N, and lda >= max(1, n) when transa=T/C, Host memory |
| beta | Input | const aclblasComplex* | Pointer to the scaling factor of B, pointing to a single scalar on the Host side; cannot be nullptr, Host memory |
| B | Input | const aclblasComplex* | Input matrix B, stored in column-major order; cannot be nullptr when *beta != 0, Device memory |
| ldb | Input | int | Leading dimension of matrix B. ldb >= max(1, m) when transb=N, and ldb >= max(1, n) when transb=T/C, Host memory |
| C | Output | aclblasComplex* | Output matrix C, stored in column-major order; cannot be nullptr when m > 0 and n > 0, Device memory |
| ldc | Input | int | Leading dimension of matrix C, ldc >= max(1, m), Host memory |

#### Constraint Description

- handle cannot be nullptr; otherwise, ACLBLAS_STATUS_HANDLE_IS_NULLPTR is returned
- transa / transb must be ACLBLAS_OP_N, ACLBLAS_OP_T, or ACLBLAS_OP_C; otherwise, ACLBLAS_STATUS_INVALID_ENUM is returned
- m >= 0 and n >= 0 are required; otherwise, ACLBLAS_STATUS_INVALID_VALUE is returned
- lda >= max(1, m) when transa = N; lda >= max(1, n) when transa = T/C
- ldb >= max(1, m) when transb = N; ldb >= max(1, n) when transb = T/C
- ldc >= max(1, m)
- alpha cannot be nullptr; otherwise, ACLBLAS_STATUS_INVALID_VALUE is returned
- beta cannot be nullptr; otherwise, ACLBLAS_STATUS_INVALID_VALUE is returned
- When *alpha == 0, A is not referenced and can be nullptr
- When *beta == 0, B is not referenced and can be nullptr
- When *alpha != 0, A cannot be nullptr
- When *beta != 0, B cannot be nullptr
- When m > 0 and n > 0, C cannot be nullptr
- In-place is supported: C == A requires transa == N and lda == ldc; C == B requires transb == N and ldb == ldc
- When m == 0 or n == 0 and both m and n are non-negative, the full parameter validation identical to that for normal dimensions is performed first (non-null handle, transa/transb enumeration, alpha/beta pointers and non-null criteria, lda/ldb/ldc, and in-place conditions). After all validations pass, ACLBLAS_STATUS_SUCCESS is returned, and no matrix is read or written; if any validation fails, the corresponding error code is still returned
- ACLBLAS_OP_C performs conjugate transposition on complex numbers, keeping the real part unchanged and negating the imaginary part

#### Invocation Example

The sample code is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

The following example demonstrates the NC mode (NoTrans/ConjTrans), with m=2, n=3, alpha=(1+1i), and beta=(0.5+0.5i), computing C(2x3) = (1+i) \* A(2x3) + (0.5+0.5i) \* B^H(2x3):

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

struct AclMemDeleter {
    void operator()(void* p) const { aclrtFree(p); }
};

struct BlasHandleDeleter {
    void operator()(aclblasHandle_t h) const { aclblasDestroy(h); }
};

int aclblasCgeamTest(AclContext& ctx)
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
    // C(2x3) = (1+i) * A(2x3) + (0.5+0.5i) * B^H(2x3), NC mode
    int m = 2, n = 3;
    int lda = m, ldb = n, ldc = m;  // ldb >= max(1, n=3) when transb=C
    aclblasComplex alpha = {1.0f, 1.0f};   // 1+i
    aclblasComplex beta  = {0.5f, 0.5f};   // 0.5+0.5i

    // A (m=2, n=3, column-major): column 0=[(1+i),(2+0i)], column 1=[(3+0i),(4+i)], column 2=[(0+2i),(1+1i)]
    std::vector<aclblasComplex> hA = {{{1.0f, 1.0f}, {2.0f, 0.0f},
                                         {3.0f, 0.0f}, {4.0f, 1.0f},
                                         {0.0f, 2.0f}, {1.0f, 1.0f}}};
    // B original (n=3, m=2, column-major). Before transposition, B has shape (3,2)
    //   column 0=[(1+0i),(0+1i),(1+1i)], column 1=[(2+0i),(0+0i),(1+0i)]
    // B^H conjugate-transposes B to (m=2, n=3)
    std::vector<aclblasComplex> hB = {{{1.0f, 0.0f}, {0.0f, 1.0f}, {1.0f, 1.0f},
                                         {2.0f, 0.0f}, {0.0f, 0.0f}, {1.0f, 0.0f}}};

    size_t aBytes = hA.size() * sizeof(aclblasComplex);
    size_t bBytes = hB.size() * sizeof(aclblasComplex);
    size_t cBytes = static_cast<size_t>(ldc) * static_cast<size_t>(n) * sizeof(aclblasComplex);

    // 3. Allocate Device memory and copy data
    aclblasComplex* rawA = nullptr;
    auto aclRet = aclrtMalloc(reinterpret_cast<void**>(&rawA), aBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for A failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<aclblasComplex, AclMemDeleter> aDevicePtr(rawA);

    aclblasComplex* rawB = nullptr;
    aclRet = aclrtMalloc(reinterpret_cast<void**>(&rawB), bBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for B failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<aclblasComplex, AclMemDeleter> bDevicePtr(rawB);

    aclblasComplex* rawC = nullptr;
    aclRet = aclrtMalloc(reinterpret_cast<void**>(&rawC), cBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for C failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<aclblasComplex, AclMemDeleter> cDevicePtr(rawC);

    aclRet = aclrtMemcpy(aDevicePtr.get(), aBytes, hA.data(), aBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for A failed. ERROR: %d\n", aclRet); return aclRet);

    aclRet = aclrtMemcpy(bDevicePtr.get(), bBytes, hB.data(), bBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for B failed. ERROR: %d\n", aclRet); return aclRet);

    // 4. Invoke aclblasCgeam
    blasRet = aclblasCgeam(static_cast<aclblasHandle_t>(handlePtr.get()),
                            ACLBLAS_OP_N, ACLBLAS_OP_C, m, n,
                            &alpha, aDevicePtr.get(), lda,
                            &beta, bDevicePtr.get(), ldb,
                            cDevicePtr.get(), ldc);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCgeam failed. ERROR: %d\n", blasRet);
              return blasRet);

    // 5. Synchronize and wait for the task execution to complete
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    // 6. Copy the result from the Device back to the Host and print it
    std::vector<aclblasComplex> hC(static_cast<size_t>(ldc) * static_cast<size_t>(n), {0.0f, 0.0f});
    aclRet = aclrtMemcpy(hC.data(), cBytes, cDevicePtr.get(), cBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", aclRet); return aclRet);

    LOG_PRINT("result C (column-major):\n");
    for (int col = 0; col < n; col++) {
        for (int row = 0; row < m; row++) {
            const auto& val = hC[static_cast<size_t>(col) * ldc + row];
            LOG_PRINT("  C[%d][%d] = %f + %fi\n", row, col, val.real, val.imag);
        }
    }

    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasCgeamTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasCgeamTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

Expected output:

```text
result C (column-major):
  C[0][0] = 0.500000 + 2.500000i
  C[1][0] = 3.000000 + 3.000000i
  C[0][1] = 3.500000 + 2.500000i
  C[1][1] = 3.000000 + 5.000000i
  C[0][2] = -1.000000 + 2.000000i
  C[1][2] = 0.500000 + 2.500000i
```

## Supported Data Types

| API | Data Type | Description |
|------|----------|------|
| `aclblasSgeam` | `float` (FP32) | Single-precision real values |
| `aclblasCgeam` | `aclblasComplex` | Single-precision complex numbers (each of the real and imaginary parts is float) |

## Return Values / Error Codes

| Return Value | Meaning |
|--------|------|
| `ACLBLAS_STATUS_SUCCESS` | Execution succeeds |
| `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` | handle is a null pointer |
| `ACLBLAS_STATUS_INVALID_VALUE` | Invalid dimensions (m < 0, n < 0), leading dimensions do not satisfy constraints, or required pointers are null (alpha, beta, C, or A/B is nullptr when the corresponding scalar is non-zero) |
| `ACLBLAS_STATUS_INVALID_ENUM` | transa / transb values are not within the N/T/C range |
| `ACLBLAS_STATUS_INTERNAL_ERROR` | Internal error (such as a failure to obtain the number of cores) |

## Accuracy Standard

| Data Type | rtol | atol | required_matched_ratio | max_abs_error_limit |
|----------|------|------|----------------------|-------------------|
| `float` (FP32) | 2^-10 (≈ 9.77e-4) | 2^-16 (≈ 1.53e-5) | 0.99 | 1e-2 or 32×ULP |
| `aclblasComplex` | The real part / imaginary part are verified separately according to the float standard | Same as above | Same as above | Same as above |

## Supported Chips

| Chip | Architecture | Support Status |
|------|------|----------|
| Ascend 950PR | arch35 (DAV_3510) | Supported |
| Ascend 950DT | arch35 (DAV_3510) | Supported |
| Atlas A3 | — | Not supported |
| Atlas A2 | — | Not supported |
