# GemvBatched Operator

## Operator Overview

GemvBatched (batched matrix-vector multiplication) performs matrix-vector multiplication separately on a batch of matrices.

Mathematical expression:

```text
y[i] = alpha * op(A[i]) * x[i] + beta * y[i]
```

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasSgemvBatched | Single-precision batched matrix-vector multiplication |
| aclblasHSHgemvBatched | FP16 input/output batched matrix-vector multiplication |
| aclblasHSSgemvBatched | FP16 input/FP32 output batched matrix-vector multiplication |
| aclblasTSTgemvBatched | BF16 input/output batched matrix-vector multiplication |
| aclblasTSSgemvBatched | BF16 input/FP32 output batched matrix-vector multiplication |
| aclblasCgemvBatched | Complex batched matrix-vector multiplication |

## Operator Execution APIs

### aclblasSgemvBatched

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasSgemvBatched(aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const float *alpha, const float *const Aarray[], int lda, const float *const xarray[], int incx, const float *beta, float *const yarray[], int incy, int batchCount)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, Host memory |
| trans | Input | aclblasOperation_t | Operation type on the matrix: ACLBLAS_OP_N / ACLBLAS_OP_T (Atlas A2/A3 also supports ACLBLAS_OP_C, which is equivalent to ACLBLAS_OP_T for real-valued scenarios), Host memory |
| m | Input | int | Number of rows of matrix A, Host memory |
| n | Input | int | Number of columns of matrix A, Host memory |
| alpha | Input | const float* (FP32) | Scalar multiplier, Host memory |
| Aarray | Input | const float *const[] | Device-side pointer array, each element `Aarray[i]` pointing to the i-th input matrix (FP32, column-major, m×n), Device memory |
| lda | Input | int | Leading dimension of matrix A, Host memory |
| xarray | Input | const float *const[] | Device-side pointer array, each element `xarray[i]` pointing to the i-th input vector (FP32), Device memory |
| incx | Input | int | Element stride of vector x, Host memory |
| beta | Input | const float* (FP32) | Scalar multiplier, Host memory |
| yarray | Input/Output | float *const[] | Device-side pointer array, each element `yarray[i]` pointing to the i-th output vector (FP32), Device memory |
| incy | Input | int | Element stride of vector y, Host memory |
| batchCount | Input | int | Batch size, Host memory |

#### Constraint Description

- m >= 1, n >= 1, batchCount >= 1 (Atlas A2/A3 supports m >= 0, n >= 0, batchCount >= 0, with a quick return of `ACLBLAS_STATUS_SUCCESS` when any dimension is 0)
- lda >= max(1, m)
- incx != 0 and incy != 0 (and not `INT_MIN`)
- trans must be ACLBLAS_OP_N or ACLBLAS_OP_T (Atlas A2/A3 also supports ACLBLAS_OP_C, which is equivalent to ACLBLAS_OP_T for real-valued scenarios)
- Shape span limits (issue #860, consistent with the span rejection rule of cgemv_batched; `ACLBLAS_STATUS_INVALID_VALUE` is returned when exceeded, and the kernel is not dispatched):
  - The element span of matrix A `(n-1)*lda + m` must not exceed INT32_MAX;
  - The span of x `1 + (dotDim-1)*|incx|` and the span of y `1 + (outDim-1)*|incy|` must not exceed INT32_MAX, where dotDim = N?n:m and outDim = N?m:n (including negative stride combinations);
  - The total output count `batchCount * outDim` must not exceed INT32_MAX (the kernel-side carrying domain is uint32).

#### Invocation Example

The sample code is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

```cpp
#include <cstdio>
#include <functional>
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

int aclblasSgemvBatchedTest(AclContext& ctx)
{
    aclError aclRet;
    aclrtStream stream = ctx.Stream();

    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCreate failed. ERROR: %d\n", blasRet);
              return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasHandle_t>::type, BlasHandleDeleter> handlePtr(rawHandle);

    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handlePtr.get()), stream);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSetStream failed. ERROR: %d\n", blasRet);
              return blasRet);

    constexpr int m = 2;
    constexpr int n = 2;
    constexpr int lda = m;
    constexpr int incx = 1;
    constexpr int incy = 1;
    constexpr int batchCount = 2;
    constexpr size_t matBytes = (size_t)lda * n * sizeof(float);
    constexpr size_t xBytes = (size_t)n * sizeof(float);
    constexpr size_t yBytes = (size_t)m * sizeof(float);

    float alpha = 1.0f, beta = 0.0f;
    std::vector<float> hA = {1.0f, 3.0f, 2.0f, 4.0f, 5.0f, 7.0f, 6.0f, 8.0f};
    std::vector<float> hX = {1.0f, 1.0f, 1.0f, 1.0f};
    std::vector<float> hY(batchCount * m, 0.0f);

    std::vector<void*> dABufs(batchCount, nullptr), dXBufs(batchCount, nullptr), dYBufs(batchCount, nullptr);
    auto cleanupBufs = [&]() {
        for (int i = 0; i < batchCount; i++) {
            if (dABufs[i]) aclrtFree(dABufs[i]);
            if (dXBufs[i]) aclrtFree(dXBufs[i]);
            if (dYBufs[i]) aclrtFree(dYBufs[i]);
        }
    };
    struct BufGuard {
        std::function<void()> cleanup;
        ~BufGuard() { cleanup(); }
    };
    BufGuard guard{cleanupBufs};

    std::vector<float*> hAPtrs(batchCount), hXPtrs(batchCount);
    std::vector<float*> hYPtrs(batchCount);

    for (int b = 0; b < batchCount; b++) {
        aclRet = aclrtMalloc(&dABufs[b], matBytes, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for A[%d] failed. ERROR: %d\n", b, aclRet); return aclRet);
        aclRet = aclrtMemcpy(dABufs[b], matBytes, hA.data() + b * lda * n, matBytes, ACL_MEMCPY_HOST_TO_DEVICE);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for A[%d] failed. ERROR: %d\n", b, aclRet); return aclRet);
        aclRet = aclrtMalloc(&dXBufs[b], xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for X[%d] failed. ERROR: %d\n", b, aclRet); return aclRet);
        aclRet = aclrtMemcpy(dXBufs[b], xBytes, hX.data() + b * n, xBytes, ACL_MEMCPY_HOST_TO_DEVICE);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for X[%d] failed. ERROR: %d\n", b, aclRet); return aclRet);
        aclRet = aclrtMalloc(&dYBufs[b], yBytes, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for Y[%d] failed. ERROR: %d\n", b, aclRet); return aclRet);
        aclRet = aclrtMemcpy(dYBufs[b], yBytes, hY.data() + b * m, yBytes, ACL_MEMCPY_HOST_TO_DEVICE);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for Y[%d] failed. ERROR: %d\n", b, aclRet); return aclRet);
        hAPtrs[b] = (float*)dABufs[b];
        hXPtrs[b] = (float*)dXBufs[b];
        hYPtrs[b] = (float*)dYBufs[b];
    }

    const size_t ptrArrBytesA = batchCount * sizeof(float*);
    const size_t ptrArrBytesY = batchCount * sizeof(float*);
    void *rawDAPtrArr = nullptr, *rawDXPtrArr = nullptr, *rawDYPtrArr = nullptr;
    aclRet = aclrtMalloc(&rawDAPtrArr, ptrArrBytesA, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for dAPtrArr failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dAPtrArrPtr(rawDAPtrArr, aclrtFree);
    aclRet = aclrtMalloc(&rawDXPtrArr, ptrArrBytesA, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for dXPtrArr failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dXPtrArrPtr(rawDXPtrArr, aclrtFree);
    aclRet = aclrtMalloc(&rawDYPtrArr, ptrArrBytesY, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for dYPtrArr failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dYPtrArrPtr(rawDYPtrArr, aclrtFree);
    aclRet = aclrtMemcpy(dAPtrArrPtr.get(), ptrArrBytesA, hAPtrs.data(), ptrArrBytesA, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for dAPtrArr failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(dXPtrArrPtr.get(), ptrArrBytesA, hXPtrs.data(), ptrArrBytesA, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for dXPtrArr failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(dYPtrArrPtr.get(), ptrArrBytesY, hYPtrs.data(), ptrArrBytesY, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for dYPtrArr failed. ERROR: %d\n", aclRet); return aclRet);

    blasRet = aclblasSgemvBatched(
        static_cast<aclblasHandle_t>(handlePtr.get()), ACLBLAS_OP_N, m, n, &alpha,
        (const float* const*)dAPtrArrPtr.get(), lda,
        (const float* const*)dXPtrArrPtr.get(), incx,
        &beta,
        (float* const*)dYPtrArrPtr.get(), incy,
        batchCount);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSgemvBatched failed. ERROR: %d\n", blasRet);
              return blasRet);

    aclError aclRet2 = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet2 == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet2); return aclRet2);

    for (int b = 0; b < batchCount; b++) {
        aclRet = aclrtMemcpy(hY.data() + b * m, yBytes, dYBufs[b], yBytes, ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for Y[%d] failed. ERROR: %d\n", b, aclRet); return aclRet);
    }

    for (int b = 0; b < batchCount; b++)
        for (int i = 0; i < m; i++)
            LOG_PRINT("batch %d, hY[%d] = %f\n", b, i, hY[b * m + i]);

    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasSgemvBatchedTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasSgemvBatchedTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

### aclblasHSHgemvBatched

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasHSHgemvBatched(aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const float *alpha, const uint16_t *const Aarray[], int lda, const uint16_t *const xarray[], int incx, const float *beta, uint16_t *const yarray[], int incy, int batchCount)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, Host memory |
| trans | Input | aclblasOperation_t | Operation type on the matrix: ACLBLAS_OP_N / ACLBLAS_OP_T (Atlas A2/A3 also supports ACLBLAS_OP_C, which is equivalent to ACLBLAS_OP_T for real-valued scenarios), Host memory |
| m | Input | int | Number of rows of matrix A, Host memory |
| n | Input | int | Number of columns of matrix A, Host memory |
| alpha | Input | const float* (FP32) | Scalar multiplier, Host memory |
| Aarray | Input | const uint16_t *const[] | Device-side pointer array, each element `Aarray[i]` pointing to the i-th input matrix (FP16), Device memory |
| lda | Input | int | Leading dimension of matrix A, Host memory |
| xarray | Input | const uint16_t *const[] | Device-side pointer array, each element `xarray[i]` pointing to the i-th input vector (FP16), Device memory |
| incx | Input | int | Element stride of vector x, Host memory |
| beta | Input | const float* (FP32) | Scalar multiplier, Host memory |
| yarray | Input/Output | uint16_t *const[] | Device-side pointer array, each element `yarray[i]` pointing to the i-th output vector (FP16), Device memory |
| incy | Input | int | Element stride of vector y, Host memory |
| batchCount | Input | int | Batch size, Host memory |

#### Constraint Description

- m >= 1, n >= 1, batchCount >= 1 (Atlas A2/A3 supports m >= 0, n >= 0, batchCount >= 0, with a quick return of `ACLBLAS_STATUS_SUCCESS` when any dimension is 0)
- lda >= max(1, m)
- incx != 0 and incy != 0 (and not `INT_MIN`)
- trans must be ACLBLAS_OP_N or ACLBLAS_OP_T (Atlas A2/A3 also supports ACLBLAS_OP_C, which is equivalent to ACLBLAS_OP_T for real-valued scenarios)
- Shape span limits (issue #860, consistent with the span rejection rule of cgemv_batched; `ACLBLAS_STATUS_INVALID_VALUE` is returned when exceeded, and the kernel is not dispatched):
  - The element span of matrix A `(n-1)*lda + m` must not exceed INT32_MAX;
  - The span of x `1 + (dotDim-1)*|incx|` and the span of y `1 + (outDim-1)*|incy|` must not exceed INT32_MAX, where dotDim = N?n:m and outDim = N?m:n (including negative stride combinations);
  - The total output count `batchCount * outDim` must not exceed INT32_MAX (the kernel-side carrying domain is uint32).

#### Invocation Example

The sample code is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

```cpp
#include <cstdio>
#include <cstring>
#include <functional>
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

static float fp16_to_float(uint16_t h)
{
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t bits;
    if (exp == 0) {
        bits = sign;
    } else if (exp == 0x1F) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}


struct BlasHandleDeleter {
    void operator()(aclblasHandle_t h) const { aclblasDestroy(h); }
};

int aclblasHSHgemvBatchedTest(AclContext& ctx)
{
    aclError aclRet;
    aclrtStream stream = ctx.Stream();

    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCreate failed. ERROR: %d\n", blasRet);
              return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasHandle_t>::type, BlasHandleDeleter> handlePtr(rawHandle);

    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handlePtr.get()), stream);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSetStream failed. ERROR: %d\n", blasRet);
              return blasRet);

    constexpr int m = 2;
    constexpr int n = 2;
    constexpr int lda = m;
    constexpr int incx = 1;
    constexpr int incy = 1;
    constexpr int batchCount = 2;
    constexpr size_t matBytes = (size_t)lda * n * sizeof(uint16_t);
    constexpr size_t xBytes = (size_t)n * sizeof(uint16_t);
    constexpr size_t yBytes = (size_t)m * sizeof(uint16_t);

    float alpha = 1.0f, beta = 0.0f;
    std::vector<uint16_t> hA = {0x3C00, 0x4000, 0x3E00, 0x4200,
                                0x4500, 0x4700, 0x4600, 0x4800};
    std::vector<uint16_t> hX = {0x3C00, 0x3C00, 0x3C00, 0x3C00};
    std::vector<uint16_t> hY(batchCount * m, 0);

    std::vector<void*> dABufs(batchCount, nullptr), dXBufs(batchCount, nullptr), dYBufs(batchCount, nullptr);
    auto cleanupBufs = [&]() {
        for (int i = 0; i < batchCount; i++) {
            if (dABufs[i]) aclrtFree(dABufs[i]);
            if (dXBufs[i]) aclrtFree(dXBufs[i]);
            if (dYBufs[i]) aclrtFree(dYBufs[i]);
        }
    };
    struct BufGuard {
        std::function<void()> cleanup;
        ~BufGuard() { cleanup(); }
    };
    BufGuard guard{cleanupBufs};

    std::vector<uint16_t*> hAPtrs(batchCount), hXPtrs(batchCount);
    std::vector<uint16_t*> hYPtrs(batchCount);

    for (int b = 0; b < batchCount; b++) {
        aclRet = aclrtMalloc(&dABufs[b], matBytes, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for A[%d] failed. ERROR: %d\n", b, aclRet); return aclRet);
        aclRet = aclrtMemcpy(dABufs[b], matBytes, hA.data() + b * lda * n, matBytes, ACL_MEMCPY_HOST_TO_DEVICE);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for A[%d] failed. ERROR: %d\n", b, aclRet); return aclRet);
        aclRet = aclrtMalloc(&dXBufs[b], xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for X[%d] failed. ERROR: %d\n", b, aclRet); return aclRet);
        aclRet = aclrtMemcpy(dXBufs[b], xBytes, hX.data() + b * n, xBytes, ACL_MEMCPY_HOST_TO_DEVICE);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for X[%d] failed. ERROR: %d\n", b, aclRet); return aclRet);
        aclRet = aclrtMalloc(&dYBufs[b], yBytes, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for Y[%d] failed. ERROR: %d\n", b, aclRet); return aclRet);
        aclRet = aclrtMemcpy(dYBufs[b], yBytes, hY.data() + b * m, yBytes, ACL_MEMCPY_HOST_TO_DEVICE);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for Y[%d] failed. ERROR: %d\n", b, aclRet); return aclRet);
        hAPtrs[b] = (uint16_t*)dABufs[b];
        hXPtrs[b] = (uint16_t*)dXBufs[b];
        hYPtrs[b] = (uint16_t*)dYBufs[b];
    }

    const size_t ptrArrBytesA = batchCount * sizeof(uint16_t*);
    const size_t ptrArrBytesY = batchCount * sizeof(uint16_t*);
    void *rawDAPtrArr = nullptr, *rawDXPtrArr = nullptr, *rawDYPtrArr = nullptr;
    aclRet = aclrtMalloc(&rawDAPtrArr, ptrArrBytesA, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for dAPtrArr failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dAPtrArrPtr(rawDAPtrArr, aclrtFree);
    aclRet = aclrtMalloc(&rawDXPtrArr, ptrArrBytesA, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for dXPtrArr failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dXPtrArrPtr(rawDXPtrArr, aclrtFree);
    aclRet = aclrtMalloc(&rawDYPtrArr, ptrArrBytesY, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for dYPtrArr failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dYPtrArrPtr(rawDYPtrArr, aclrtFree);
    aclRet = aclrtMemcpy(dAPtrArrPtr.get(), ptrArrBytesA, hAPtrs.data(), ptrArrBytesA, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for dAPtrArr failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(dXPtrArrPtr.get(), ptrArrBytesA, hXPtrs.data(), ptrArrBytesA, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for dXPtrArr failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(dYPtrArrPtr.get(), ptrArrBytesY, hYPtrs.data(), ptrArrBytesY, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for dYPtrArr failed. ERROR: %d\n", aclRet); return aclRet);

    blasRet = aclblasHSHgemvBatched(
        static_cast<aclblasHandle_t>(handlePtr.get()), ACLBLAS_OP_N, m, n, &alpha,
        (const uint16_t* const*)dAPtrArrPtr.get(), lda,
        (const uint16_t* const*)dXPtrArrPtr.get(), incx,
        &beta,
        (uint16_t* const*)dYPtrArrPtr.get(), incy,
        batchCount);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasHSHgemvBatched failed. ERROR: %d\n", blasRet);
              return blasRet);

    aclError aclRet2 = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet2 == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet2); return aclRet2);

    for (int b = 0; b < batchCount; b++) {
        aclRet = aclrtMemcpy(hY.data() + b * m, yBytes, dYBufs[b], yBytes, ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for Y[%d] failed. ERROR: %d\n", b, aclRet); return aclRet);
    }

    for (int b = 0; b < batchCount; b++)
        for (int i = 0; i < m; i++)
            LOG_PRINT("batch %d, hY[%d] = %f\n", b, i, fp16_to_float(hY[b * m + i]));

    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasHSHgemvBatchedTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasHSHgemvBatchedTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

### aclblasHSSgemvBatched

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasHSSgemvBatched(aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const float *alpha, const uint16_t *const Aarray[], int lda, const uint16_t *const xarray[], int incx, const float *beta, float *const yarray[], int incy, int batchCount)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, Host memory |
| trans | Input | aclblasOperation_t | Operation type on the matrix: ACLBLAS_OP_N / ACLBLAS_OP_T (Atlas A2/A3 also supports ACLBLAS_OP_C, which is equivalent to ACLBLAS_OP_T for real-valued scenarios), Host memory |
| m | Input | int | Number of rows of matrix A, Host memory |
| n | Input | int | Number of columns of matrix A, Host memory |
| alpha | Input | const float* (FP32) | Scalar multiplier, Host memory |
| Aarray | Input | const uint16_t *const[] | Device-side pointer array, each element `Aarray[i]` pointing to the i-th input matrix (FP16), Device memory |
| lda | Input | int | Leading dimension of matrix A, Host memory |
| xarray | Input | const uint16_t *const[] | Device-side pointer array, each element `xarray[i]` pointing to the i-th input vector (FP16), Device memory |
| incx | Input | int | Element stride of vector x, Host memory |
| beta | Input | const float* (FP32) | Scalar multiplier, Host memory |
| yarray | Input/Output | float *const[] | Device-side pointer array, each element `yarray[i]` pointing to the i-th output vector (FP32), Device memory |
| incy | Input | int | Element stride of vector y, Host memory |
| batchCount | Input | int | Batch size, Host memory |

#### Constraint Description

- m >= 1, n >= 1, batchCount >= 1 (Atlas A2/A3 supports m >= 0, n >= 0, batchCount >= 0, with a quick return of `ACLBLAS_STATUS_SUCCESS` when any dimension is 0)
- lda >= max(1, m)
- incx != 0 and incy != 0 (and not `INT_MIN`)
- trans must be ACLBLAS_OP_N or ACLBLAS_OP_T (Atlas A2/A3 also supports ACLBLAS_OP_C, which is equivalent to ACLBLAS_OP_T for real-valued scenarios)
- Shape span limits (issue #860, consistent with the span rejection rule of cgemv_batched; `ACLBLAS_STATUS_INVALID_VALUE` is returned when exceeded, and the kernel is not dispatched):
  - The element span of matrix A `(n-1)*lda + m` must not exceed INT32_MAX;
  - The span of x `1 + (dotDim-1)*|incx|` and the span of y `1 + (outDim-1)*|incy|` must not exceed INT32_MAX, where dotDim = N?n:m and outDim = N?m:n (including negative stride combinations);
  - The total output count `batchCount * outDim` must not exceed INT32_MAX (the kernel-side carrying domain is uint32).

#### Invocation Example

The sample code is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

```cpp
#include <cstdio>
#include <functional>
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

int aclblasHSSgemvBatchedTest(AclContext& ctx)
{
    aclError aclRet;
    aclrtStream stream = ctx.Stream();

    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCreate failed. ERROR: %d\n", blasRet);
              return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasHandle_t>::type, BlasHandleDeleter> handlePtr(rawHandle);

    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handlePtr.get()), stream);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSetStream failed. ERROR: %d\n", blasRet);
              return blasRet);

    constexpr int m = 2;
    constexpr int n = 2;
    constexpr int lda = m;
    constexpr int incx = 1;
    constexpr int incy = 1;
    constexpr int batchCount = 2;
    constexpr size_t matBytes = (size_t)lda * n * sizeof(uint16_t);
    constexpr size_t xBytes = (size_t)n * sizeof(uint16_t);
    constexpr size_t yBytes = (size_t)m * sizeof(float);

    float alpha = 1.0f, beta = 0.0f;
    std::vector<uint16_t> hA = {0x3C00, 0x4000, 0x3E00, 0x4200,
                                0x4500, 0x4700, 0x4600, 0x4800};
    std::vector<uint16_t> hX = {0x3C00, 0x3C00, 0x3C00, 0x3C00};
    std::vector<float> hY(batchCount * m, 0.0f);

    std::vector<void*> dABufs(batchCount, nullptr), dXBufs(batchCount, nullptr), dYBufs(batchCount, nullptr);
    auto cleanupBufs = [&]() {
        for (int i = 0; i < batchCount; i++) {
            if (dABufs[i]) aclrtFree(dABufs[i]);
            if (dXBufs[i]) aclrtFree(dXBufs[i]);
            if (dYBufs[i]) aclrtFree(dYBufs[i]);
        }
    };
    struct BufGuard {
        std::function<void()> cleanup;
        ~BufGuard() { cleanup(); }
    };
    BufGuard guard{cleanupBufs};

    std::vector<uint16_t*> hAPtrs(batchCount), hXPtrs(batchCount);
    std::vector<float*> hYPtrs(batchCount);

    for (int b = 0; b < batchCount; b++) {
        aclRet = aclrtMalloc(&dABufs[b], matBytes, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for A[%d] failed. ERROR: %d\n", b, aclRet); return aclRet);
        aclRet = aclrtMemcpy(dABufs[b], matBytes, hA.data() + b * lda * n, matBytes, ACL_MEMCPY_HOST_TO_DEVICE);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for A[%d] failed. ERROR: %d\n", b, aclRet); return aclRet);
        aclRet = aclrtMalloc(&dXBufs[b], xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for X[%d] failed. ERROR: %d\n", b, aclRet); return aclRet);
        aclRet = aclrtMemcpy(dXBufs[b], xBytes, hX.data() + b * n, xBytes, ACL_MEMCPY_HOST_TO_DEVICE);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for X[%d] failed. ERROR: %d\n", b, aclRet); return aclRet);
        aclRet = aclrtMalloc(&dYBufs[b], yBytes, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for Y[%d] failed. ERROR: %d\n", b, aclRet); return aclRet);
        aclRet = aclrtMemcpy(dYBufs[b], yBytes, hY.data() + b * m, yBytes, ACL_MEMCPY_HOST_TO_DEVICE);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for Y[%d] failed. ERROR: %d\n", b, aclRet); return aclRet);
        hAPtrs[b] = (uint16_t*)dABufs[b];
        hXPtrs[b] = (uint16_t*)dXBufs[b];
        hYPtrs[b] = (float*)dYBufs[b];
    }

    const size_t ptrArrBytesA = batchCount * sizeof(uint16_t*);
    const size_t ptrArrBytesY = batchCount * sizeof(float*);
    void *rawDAPtrArr = nullptr, *rawDXPtrArr = nullptr, *rawDYPtrArr = nullptr;
    aclRet = aclrtMalloc(&rawDAPtrArr, ptrArrBytesA, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for dAPtrArr failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dAPtrArrPtr(rawDAPtrArr, aclrtFree);
    aclRet = aclrtMalloc(&rawDXPtrArr, ptrArrBytesA, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for dXPtrArr failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dXPtrArrPtr(rawDXPtrArr, aclrtFree);
    aclRet = aclrtMalloc(&rawDYPtrArr, ptrArrBytesY, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for dYPtrArr failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dYPtrArrPtr(rawDYPtrArr, aclrtFree);
    aclRet = aclrtMemcpy(dAPtrArrPtr.get(), ptrArrBytesA, hAPtrs.data(), ptrArrBytesA, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for dAPtrArr failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(dXPtrArrPtr.get(), ptrArrBytesA, hXPtrs.data(), ptrArrBytesA, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for dXPtrArr failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(dYPtrArrPtr.get(), ptrArrBytesY, hYPtrs.data(), ptrArrBytesY, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for dYPtrArr failed. ERROR: %d\n", aclRet); return aclRet);

    blasRet = aclblasHSSgemvBatched(
        static_cast<aclblasHandle_t>(handlePtr.get()), ACLBLAS_OP_N, m, n, &alpha,
        (const uint16_t* const*)dAPtrArrPtr.get(), lda,
        (const uint16_t* const*)dXPtrArrPtr.get(), incx,
        &beta,
        (float* const*)dYPtrArrPtr.get(), incy,
        batchCount);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasHSSgemvBatched failed. ERROR: %d\n", blasRet);
              return blasRet);

    aclError aclRet2 = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet2 == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet2); return aclRet2);

    for (int b = 0; b < batchCount; b++) {
        aclRet = aclrtMemcpy(hY.data() + b * m, yBytes, dYBufs[b], yBytes, ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for Y[%d] failed. ERROR: %d\n", b, aclRet); return aclRet);
    }

    for (int b = 0; b < batchCount; b++)
        for (int i = 0; i < m; i++)
            LOG_PRINT("batch %d, hY[%d] = %f\n", b, i, hY[b * m + i]);

    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasHSSgemvBatchedTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasHSSgemvBatchedTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

### aclblasCgemvBatched

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasCgemvBatched(aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const aclblasComplex* alpha, const aclblasComplex* const Aarray[], int lda, const aclblasComplex* const xarray[], int incx, const aclblasComplex* beta, aclblasComplex* const yarray[], int incy, int batchCount)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, Host memory |
| trans | Input | aclblasOperation_t | Operation type on the matrix: ACLBLAS_OP_N / ACLBLAS_OP_T / ACLBLAS_OP_C, Host memory |
| m | Input | int | Number of rows of matrix A, Host memory |
| n | Input | int | Number of columns of matrix A, Host memory |
| alpha | Input | const aclblasComplex* | Complex scalar multiplier, Host memory |
| Aarray | Input | const aclblasComplex *const[] | Device-side pointer array, each element `Aarray[i]` pointing to the i-th input matrix (complex, column-major, m×n), Device memory |
| lda | Input | int | Leading dimension of matrix A, Host memory |
| xarray | Input | const aclblasComplex *const[] | Device-side pointer array, each element `xarray[i]` pointing to the i-th input vector (complex), Device memory |
| incx | Input | int | Element stride of vector x, Host memory |
| beta | Input | const aclblasComplex* | Complex scalar multiplier, Host memory |
| yarray | Input/Output | aclblasComplex *const[] | Device-side pointer array, each element `yarray[i]` pointing to the i-th output vector (complex), Device memory |
| incy | Input | int | Element stride of vector y, Host memory |
| batchCount | Input | int | Batch size, Host memory |

#### Constraint Description

- m >= 1, n >= 1, batchCount >= 1
- lda >= max(1, m)
- incx != 0 and incy != 0
- trans must be ACLBLAS_OP_N, ACLBLAS_OP_T, or ACLBLAS_OP_C
- Shape span upper limits (issue #848, aligned with the explicit rejection rule of cher): `ACLBLAS_STATUS_INVALID_VALUE` is returned when any of the following is exceeded (the kernel is not entered):
  - The per-batch element span of A `(n-1)*lda + m` (complex elements are addressed in the kernel as 2×float, with a span upper limit of INT32_MAX/2 elements, that is, about 1.07e9)
  - The span of x `1 + (dotDim-1)*|incx|` and the span of y `1 + (outDim-1)*|incy|` (dotDim = N?n:m and outDim = N?m:n, with the same upper limit as above)
  - The total output `batchCount * outDim` has an upper limit of INT32_MAX (cross-core splitting on the kernel side uses uint32 arithmetic)

#### Invocation Example

The sample code is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

```cpp
#include <cstdio>
#include <functional>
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

int aclblasCgemvBatchedTest(AclContext& ctx)
{
    aclError aclRet;
    aclrtStream stream = ctx.Stream();

    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCreate failed. ERROR: %d\n", blasRet);
              return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasHandle_t>::type, BlasHandleDeleter> handlePtr(rawHandle);

    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handlePtr.get()), stream);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSetStream failed. ERROR: %d\n", blasRet);
              return blasRet);

    constexpr int m = 2;
    constexpr int n = 2;
    constexpr int lda = m;
    constexpr int incx = 1;
    constexpr int incy = 1;
    constexpr int batchCount = 2;
    constexpr size_t matBytes = (size_t)lda * n * sizeof(aclblasComplex);
    constexpr size_t xBytes = (size_t)n * sizeof(aclblasComplex);
    constexpr size_t yBytes = (size_t)m * sizeof(aclblasComplex);

    aclblasComplex alpha = {1.0f, 0.0f}, beta = {0.0f, 0.0f};
    std::vector<aclblasComplex> hA = {
        {1.0f, 0.0f}, {0.0f, 1.0f}, {2.0f, 0.0f}, {0.0f, 2.0f},
        {3.0f, 0.0f}, {0.0f, 3.0f}, {4.0f, 0.0f}, {0.0f, 4.0f}};
    std::vector<aclblasComplex> hX = {
        {1.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 0.0f}};
    std::vector<aclblasComplex> hY(batchCount * m, {0.0f, 0.0f});

    std::vector<void*> dABufs(batchCount, nullptr), dXBufs(batchCount, nullptr), dYBufs(batchCount, nullptr);
    auto cleanupBufs = [&]() {
        for (int i = 0; i < batchCount; i++) {
            if (dABufs[i]) aclrtFree(dABufs[i]);
            if (dXBufs[i]) aclrtFree(dXBufs[i]);
            if (dYBufs[i]) aclrtFree(dYBufs[i]);
        }
    };
    struct BufGuard {
        std::function<void()> cleanup;
        ~BufGuard() { cleanup(); }
    };
    BufGuard guard{cleanupBufs};

    std::vector<aclblasComplex*> hAPtrs(batchCount), hXPtrs(batchCount);
    std::vector<aclblasComplex*> hYPtrs(batchCount);

    for (int b = 0; b < batchCount; b++) {
        aclRet = aclrtMalloc(&dABufs[b], matBytes, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for A[%d] failed. ERROR: %d\n", b, aclRet); return aclRet);
        aclRet = aclrtMemcpy(dABufs[b], matBytes, hA.data() + b * lda * n, matBytes, ACL_MEMCPY_HOST_TO_DEVICE);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for A[%d] failed. ERROR: %d\n", b, aclRet); return aclRet);
        aclRet = aclrtMalloc(&dXBufs[b], xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for X[%d] failed. ERROR: %d\n", b, aclRet); return aclRet);
        aclRet = aclrtMemcpy(dXBufs[b], xBytes, hX.data() + b * n, xBytes, ACL_MEMCPY_HOST_TO_DEVICE);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for X[%d] failed. ERROR: %d\n", b, aclRet); return aclRet);
        aclRet = aclrtMalloc(&dYBufs[b], yBytes, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for Y[%d] failed. ERROR: %d\n", b, aclRet); return aclRet);
        aclRet = aclrtMemcpy(dYBufs[b], yBytes, hY.data() + b * m, yBytes, ACL_MEMCPY_HOST_TO_DEVICE);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for Y[%d] failed. ERROR: %d\n", b, aclRet); return aclRet);
        hAPtrs[b] = (aclblasComplex*)dABufs[b];
        hXPtrs[b] = (aclblasComplex*)dXBufs[b];
        hYPtrs[b] = (aclblasComplex*)dYBufs[b];
    }

    const size_t ptrArrBytesA = batchCount * sizeof(aclblasComplex*);
    const size_t ptrArrBytesY = batchCount * sizeof(aclblasComplex*);
    void *rawDAPtrArr = nullptr, *rawDXPtrArr = nullptr, *rawDYPtrArr = nullptr;
    aclRet = aclrtMalloc(&rawDAPtrArr, ptrArrBytesA, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for dAPtrArr failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dAPtrArrPtr(rawDAPtrArr, aclrtFree);
    aclRet = aclrtMalloc(&rawDXPtrArr, ptrArrBytesA, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for dXPtrArr failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dXPtrArrPtr(rawDXPtrArr, aclrtFree);
    aclRet = aclrtMalloc(&rawDYPtrArr, ptrArrBytesY, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for dYPtrArr failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dYPtrArrPtr(rawDYPtrArr, aclrtFree);
    aclRet = aclrtMemcpy(dAPtrArrPtr.get(), ptrArrBytesA, hAPtrs.data(), ptrArrBytesA, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for dAPtrArr failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(dXPtrArrPtr.get(), ptrArrBytesA, hXPtrs.data(), ptrArrBytesA, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for dXPtrArr failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(dYPtrArrPtr.get(), ptrArrBytesY, hYPtrs.data(), ptrArrBytesY, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for dYPtrArr failed. ERROR: %d\n", aclRet); return aclRet);

    blasRet = aclblasCgemvBatched(
        static_cast<aclblasHandle_t>(handlePtr.get()), ACLBLAS_OP_N, m, n, &alpha,
        (const aclblasComplex* const*)dAPtrArrPtr.get(), lda,
        (const aclblasComplex* const*)dXPtrArrPtr.get(), incx,
        &beta,
        (aclblasComplex* const*)dYPtrArrPtr.get(), incy,
        batchCount);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCgemvBatched failed. ERROR: %d\n", blasRet);
              return blasRet);

    aclError aclRet2 = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet2 == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet2); return aclRet2);

    for (int b = 0; b < batchCount; b++) {
        aclRet = aclrtMemcpy(hY.data() + b * m, yBytes, dYBufs[b], yBytes, ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for Y[%d] failed. ERROR: %d\n", b, aclRet); return aclRet);
    }

    for (int b = 0; b < batchCount; b++)
        for (int i = 0; i < m; i++)
            LOG_PRINT("batch %d, hY[%d] = (%f, %f)\n", b, i, hY[b * m + i].real, hY[b * m + i].imag);

    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasCgemvBatchedTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasCgemvBatchedTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

### aclblasTSTgemvBatched

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasTSTgemvBatched(aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const float *alpha, const uint16_t *const Aarray[], int lda, const uint16_t *const xarray[], int incx, const float *beta, uint16_t *const yarray[], int incy, int batchCount)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, Host memory |
| trans | Input | aclblasOperation_t | Operation type on the matrix: ACLBLAS_OP_N / ACLBLAS_OP_T (Atlas A2/A3 also supports ACLBLAS_OP_C, which is equivalent to ACLBLAS_OP_T for real-valued scenarios), Host memory |
| m | Input | int | Number of rows of matrix A, Host memory |
| n | Input | int | Number of columns of matrix A, Host memory |
| alpha | Input | const float* (FP32) | Scalar multiplier, Host memory |
| Aarray | Input | const uint16_t *const[] | Device-side pointer array, each element `Aarray[i]` pointing to the i-th input matrix (BF16), Device memory |
| lda | Input | int | Leading dimension of matrix A, Host memory |
| xarray | Input | const uint16_t *const[] | Device-side pointer array, each element `xarray[i]` pointing to the i-th input vector (BF16), Device memory |
| incx | Input | int | Element stride of vector x, Host memory |
| beta | Input | const float* (FP32) | Scalar multiplier, Host memory |
| yarray | Input/Output | uint16_t *const[] | Device-side pointer array, each element `yarray[i]` pointing to the i-th output vector (BF16), Device memory |
| incy | Input | int | Element stride of vector y, Host memory |
| batchCount | Input | int | Batch size, Host memory |

#### Constraint Description

- m >= 1, n >= 1, batchCount >= 1 (Atlas A2/A3 supports m >= 0, n >= 0, batchCount >= 0, with a quick return of `ACLBLAS_STATUS_SUCCESS` when any dimension is 0)
- lda >= max(1, m)
- incx != 0 and incy != 0 (and not `INT_MIN`)
- trans must be ACLBLAS_OP_N or ACLBLAS_OP_T (Atlas A2/A3 also supports ACLBLAS_OP_C, which is equivalent to ACLBLAS_OP_T for real-valued scenarios)
- Shape span limits (issue #860, consistent with the span rejection rule of cgemv_batched; `ACLBLAS_STATUS_INVALID_VALUE` is returned when exceeded, and the kernel is not dispatched):
  - The element span of matrix A `(n-1)*lda + m` must not exceed INT32_MAX;
  - The span of x `1 + (dotDim-1)*|incx|` and the span of y `1 + (outDim-1)*|incy|` must not exceed INT32_MAX, where dotDim = N?n:m and outDim = N?m:n (including negative stride combinations);
  - The total output count `batchCount * outDim` must not exceed INT32_MAX (the kernel-side carrying domain is uint32).

#### Invocation Example

The sample code is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

```cpp
#include <cstdio>
#include <cstring>
#include <functional>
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

static float bf16_to_float(uint16_t bf)
{
    uint32_t bits = (uint32_t)bf << 16;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}


struct BlasHandleDeleter {
    void operator()(aclblasHandle_t h) const { aclblasDestroy(h); }
};

int aclblasTSTgemvBatchedTest(AclContext& ctx)
{
    aclError aclRet;
    aclrtStream stream = ctx.Stream();

    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCreate failed. ERROR: %d\n", blasRet);
              return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasHandle_t>::type, BlasHandleDeleter> handlePtr(rawHandle);

    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handlePtr.get()), stream);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSetStream failed. ERROR: %d\n", blasRet);
              return blasRet);

    constexpr int m = 2;
    constexpr int n = 2;
    constexpr int lda = m;
    constexpr int incx = 1;
    constexpr int incy = 1;
    constexpr int batchCount = 2;
    constexpr size_t matBytes = (size_t)lda * n * sizeof(uint16_t);
    constexpr size_t xBytes = (size_t)n * sizeof(uint16_t);
    constexpr size_t yBytes = (size_t)m * sizeof(uint16_t);

    float alpha = 1.0f, beta = 0.0f;
    std::vector<uint16_t> hA = {0x3F80, 0x4000, 0x3FC0, 0x4080,
                                0x40A0, 0x40E0, 0x40C0, 0x4100};
    std::vector<uint16_t> hX = {0x3F80, 0x3F80, 0x3F80, 0x3F80};
    std::vector<uint16_t> hY(batchCount * m, 0);

    std::vector<void*> dABufs(batchCount, nullptr), dXBufs(batchCount, nullptr), dYBufs(batchCount, nullptr);
    auto cleanupBufs = [&]() {
        for (int i = 0; i < batchCount; i++) {
            if (dABufs[i]) aclrtFree(dABufs[i]);
            if (dXBufs[i]) aclrtFree(dXBufs[i]);
            if (dYBufs[i]) aclrtFree(dYBufs[i]);
        }
    };
    struct BufGuard {
        std::function<void()> cleanup;
        ~BufGuard() { cleanup(); }
    };
    BufGuard guard{cleanupBufs};

    std::vector<uint16_t*> hAPtrs(batchCount), hXPtrs(batchCount);
    std::vector<uint16_t*> hYPtrs(batchCount);

    for (int b = 0; b < batchCount; b++) {
        aclRet = aclrtMalloc(&dABufs[b], matBytes, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for A[%d] failed. ERROR: %d\n", b, aclRet); return aclRet);
        aclRet = aclrtMemcpy(dABufs[b], matBytes, hA.data() + b * lda * n, matBytes, ACL_MEMCPY_HOST_TO_DEVICE);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for A[%d] failed. ERROR: %d\n", b, aclRet); return aclRet);
        aclRet = aclrtMalloc(&dXBufs[b], xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for X[%d] failed. ERROR: %d\n", b, aclRet); return aclRet);
        aclRet = aclrtMemcpy(dXBufs[b], xBytes, hX.data() + b * n, xBytes, ACL_MEMCPY_HOST_TO_DEVICE);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for X[%d] failed. ERROR: %d\n", b, aclRet); return aclRet);
        aclRet = aclrtMalloc(&dYBufs[b], yBytes, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for Y[%d] failed. ERROR: %d\n", b, aclRet); return aclRet);
        aclRet = aclrtMemcpy(dYBufs[b], yBytes, hY.data() + b * m, yBytes, ACL_MEMCPY_HOST_TO_DEVICE);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for Y[%d] failed. ERROR: %d\n", b, aclRet); return aclRet);
        hAPtrs[b] = (uint16_t*)dABufs[b];
        hXPtrs[b] = (uint16_t*)dXBufs[b];
        hYPtrs[b] = (uint16_t*)dYBufs[b];
    }

    const size_t ptrArrBytesA = batchCount * sizeof(uint16_t*);
    const size_t ptrArrBytesY = batchCount * sizeof(uint16_t*);
    void *rawDAPtrArr = nullptr, *rawDXPtrArr = nullptr, *rawDYPtrArr = nullptr;
    aclRet = aclrtMalloc(&rawDAPtrArr, ptrArrBytesA, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for dAPtrArr failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dAPtrArrPtr(rawDAPtrArr, aclrtFree);
    aclRet = aclrtMalloc(&rawDXPtrArr, ptrArrBytesA, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for dXPtrArr failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dXPtrArrPtr(rawDXPtrArr, aclrtFree);
    aclRet = aclrtMalloc(&rawDYPtrArr, ptrArrBytesY, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for dYPtrArr failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dYPtrArrPtr(rawDYPtrArr, aclrtFree);
    aclRet = aclrtMemcpy(dAPtrArrPtr.get(), ptrArrBytesA, hAPtrs.data(), ptrArrBytesA, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for dAPtrArr failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(dXPtrArrPtr.get(), ptrArrBytesA, hXPtrs.data(), ptrArrBytesA, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for dXPtrArr failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(dYPtrArrPtr.get(), ptrArrBytesY, hYPtrs.data(), ptrArrBytesY, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for dYPtrArr failed. ERROR: %d\n", aclRet); return aclRet);

    blasRet = aclblasTSTgemvBatched(
        static_cast<aclblasHandle_t>(handlePtr.get()), ACLBLAS_OP_N, m, n, &alpha,
        (const uint16_t* const*)dAPtrArrPtr.get(), lda,
        (const uint16_t* const*)dXPtrArrPtr.get(), incx,
        &beta,
        (uint16_t* const*)dYPtrArrPtr.get(), incy,
        batchCount);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasTSTgemvBatched failed. ERROR: %d\n", blasRet);
              return blasRet);

    aclError aclRet2 = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet2 == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet2); return aclRet2);

    for (int b = 0; b < batchCount; b++) {
        aclRet = aclrtMemcpy(hY.data() + b * m, yBytes, dYBufs[b], yBytes, ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for Y[%d] failed. ERROR: %d\n", b, aclRet); return aclRet);
    }

    for (int b = 0; b < batchCount; b++)
        for (int i = 0; i < m; i++)
            LOG_PRINT("batch %d, hY[%d] = %f\n", b, i, bf16_to_float(hY[b * m + i]));

    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasTSTgemvBatchedTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasTSTgemvBatchedTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

### aclblasTSSgemvBatched

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasTSSgemvBatched(aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, const float *alpha, const uint16_t *const Aarray[], int lda, const uint16_t *const xarray[], int incx, const float *beta, float *const yarray[], int incy, int batchCount)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, Host memory |
| trans | Input | aclblasOperation_t | Operation type on the matrix: ACLBLAS_OP_N / ACLBLAS_OP_T (Atlas A2/A3 also supports ACLBLAS_OP_C, which is equivalent to ACLBLAS_OP_T for real-valued scenarios), Host memory |
| m | Input | int | Number of rows of matrix A, Host memory |
| n | Input | int | Number of columns of matrix A, Host memory |
| alpha | Input | const float* (FP32) | Scalar multiplier, Host memory |
| Aarray | Input | const uint16_t *const[] | Device-side pointer array, each element `Aarray[i]` pointing to the i-th input matrix (BF16), Device memory |
| lda | Input | int | Leading dimension of matrix A, Host memory |
| xarray | Input | const uint16_t *const[] | Device-side pointer array, each element `xarray[i]` pointing to the i-th input vector (BF16), Device memory |
| incx | Input | int | Element stride of vector x, Host memory |
| beta | Input | const float* (FP32) | Scalar multiplier, Host memory |
| yarray | Input/Output | float *const[] | Device-side pointer array, each element `yarray[i]` pointing to the i-th output vector (FP32), Device memory |
| incy | Input | int | Element stride of vector y, Host memory |
| batchCount | Input | int | Batch size, Host memory |

#### Constraint Description

- m >= 1, n >= 1, batchCount >= 1 (Atlas A2/A3 supports m >= 0, n >= 0, batchCount >= 0, with a quick return of `ACLBLAS_STATUS_SUCCESS` when any dimension is 0)
- lda >= max(1, m)
- incx != 0 and incy != 0 (and not `INT_MIN`)
- trans must be ACLBLAS_OP_N or ACLBLAS_OP_T (Atlas A2/A3 also supports ACLBLAS_OP_C, which is equivalent to ACLBLAS_OP_T for real-valued scenarios)
- Shape span limits (issue #860, consistent with the span rejection rule of cgemv_batched; `ACLBLAS_STATUS_INVALID_VALUE` is returned when exceeded, and the kernel is not dispatched):
  - The element span of matrix A `(n-1)*lda + m` must not exceed INT32_MAX;
  - The span of x `1 + (dotDim-1)*|incx|` and the span of y `1 + (outDim-1)*|incy|` must not exceed INT32_MAX, where dotDim = N?n:m and outDim = N?m:n (including negative stride combinations);
  - The total output count `batchCount * outDim` must not exceed INT32_MAX (the kernel-side carrying domain is uint32).

#### Invocation Example

The sample code is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

```cpp
#include <cstdio>
#include <functional>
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

int aclblasTSSgemvBatchedTest(AclContext& ctx)
{
    aclError aclRet;
    aclrtStream stream = ctx.Stream();

    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCreate failed. ERROR: %d\n", blasRet);
              return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasHandle_t>::type, BlasHandleDeleter> handlePtr(rawHandle);

    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handlePtr.get()), stream);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSetStream failed. ERROR: %d\n", blasRet);
              return blasRet);

    constexpr int m = 2;
    constexpr int n = 2;
    constexpr int lda = m;
    constexpr int incx = 1;
    constexpr int incy = 1;
    constexpr int batchCount = 2;
    constexpr size_t matBytes = (size_t)lda * n * sizeof(uint16_t);
    constexpr size_t xBytes = (size_t)n * sizeof(uint16_t);
    constexpr size_t yBytes = (size_t)m * sizeof(float);

    float alpha = 1.0f, beta = 0.0f;
    std::vector<uint16_t> hA = {0x3F80, 0x4000, 0x3FC0, 0x4080,
                                0x40A0, 0x40E0, 0x40C0, 0x4100};
    std::vector<uint16_t> hX = {0x3F80, 0x3F80, 0x3F80, 0x3F80};
    std::vector<float> hY(batchCount * m, 0.0f);

    std::vector<void*> dABufs(batchCount, nullptr), dXBufs(batchCount, nullptr), dYBufs(batchCount, nullptr);
    auto cleanupBufs = [&]() {
        for (int i = 0; i < batchCount; i++) {
            if (dABufs[i]) aclrtFree(dABufs[i]);
            if (dXBufs[i]) aclrtFree(dXBufs[i]);
            if (dYBufs[i]) aclrtFree(dYBufs[i]);
        }
    };
    struct BufGuard {
        std::function<void()> cleanup;
        ~BufGuard() { cleanup(); }
    };
    BufGuard guard{cleanupBufs};

    std::vector<uint16_t*> hAPtrs(batchCount), hXPtrs(batchCount);
    std::vector<float*> hYPtrs(batchCount);

    for (int b = 0; b < batchCount; b++) {
        aclRet = aclrtMalloc(&dABufs[b], matBytes, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for A[%d] failed. ERROR: %d\n", b, aclRet); return aclRet);
        aclRet = aclrtMemcpy(dABufs[b], matBytes, hA.data() + b * lda * n, matBytes, ACL_MEMCPY_HOST_TO_DEVICE);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for A[%d] failed. ERROR: %d\n", b, aclRet); return aclRet);
        aclRet = aclrtMalloc(&dXBufs[b], xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for X[%d] failed. ERROR: %d\n", b, aclRet); return aclRet);
        aclRet = aclrtMemcpy(dXBufs[b], xBytes, hX.data() + b * n, xBytes, ACL_MEMCPY_HOST_TO_DEVICE);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for X[%d] failed. ERROR: %d\n", b, aclRet); return aclRet);
        aclRet = aclrtMalloc(&dYBufs[b], yBytes, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for Y[%d] failed. ERROR: %d\n", b, aclRet); return aclRet);
        aclRet = aclrtMemcpy(dYBufs[b], yBytes, hY.data() + b * m, yBytes, ACL_MEMCPY_HOST_TO_DEVICE);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for Y[%d] failed. ERROR: %d\n", b, aclRet); return aclRet);
        hAPtrs[b] = (uint16_t*)dABufs[b];
        hXPtrs[b] = (uint16_t*)dXBufs[b];
        hYPtrs[b] = (float*)dYBufs[b];
    }

    const size_t ptrArrBytesA = batchCount * sizeof(uint16_t*);
    const size_t ptrArrBytesY = batchCount * sizeof(float*);
    void *rawDAPtrArr = nullptr, *rawDXPtrArr = nullptr, *rawDYPtrArr = nullptr;
    aclRet = aclrtMalloc(&rawDAPtrArr, ptrArrBytesA, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for dAPtrArr failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dAPtrArrPtr(rawDAPtrArr, aclrtFree);
    aclRet = aclrtMalloc(&rawDXPtrArr, ptrArrBytesA, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for dXPtrArr failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dXPtrArrPtr(rawDXPtrArr, aclrtFree);
    aclRet = aclrtMalloc(&rawDYPtrArr, ptrArrBytesY, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for dYPtrArr failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dYPtrArrPtr(rawDYPtrArr, aclrtFree);
    aclRet = aclrtMemcpy(dAPtrArrPtr.get(), ptrArrBytesA, hAPtrs.data(), ptrArrBytesA, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for dAPtrArr failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(dXPtrArrPtr.get(), ptrArrBytesA, hXPtrs.data(), ptrArrBytesA, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for dXPtrArr failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(dYPtrArrPtr.get(), ptrArrBytesY, hYPtrs.data(), ptrArrBytesY, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for dYPtrArr failed. ERROR: %d\n", aclRet); return aclRet);

    blasRet = aclblasTSSgemvBatched(
        static_cast<aclblasHandle_t>(handlePtr.get()), ACLBLAS_OP_N, m, n, &alpha,
        (const uint16_t* const*)dAPtrArrPtr.get(), lda,
        (const uint16_t* const*)dXPtrArrPtr.get(), incx,
        &beta,
        (float* const*)dYPtrArrPtr.get(), incy,
        batchCount);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasTSSgemvBatched failed. ERROR: %d\n", blasRet);
              return blasRet);

    aclError aclRet2 = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet2 == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet2); return aclRet2);

    for (int b = 0; b < batchCount; b++) {
        aclRet = aclrtMemcpy(hY.data() + b * m, yBytes, dYBufs[b], yBytes, ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for Y[%d] failed. ERROR: %d\n", b, aclRet); return aclRet);
    }

    for (int b = 0; b < batchCount; b++)
        for (int i = 0; i < m; i++)
            LOG_PRINT("batch %d, hY[%d] = %f\n", b, i, hY[b * m + i]);

    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasTSSgemvBatchedTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasTSSgemvBatchedTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```
