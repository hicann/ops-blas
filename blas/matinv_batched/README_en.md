# MatinvBatched Operator

## Operator Overview

The batched matrix inversion operator computes the inverse matrix respectively for a set of n×n square matrices. The core operation is:

```text
Ainv[i] = A[i]⁻¹,  i = 0, 1, ..., batchSize - 1
```

Internally, it is completed in two steps: LU factorization (PA = LU) plus triangular inversion. Batched inversion of small square matrices with n ≤ 32 is supported.

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasSmatinvBatched | Single-precision batched matrix inversion (FP32) |

## Operator Execution APIs

### aclblasSmatinvBatched

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: not supported
- Atlas A2 training products / Atlas A2 inference products: not supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasSmatinvBatched(aclblasHandle_t handle, int n, const float* const A[], int lda, float* const Ainv[], int lda_inv, int* info, int batchSize)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| n | Input | int | Number of rows and columns of each square matrix, 0 ≤ n ≤ 32, Host memory |
| A | Input | const float* const[] | Device-side pointer array, each element `A[i]` pointing to the i-th input matrix (FP32, column-major, n×n), Device memory |
| lda | Input | int | Leading dimension of input matrix A[i], Host memory |
| Ainv | Output | float* const[] | Device-side pointer array, each element `Ainv[i]` pointing to the i-th output matrix (FP32, column-major, n×n), Device memory |
| lda_inv | Input | int | Leading dimension of output matrix Ainv[i], Host memory |
| info | Output | int* | Array of length batchSize, where `info[i] = 0` indicates a successful inversion; `info[i] = k` (k > 0) indicates U(k,k) == 0 (singular matrix), Device memory |
| batchSize | Input | int | Number of matrices, batchSize ≥ 0, Host memory |

#### Constraint Description

- n >= 0 and n <= 32 (side length of the square matrix)
- batchSize >= 0
- lda >= max(1, n)
- lda_inv >= max(1, n)
- After n, batchSize, lda, and lda_inv all pass parameter validation, the function returns success when n == 0 or batchSize == 0, without accessing the A / Ainv / info pointers (nullptr is allowed)
- When n > 0 and batchSize > 0, A, Ainv, and info must not be nullptr
- The memory spaces of A[i] and Ainv[i] must not overlap
- Matrices are stored in column-major order
- This function is executed asynchronously, and users need to synchronize to obtain the result by themselves through `aclrtSynchronizeStream`
- Workspace: the function internally uses the handle workspace, with a required size of `batchSize × 8 + n² × batchSize × 4 + n × batchSize × 4` bytes. When the workspace is insufficient, `ACLBLAS_STATUS_EXECUTION_FAILED` is returned, and the user needs to expand it through `aclblasSetWorkspace()` and retry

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

int aclblasSmatinvBatchedTest(AclContext& ctx)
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

    constexpr int n = 16;
    constexpr int batchSize = 4;
    constexpr int lda = n;
    constexpr int lda_inv = n;
    constexpr size_t aSize = static_cast<size_t>(lda) * n * sizeof(float);
    constexpr size_t invSize = static_cast<size_t>(lda_inv) * n * sizeof(float);
    constexpr size_t infoSize = batchSize * sizeof(int);

    std::vector<std::vector<float>> hostA(batchSize);
    std::vector<std::vector<float>> hostAinv(batchSize);
    std::vector<int> hostInfo(batchSize, 0);
    for (int b = 0; b < batchSize; b++) {
        hostA[b].resize(static_cast<size_t>(lda) * n, 0.0f);
        hostAinv[b].resize(static_cast<size_t>(lda_inv) * n, 0.0f);
        for (int j = 0; j < n; j++) {
            for (int i = 0; i < n; i++) {
                hostA[b][j * lda + i] = (i == j) ? 2.0f : 0.1f;
            }
        }
    }

    std::vector<void*> dAMatrices(batchSize, nullptr);
    std::vector<void*> dAinvMatrices(batchSize, nullptr);
    auto cleanupMatrices = [&]() {
        for (int i = 0; i < batchSize; i++) {
            if (dAMatrices[i]) aclrtFree(dAMatrices[i]);
            if (dAinvMatrices[i]) aclrtFree(dAinvMatrices[i]);
        }
    };
    struct MatrixGuard {
        std::function<void()> cleanup;
        ~MatrixGuard() { cleanup(); }
    };
    MatrixGuard guard{cleanupMatrices};

    aclError aclRet;
    for (int b = 0; b < batchSize; b++) {
        aclRet = aclrtMalloc(&dAMatrices[b], aSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for A[%d] failed. ERROR: %d\n", b, aclRet);
                  return aclRet);
        aclRet = aclrtMemcpy(dAMatrices[b], aSize, hostA[b].data(), aSize, ACL_MEMCPY_HOST_TO_DEVICE);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for A[%d] failed. ERROR: %d\n", b, aclRet);
                  return aclRet);
        aclRet = aclrtMalloc(&dAinvMatrices[b], invSize, ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for Ainv[%d] failed. ERROR: %d\n", b, aclRet);
                  return aclRet);
    }

    constexpr size_t ptrArraySize = static_cast<size_t>(batchSize) * sizeof(float*);
    std::vector<float*> hAPtrs(batchSize);
    std::vector<float*> hAinvPtrs(batchSize);
    for (int b = 0; b < batchSize; b++) {
        hAPtrs[b] = static_cast<float*>(dAMatrices[b]);
        hAinvPtrs[b] = static_cast<float*>(dAinvMatrices[b]);
    }

    void* rawAPtrArray = nullptr;
    aclRet = aclrtMalloc(&rawAPtrArray, ptrArraySize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for APtrArray failed. ERROR: %d\n", aclRet);
              return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dAPtrArray(rawAPtrArray, aclrtFree);

    void* rawAinvPtrArray = nullptr;
    aclRet = aclrtMalloc(&rawAinvPtrArray, ptrArraySize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for AinvPtrArray failed. ERROR: %d\n", aclRet);
              return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dAinvPtrArray(rawAinvPtrArray, aclrtFree);

    void* rawInfo = nullptr;
    aclRet = aclrtMalloc(&rawInfo, infoSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for info failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dInfoPtr(rawInfo, aclrtFree);

    aclRet = aclrtMemcpy(dAPtrArray.get(), ptrArraySize, hAPtrs.data(), ptrArraySize,
                         ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for APtrArray failed. ERROR: %d\n", aclRet);
              return aclRet);
    aclRet = aclrtMemcpy(dAinvPtrArray.get(), ptrArraySize, hAinvPtrs.data(), ptrArraySize,
                         ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for AinvPtrArray failed. ERROR: %d\n", aclRet);
              return aclRet);

    blasRet = aclblasSmatinvBatched(
        static_cast<aclblasHandle_t>(handlePtr.get()), n,
        reinterpret_cast<const float* const*>(dAPtrArray.get()), lda,
        reinterpret_cast<float* const*>(dAinvPtrArray.get()), lda_inv,
        static_cast<int*>(dInfoPtr.get()), batchSize);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSmatinvBatched failed. ERROR: %d\n", blasRet);
              return blasRet);

    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet);
              return aclRet);

    for (int b = 0; b < batchSize; b++) {
        aclRet = aclrtMemcpy(hostAinv[b].data(), invSize, dAinvMatrices[b], invSize,
                             ACL_MEMCPY_DEVICE_TO_HOST);
        CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for Ainv[%d] failed. ERROR: %d\n", b, aclRet);
                  return aclRet);
    }
    aclRet = aclrtMemcpy(hostInfo.data(), infoSize, dInfoPtr.get(), infoSize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy info failed. ERROR: %d\n", aclRet); return aclRet);

    for (int b = 0; b < batchSize; b++) {
        if (hostInfo[b] == 0) {
            LOG_PRINT("Batch %d: inversion succeeded\n", b);
        } else {
            LOG_PRINT("Batch %d: singular (info=%d)\n", b, hostInfo[b]);
        }
    }

    LOG_PRINT("aclblasSmatinvBatched test passed\n");
    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasSmatinvBatchedTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasSmatinvBatchedTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```
