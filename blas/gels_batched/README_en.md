# GelsBatched Operator

## Operator Overview

The GelsBatched (batched linear least-squares/minimum-norm solver) operator independently solves linear least-squares or minimum-norm problems for a batch of matrices. It is a LAPACK-style batched solver operator, implementing QR/LQ factorization based on Householder reflections. The API design references cuBLAS `cublasSgelsBatched`; for the parameter list, status output, and support scope, refer to this page and the CANN public header files.

Mathematical expression:

```text
*When trans == ACLBLAS_OP_N:*
  Overdetermined (m >= n): min || C[i] - A[i] * X ||_2
    → QR factorization: A = Q*R, X = R^{-1} * Q^T * C
  Underdetermined (m <  n): min || X ||_2, s.t. A[i]*X = C
    → LQ factorization: A = L*Q, X = Q^T * L^{-1} * C

*When trans == ACLBLAS_OP_T:*
  *Replace A[i] with A[i]^T, that is, solve the least-squares/minimum-norm solution of A[i]^T * X = C[i].*
  *The Host side swaps m/n and sets the transposition flag. Inside the kernel, the matrix is transposed and then uniformly processed as OP_N.*
```

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasSgelsBatched | Single-precision batched least-squares/minimum-norm solver |

## Operator Execution APIs

### aclblasSgelsBatched

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: not supported
- Atlas A2 training products / Atlas A2 inference products: not supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasSgelsBatched(aclblasHandle_t handle, aclblasOperation_t trans, int m, int n, int nrhs, float *const Aarray[], int lda, float *const Carray[], int ldc, int *devInfo, int batchSize)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, internally carrying the stream, Host memory |
| trans | Input | aclblasOperation_t | Operation type: ACLBLAS_OP_N(111) means no transposition; ACLBLAS_OP_T(112) means transposition. ACLBLAS_OP_C is not supported for real-valued types, Host memory |
| m | Input | int | Number of rows of matrix A[i], m >= 0, Host memory |
| n | Input | int | Number of columns of matrix A[i], n >= 0, Host memory |
| nrhs | Input | int | Number of right-hand sides (number of columns of C[i]), nrhs >= 0, Host memory |
| Aarray | Input/Output | float *const [] (FP32) | Array of device pointers, containing batchSize pointers, each pointing to an m x n float matrix (column-major). After factorization, A is overwritten with the QR/LQ factors, Device memory |
| lda | Input | int | Leading dimension of A[i], lda >= max(1, m), Host memory |
| Carray | Input/Output | float *const [] (FP32) | Array of device pointers, containing batchSize pointers, each pointing to a max(m,n) x nrhs float matrix (column-major). On input, the first m rows are the right-hand side b; on output, the first n rows are the solution X when `trans=ACLBLAS_OP_N`, and the first m rows are the solution X when `trans=ACLBLAS_OP_T`, Device memory |
| ldc | Input | int | Leading dimension of C[i], ldc >= max(1, m, n), Host memory |
| devInfo | Output | int* | Device integer array (of length batchSize). devInfo[i]=0 indicates that the i-th batch succeeded; devInfo[i]>0 indicates that the i-th batch is rank-deficient, Device memory |
| batchSize | Input | int | Number of batches, batchSize >= 0, Host memory |

#### Constraint Description

- m >= 0, n >= 0, nrhs >= 0, batchSize >= 0
- lda >= max(1, m)
- ldc >= max(1, m, n)
- trans must be ACLBLAS_OP_N or ACLBLAS_OP_T
- ACLBLAS_STATUS_SUCCESS is returned directly when m==0, n==0, nrhs==0, or batchSize==0
- The number of rows of the solution matrix X is determined by `op(A)`: n rows when `trans=ACLBLAS_OP_N` and m rows when `trans=ACLBLAS_OP_T`; the remaining capacity of Carray is used to satisfy `ldc >= max(1, m, n)` and does not belong to the logical region of the solution matrix

#### Invocation Example

The sample code is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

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
struct BlasHandleDeleter {
    void operator()(aclblasHandle_t h) const { aclblasDestroy(h); }
};

int aclblasSgelsBatchedTest(AclContext& ctx)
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

    constexpr int m = 3;
    constexpr int n = 2;
    constexpr int nrhs = 1;
    constexpr int lda = m;
    constexpr int ldc = (m > n) ? m : n;
    constexpr int batchSize = 1;
    constexpr size_t aSize = lda * n * sizeof(float);
    constexpr size_t cSize = ldc * nrhs * sizeof(float);
    constexpr size_t infoSize = batchSize * sizeof(int);

    std::vector<float> hA = {1.0f, 0.0f, 0.0f,
                             0.0f, 1.0f, 0.0f};
    std::vector<float> hC = {1.0f, 2.0f, 0.0f};
    std::vector<int> hInfo(batchSize, 0);

    void* rawA = nullptr;
    aclError aclRet;
    aclRet = aclrtMalloc(&rawA, aSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for A failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dAPtr(rawA, aclrtFree);

    void* rawC = nullptr;
    aclRet = aclrtMalloc(&rawC, cSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for C failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dCPtr(rawC, aclrtFree);

    void* rawInfo = nullptr;
    aclRet = aclrtMalloc(&rawInfo, infoSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for info failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dInfoPtr(rawInfo, aclrtFree);

    void* rawAPtrs = nullptr;
    aclRet = aclrtMalloc(&rawAPtrs, sizeof(float*), ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for APtrs failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dAPtrs(rawAPtrs, aclrtFree);

    void* rawCPtrs = nullptr;
    aclRet = aclrtMalloc(&rawCPtrs, sizeof(float*), ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for CPtrs failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dCPtrs(rawCPtrs, aclrtFree);

    aclRet = aclrtMemcpy(dAPtr.get(), aSize, hA.data(), aSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for A failed. ERROR: %d\n", aclRet); return aclRet);

    aclRet = aclrtMemcpy(dCPtr.get(), cSize, hC.data(), cSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for C failed. ERROR: %d\n", aclRet); return aclRet);

    float* hAPtrHost = static_cast<float*>(dAPtr.get());
    float* hCPtrHost = static_cast<float*>(dCPtr.get());
    aclRet = aclrtMemcpy(dAPtrs.get(), sizeof(float*), &hAPtrHost, sizeof(float*), ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for APtrs failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(dCPtrs.get(), sizeof(float*), &hCPtrHost, sizeof(float*), ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for CPtrs failed. ERROR: %d\n", aclRet); return aclRet);

    blasRet = aclblasSgelsBatched(
        static_cast<aclblasHandle_t>(handlePtr.get()), ACLBLAS_OP_N, m, n, nrhs,
        reinterpret_cast<float* const*>(dAPtrs.get()), lda,
        reinterpret_cast<float* const*>(dCPtrs.get()), ldc,
        static_cast<int*>(dInfoPtr.get()), batchSize);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSgelsBatched failed. ERROR: %d\n", blasRet);
              return blasRet);

    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    int minMN = (m < n) ? m : n;
    std::vector<float> cResult(ldc * nrhs, 0.0f);
    aclRet = aclrtMemcpy(cResult.data(), cSize, dCPtr.get(), cSize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy result failed. ERROR: %d\n", aclRet); return aclRet);

    aclRet = aclrtMemcpy(hInfo.data(), infoSize, dInfoPtr.get(), infoSize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy info failed. ERROR: %d\n", aclRet); return aclRet);

    LOG_PRINT("info[0] = %d\n", hInfo[0]);
    for (int i = 0; i < minMN; i++) {
        LOG_PRINT("x[%d] = %f\n", i, cResult[i]);
    }

    LOG_PRINT("aclblasSgelsBatched test passed\n");
    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasSgelsBatchedTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasSgelsBatchedTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```
