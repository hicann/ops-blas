# GetrsBatched Operator

## Operator Overview

The GetrsBatched (batched linear system solver) operator batch-solves linear systems for a batch of n×n square matrices that have completed LU factorization by aclblasSgetrfBatched. It is a LAPACK-style batched solver operator, with the API aligned to the LAPACK sgetrs standard.

Mathematical expression:

```text
op(A[i]) * X[i] = B[i],   i = 0, 1, ..., batchCount - 1
```

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasSgetrsBatched | Single-precision batched linear system solver |

## Operator Execution APIs

### aclblasSgetrsBatched

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: not supported
- Atlas A2 training products / Atlas A2 inference products: not supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasSgetrsBatched(aclblasHandle_t handle, aclblasOperation_t trans, int n, int nrhs, const float *const Aarray[], int lda, const int *devIpiv, float *const Barray[], int ldb, int *info, int batchCount)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| trans | Input | aclblasOperation_t | Transposition operation type: ACLBLAS_OP_N (no transposition), ACLBLAS_OP_T (transposition), ACLBLAS_OP_C (conjugate transposition, equivalent to transposition over the real field), Host memory |
| n | Input | int | Number of rows and columns of each matrix Aarray[i] (side length of the square matrix), n >= 0, Host memory |
| nrhs | Input | int | Number of columns of each matrix Barray[i] (number of right-hand sides), nrhs >= 0, Host memory |
| Aarray | Input | const float *const [] (FP32) | Device-side pointer array, each element pointing to an already-LU-factorized n×n float matrix in Device memory (column-major), Device memory |
| lda | Input | int | Leading dimension of each matrix Aarray[i], lda >= max(1, n), Host memory |
| devIpiv | Input | const int* | Array of size n × batchCount, storing the pivot sequence of each matrix (from the output of aclblasSgetrfBatched, 1-based per the LAPACK convention), can be NULL, Device memory |
| Barray | Input/Output | float *const [] (FP32) | Device-side pointer array, each element pointing to an n×nrhs float matrix in Device memory (column-major). On input, it is the right-hand-side matrix B; on output, it is overwritten with the solution matrix X, Device memory |
| ldb | Input | int | Leading dimension of each matrix Barray[i], ldb >= max(1, n), Host memory |
| info | Output | int* | Can be NULL; when NULL, no diagnostic value is written, and the invocation result is still reported through the return state. When non-null, it only reflects parameter-level errors: *info == 0 indicates that parameter validation passed; \*info = -j indicates that the j-th parameter is invalid, Host memory |
| batchCount | Input | int | Number of matrices contained in the pointer array, batchCount >= 0, Host memory |

#### Constraint Description

- n >= 0, nrhs >= 0, batchCount >= 0
- Right-hand sides are scheduled within the same kernel launch, with at most 256 columns per block
- lda >= max(1, n) and ldb >= max(1, n)
- After structural parameters such as n, nrhs, batchCount, lda, and ldb pass validation, success is returned when n == 0, nrhs == 0, or batchCount == 0, without launching the kernel
- Matrices are stored in column-major order, consistent with the LAPACK standard
- LU factorization of Aarray[i] must be completed using aclblasSgetrfBatched before the invocation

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

int aclblasSgetrsBatchedTest(AclContext& ctx)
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
    constexpr int nrhs = 1;
    constexpr int lda = n;
    constexpr int ldb = n;
    constexpr int batchCount = 1;
    constexpr size_t aSize = lda * n * sizeof(float);
    constexpr size_t bSize = ldb * nrhs * sizeof(float);
    constexpr size_t ipivSize = n * sizeof(int);

    std::vector<float> hA = {1.0f, 0.0f, 0.0f, 1.0f};
    std::vector<float> hB = {3.0f, 7.0f};
    std::vector<int> hIpiv = {1, 2};
    int info = 0;

    void* rawA = nullptr;
    aclError aclRet;
    aclRet = aclrtMalloc(&rawA, aSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for A failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dAPtr(rawA, aclrtFree);

    void* rawB = nullptr;
    aclRet = aclrtMalloc(&rawB, bSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for B failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dBPtr(rawB, aclrtFree);

    void* rawIpiv = nullptr;
    aclRet = aclrtMalloc(&rawIpiv, ipivSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for ipiv failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dIpivPtr(rawIpiv, aclrtFree);

    void* rawAPtrs = nullptr;
    aclRet = aclrtMalloc(&rawAPtrs, sizeof(float*), ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for APtrs failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dAPtrs(rawAPtrs, aclrtFree);

    void* rawBPtrs = nullptr;
    aclRet = aclrtMalloc(&rawBPtrs, sizeof(float*), ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for BPtrs failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dBPtrs(rawBPtrs, aclrtFree);

    aclRet = aclrtMemcpy(dAPtr.get(), aSize, hA.data(), aSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for A failed. ERROR: %d\n", aclRet); return aclRet);

    aclRet = aclrtMemcpy(dBPtr.get(), bSize, hB.data(), bSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for B failed. ERROR: %d\n", aclRet); return aclRet);

    aclRet = aclrtMemcpy(dIpivPtr.get(), ipivSize, hIpiv.data(), ipivSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for ipiv failed. ERROR: %d\n", aclRet); return aclRet);

    float* hAPtrHost = static_cast<float*>(dAPtr.get());
    float* hBPtrHost = static_cast<float*>(dBPtr.get());
    aclRet = aclrtMemcpy(dAPtrs.get(), sizeof(float*), &hAPtrHost, sizeof(float*), ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for APtrs failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(dBPtrs.get(), sizeof(float*), &hBPtrHost, sizeof(float*), ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for BPtrs failed. ERROR: %d\n", aclRet); return aclRet);

    blasRet = aclblasSgetrsBatched(
        static_cast<aclblasHandle_t>(handlePtr.get()), ACLBLAS_OP_N, n, nrhs,
        reinterpret_cast<const float* const*>(dAPtrs.get()), lda,
        static_cast<const int*>(dIpivPtr.get()),
        reinterpret_cast<float* const*>(dBPtrs.get()), ldb,
        &info, batchCount);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSgetrsBatched failed. ERROR: %d\n", blasRet);
              return blasRet);

    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    std::vector<float> bResult(ldb * nrhs, 0.0f);
    aclRet = aclrtMemcpy(bResult.data(), bSize, dBPtr.get(), bSize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy result failed. ERROR: %d\n", aclRet); return aclRet);

    LOG_PRINT("info = %d\n", info);
    for (int i = 0; i < n * nrhs; i++) {
        LOG_PRINT("B[%d] = %f\n", i, bResult[i]);
    }

    LOG_PRINT("aclblasSgetrsBatched test passed\n");
    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasSgetrsBatchedTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasSgetrsBatchedTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```
