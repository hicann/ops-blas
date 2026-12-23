# GeqrfBatched Operator

## Operator Overview

The GeqrfBatched (batched QR factorization) operator performs QR factorization using Householder reflections on a batch of matrices. For each batch j (j = 0, 1, ..., batchSize-1), the m x n real-valued matrix A[j] is factorized as A[j] = Q[j] * R[j]. It is a LAPACK-style batched factorization operator.

Mathematical expression:

```text
A[j] = Q[j] * R[j],   j = 0, 1, ..., batchSize-1
```

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasSgeqrfBatched | Single-precision batched QR factorization |

## Operator Execution APIs

### aclblasSgeqrfBatched

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: not supported
- Atlas A2 training products / Atlas A2 inference products: not supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasSgeqrfBatched(aclblasHandle_t handle, int m, int n, float *const Aarray[], int lda, float *const TauArray[], int *info, int batchSize)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, Host memory |
| m | Input | int | Number of rows of each matrix Aarray[i], required to be m >= 0, Host memory |
| n | Input | int | Number of columns of each matrix Aarray[i], required to be n >= 0 and n + numWarps <= 2049, where numWarps = min(max(round_up(m, 32), 32), 2048) / 32 is the number of warps in a single kernel block, Host memory |
| Aarray | Input/Output | float *const [] (FP32) | Device-side pointer array, each element pointing to an m x n column-major matrix. On input, it contains the original matrices; on output, the lower triangle stores the Householder vectors v and the upper triangle stores R, Device memory |
| lda | Input | int | Leading dimension of matrix Aarray[i], required to be lda >= max(1, m), Host memory |
| TauArray | Output | float *const [] (FP32) | Device-side pointer array, each element pointing to a vector of dimension min(m, n), storing the Householder scalar factors tau, Device memory |
| info | Output | int* | Host-side pointer, pointing to a single int. 0 = success, Host memory |
| batchSize | Input | int | Number of pointers contained in Aarray (number of batches), required to be batchSize >= 0, Host memory |

#### Constraint Description

- m >= 0, n >= 0, batchSize >= 0
- lda >= max(1, m)
- n + numWarps <= 2049, where numWarps = min(max(round_up(m, 32), 32), 2048) / 32 is the number of warps in a single kernel block. The kernel stores the Householder coefficients in a fixed 2048-element UB shared array after the warp reduction area, with a maximum index of numWarps + n - 2; exceeding the capacity is an out-of-bounds access, so an upper limit is imposed on n. When this is not satisfied, `ACLBLAS_STATUS_INVALID_VALUE` is returned, `info` is set to `-2`, and the kernel is not launched. This upper limit only constrains invocations that actually dispatch the kernel (`m > 0` and `batchSize > 0` and `n >= 2`); invocations with `m == 0` or `batchSize == 0` do not access this shared array and return `ACLBLAS_STATUS_SUCCESS` per the quick-return semantics, unaffected by this upper limit

#### info Return Values and Error States

- When `handle == NULL`, `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` is returned and `info` is not written; when `info == NULL`, `ACLBLAS_STATUS_INVALID_VALUE` is returned, and `info` is not written because there is no writable output pointer.
- `info` uses LAPACK-style parameter numbering, which does not count `handle` and `info` themselves. When parameter validation fails, `ACLBLAS_STATUS_INVALID_VALUE` is returned and `info` is set to the corresponding negative parameter number: `m` is `-1`, `n` is `-2`, `Aarray` is `-3`, `lda` is `-4`, `TauArray` is `-5`, and `batchSize` is `-6`.
- The parameter validation order is `handle`, `info`, `m`, `n` (including the `n + numWarps <= 2049` upper limit), `lda`, `batchSize`, and the array pointers. `Aarray` cannot be null when `batchSize > 0`; `TauArray` cannot be null only when `batchSize > 0` and `m > 0` and `n > 0`.
- When the parameters are valid and `m == 0`, `n == 0`, or `batchSize == 0`, the factorization is not executed, `ACLBLAS_STATUS_SUCCESS` is returned, and `info` is set to `0`. `info` is also set to `0` when the factorization completes normally.

#### Invocation Example

The sample code is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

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

int aclblasSgeqrfBatchedTest(AclContext& ctx)
{
    constexpr int m = 2;
    constexpr int n = 2;
    constexpr int lda = 2;
    constexpr int batchSize = 1;
    constexpr int minMN = m < n ? m : n;
    constexpr size_t matBytes = static_cast<size_t>(lda) * n * sizeof(float);
    constexpr size_t tauBytes = static_cast<size_t>(minMN) * sizeof(float);
    constexpr size_t ptrBytes = sizeof(float*) * batchSize;

    // A is stored in column-major order: [[1,3],[2,4]]
    float hA[lda * n] = {1.0f, 2.0f, 3.0f, 4.0f};
    float hTau[minMN] = {0.0f};
    int info = 0;

    void *rawA = nullptr;
    auto aclRet = aclrtMalloc(&rawA, matBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dA(rawA);

    void *rawTau = nullptr;
    aclRet = aclrtMalloc(&rawTau, tauBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dTau(rawTau);

    void *rawAPtrs = nullptr;
    aclRet = aclrtMalloc(&rawAPtrs, ptrBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dAPtrs(rawAPtrs);

    void *rawTauPtrs = nullptr;
    aclRet = aclrtMalloc(&rawTauPtrs, ptrBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dTauPtrs(rawTauPtrs);

    aclRet = aclrtMemcpy(dA.get(), matBytes, hA, matBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    // Construct the device-side pointer array: copy each device pointer into the pointer array on the Device
    float* hAPtr = static_cast<float*>(dA.get());
    aclRet = aclrtMemcpy(dAPtrs.get(), ptrBytes, &hAPtr, ptrBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    float* hTauPtr = static_cast<float*>(dTau.get());
    aclRet = aclrtMemcpy(dTauPtrs.get(), ptrBytes, &hTauPtr, ptrBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);
    std::unique_ptr<void, AclblasHandleDeleter> handle(rawHandle);

    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handle.get()), ctx.Stream());
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    blasRet = aclblasSgeqrfBatched(
        static_cast<aclblasHandle_t>(handle.get()), m, n,
        reinterpret_cast<float* const*>(dAPtrs.get()), lda,
        reinterpret_cast<float* const*>(dTauPtrs.get()), &info, batchSize);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    aclRet = aclrtSynchronizeStream(ctx.Stream());
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    aclRet = aclrtMemcpy(hA, matBytes, dA.get(), matBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    aclRet = aclrtMemcpy(hTau, tauBytes, dTau.get(), tauBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    printf("info = %d\n", info);
    for (int i = 0; i < lda * n; i++) {
        printf("A[%d] = %f\n", i, hA[i]);
    }
    for (int i = 0; i < minMN; i++) {
        printf("tau[%d] = %f\n", i, hTau[i]);
    }

    return 0;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasSgeqrfBatchedTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    return 0;
}
```
