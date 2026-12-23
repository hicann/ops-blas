# GetrfBatched Operator

## Operator Overview

The GetrfBatched (batched LU factorization) operator performs LU factorization with partial pivoting on a batch of n x n square matrices respectively. It is a LAPACK-style batched factorization operator, with the API aligned to cuBLAS `cublasSgetrfBatched` and the algorithm referencing NETLIB LAPACK sgetrf.

Mathematical expression:

```text
P * A[i] = L * U,   i = 0, 1, ..., batchSize - 1
```

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasSgetrfBatched | Single-precision batched LU factorization (with partial pivoting) |
| aclblasCgetrfBatched | Single-precision complex batched LU factorization (with optional pivoting) |

## Operator Execution APIs

### aclblasSgetrfBatched

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: not supported
- Atlas A2 training products / Atlas A2 inference products: not supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasSgetrfBatched(aclblasHandle_t handle, int n, float *const Aarray[], int lda, int *PivotArray, int *infoArray, int batchSize)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| n | Input | int | Number of rows and columns of each matrix Aarray[i] (side length of the square matrix), n >= 0, Host memory |
| Aarray | Input/Output | float *const [] (FP32) | Device-side pointer array, each element pointing to an n x n float matrix in Device memory, with the matrix stored in column-major order, Device memory |
| lda | Input | int | Leading dimension of each matrix Aarray[i], lda >= max(1, n), Host memory |
| PivotArray | Output | int* | Array of size n x batchSize, storing the pivot sequence of each matrix (1-indexed, LAPACK convention), can be NULL, Device memory |
| infoArray | Output | int* | Array of size batchSize, where infoArray[i] = 0 indicates a successful factorization; = k > 0 indicates U(k,k) == 0, Device memory |
| batchSize | Input | int | Number of matrices contained in the pointer array, batchSize >= 0, Host memory |

#### Constraint Description

- n >= 0 and batchSize >= 0
- lda >= max(1, n)
- When n == 0 or batchSize == 0, success is returned directly and the kernel is not launched
- When PivotArray != NULL, infoArray cannot be NULL
- PivotArray == NULL is valid (pivoting disabled, performing LU factorization without pivoting)

#### Return States for Invalid Parameters

| Return State | Trigger Condition |
|----------|----------|
| ACLBLAS_STATUS_HANDLE_IS_NULLPTR | handle == NULL. |
| ACLBLAS_STATUS_INVALID_VALUE | n < 0, batchSize < 0, or lda < max(1, n). When n > 0 and batchSize > 0, this state is also returned when Aarray == NULL, or when PivotArray != NULL and infoArray == NULL. |

handle is checked first; when the handle is valid, n, batchSize, and lda are checked in sequence. If n == 0 or batchSize == 0, success is returned before checking the matrix pointers.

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

int aclblasSgetrfBatchedTest(AclContext& ctx)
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
    constexpr int lda = 2;
    constexpr int batchSize = 1;
    constexpr size_t aSize = static_cast<size_t>(lda) * n * sizeof(float);
    constexpr size_t ipivSize = static_cast<size_t>(n) * batchSize * sizeof(int);
    constexpr size_t infoSize = sizeof(int);

    std::vector<float> hA = {4.0f, 2.0f,
                             1.0f, 3.0f};
    std::vector<int> hIpiv(n * batchSize, 0);
    std::vector<int> hInfo(batchSize, 0);

    void* rawA = nullptr;
    aclError aclRet;
    aclRet = aclrtMalloc(&rawA, aSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for A failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dAPtr(rawA, aclrtFree);

    void* rawIpiv = nullptr;
    aclRet = aclrtMalloc(&rawIpiv, ipivSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for ipiv failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dIpivPtr(rawIpiv, aclrtFree);

    void* rawInfo = nullptr;
    aclRet = aclrtMalloc(&rawInfo, infoSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for info failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dInfoPtr(rawInfo, aclrtFree);

    aclRet = aclrtMemcpy(dAPtr.get(), aSize, hA.data(), aSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for A failed. ERROR: %d\n", aclRet); return aclRet);

    float* hAPtrHost = static_cast<float*>(dAPtr.get());
    void* rawAPtrs = nullptr;
    aclRet = aclrtMalloc(&rawAPtrs, sizeof(float*), ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for APtrs failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dAPtrs(rawAPtrs, aclrtFree);

    aclRet = aclrtMemcpy(dAPtrs.get(), sizeof(float*), &hAPtrHost, sizeof(float*), ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for APtrs failed. ERROR: %d\n", aclRet); return aclRet);

    blasRet = aclblasSgetrfBatched(
        static_cast<aclblasHandle_t>(handlePtr.get()), n,
        static_cast<float* const*>(dAPtrs.get()), lda,
        static_cast<int*>(dIpivPtr.get()),
        static_cast<int*>(dInfoPtr.get()), batchSize);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSgetrfBatched failed. ERROR: %d\n", blasRet);
              return blasRet);

    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    aclRet = aclrtMemcpy(hIpiv.data(), ipivSize, dIpivPtr.get(), ipivSize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for ipiv failed. ERROR: %d\n", aclRet); return aclRet);

    aclRet = aclrtMemcpy(hInfo.data(), infoSize, dInfoPtr.get(), infoSize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for info failed. ERROR: %d\n", aclRet); return aclRet);

    LOG_PRINT("info[0] = %d\n", hInfo[0]);
    if (hInfo[0] == 0) {
        LOG_PRINT("ipiv = [%d, %d]\n", hIpiv[0], hIpiv[1]);
        LOG_PRINT("Success! Factorization completed.\n");
    } else {
        LOG_PRINT("Failed! U(%d,%d) is exactly zero.\n", hInfo[0], hInfo[0]);
    }

    LOG_PRINT("aclblasSgetrfBatched test passed\n");
    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasSgetrfBatchedTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasSgetrfBatchedTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

### aclblasCgetrfBatched

Performs LU factorization in place on a batch of column-major complex64 square matrices:

```text
P[i] * A[i] = L[i] * U[i],   i = 0, 1, ..., batchSize - 1
```

#### Product Support

- Ascend 950PR: supported (arch35)
- Atlas A2 / Atlas A3: not supported
- Ascend 310P: not supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasCgetrfBatched(
    aclblasHandle_t handle, int n, aclblasComplex *const Aarray[], int lda,
    int *PivotArray, int *infoArray, int batchSize)
```

#### Parameter and Boundary Description

| Parameter | Description |
|--------|------|
| handle | Valid ops-blas handle; a null handle returns `ACLBLAS_STATUS_HANDLE_IS_NULLPTR`. |
| n | Order of each matrix, required to be `n >= 0`. |
| Aarray | Array of matrix pointers on the Device; each element points to a column-major complex64 square matrix on the Device, with the factorization result written back in place. |
| lda | Leading dimension of the matrix, required to be `lda >= max(1, n)`; padding between columns is allowed. |
| PivotArray | Pivot output on the Device, with a capacity of `n * batchSize` `int` values, where pivot positions are 1-based; pivoting is not performed when `nullptr` is passed. |
| infoArray | Status output on the Device, with a capacity of `batchSize` `int` values; `infoArray[i] == 0` indicates success, and a positive value `k` indicates that the `k`-th diagonal pivot is zero. It is required in pivot mode; it can be `nullptr` in no-pivot mode. |
| batchSize | Number of batches, required to be `batchSize >= 0`. |

- When `n == 0` or `batchSize == 0`, success is returned directly after the handle and scalar parameter validation, without accessing the matrix, pivot, or status pointers.
- When `PivotArray != nullptr` and `infoArray == nullptr`, `ACLBLAS_STATUS_INVALID_VALUE` is returned.
- The matrices are stored in column-major order, and `Aarray[i][row + col * lda]` denotes the `(row, col)` element of the `i`-th matrix.
- The API is executed asynchronously; the stream bound to the handle must be synchronized before reading the matrix, pivots, or status.

For more complete test and example descriptions, see [CgetrfBatched Test Description](../../test/getrf_batched/cgetrf_batched/README_en.md).
