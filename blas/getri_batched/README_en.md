# GetriBatched Operator

## Operator Overview

The GetriBatched (batched matrix inversion) operator computes inverse matrices in batch for a batch of n x n square matrices that have completed LU factorization. It is a LAPACK-style batched inversion operator, supporting single-precision real-valued and single-precision complex inputs.

Mathematical expression:

```text
inv(A[i]) = inv(U[i]) * inv(L[i]) * P[i],   i = 0, 1, ..., batchSize - 1
```

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasSgetriBatched | Single-precision batched matrix inversion |
| aclblasCgetriBatched | Single-precision complex batched matrix inversion |

## Operator Execution APIs

### aclblasCgetriBatched

#### Product Support

| Product | Supported |
|------|----------|
| Ascend 950PR | Supported |
| Ascend 950DT | Not supported |
| Atlas A3 training products / Atlas A3 inference products | Not supported |
| Atlas A2 training products / Atlas A2 inference products | Not supported |

#### Function Prototype

```cpp
aclblasStatus_t aclblasCgetriBatched(
    aclblasHandle_t handle, int n,
    const aclblasComplex* const Aarray[], int lda,
    const int* PivotArray,
    aclblasComplex* const Carray[], int ldc,
    int* infoArray, int batchSize);
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| n | Input | int | Side length of each square matrix, n >= 0, Host memory |
| Aarray | Input | const aclblasComplex *const [] | Device-side pointer array; each element points to a column-major COMPLEX64 LU factor matrix |
| lda | Input | int | Leading dimension of the input matrices, lda >= max(1, n) |
| PivotArray | Input | const int* | Device-side n x batchSize 1-based pivot indices; can be nullptr, indicating no-pivot mode |
| Carray | Output | aclblasComplex *const [] | Device-side pointer array; each element points to an independent column-major inverse matrix output region |
| ldc | Input | int | Leading dimension of the output matrices, ldc >= max(1, n) |
| infoArray | Output | int* | Device-side array of length batchSize; info[i]=0 indicates success; info[i]=k>0 indicates U(k,k)==0, and the API still returns success |
| batchSize | Input | int | Number of matrices, batchSize >= 0 |

#### Constraint Description

- Before the invocation, the input must be the complex LU factorization result consistent with the n, lda, and batchSize of this API;
- Aarray[i] and Carray[i] must not overlap;
- After `n`, `batchSize`, `lda`, and `ldc` pass the structural parameter validation, success is returned directly when `n == 0` or `batchSize == 0`, without launching the kernel;
- PivotArray == nullptr is valid, indicating no-pivot LU;
- The API is executed asynchronously, and the stream bound to the handle must be synchronized before reading Carray/infoArray;
- When n >= 321, the blocked AIV+Cube path is adopted, and the intermediate real/imaginary planes are managed by the default workspace of the handle; the corresponding error code is returned when workspace allocation fails;
- The current implementation targets only the arch35 path of Ascend 950PR.

#### Invocation Example

The following function submits a 2 x 2, no-pivot complex LU inversion task. Before the invocation, the handle should be created and the stream bound, and on the Device prepare dLu of 4 COMPLEX64 elements, dInverse of 4 COMPLEX64 elements, dInfo of one int, as well as dInputArray and dOutputArray each holding one pointer. dLu must contain data that has completed LU factorization, and the input and output matrices use independent storage.

```cpp
#include <cstdio>

#include "acl/acl.h"
#include "cann_ops_blas.h"

aclblasStatus_t SubmitComplexInverseExample(
    aclblasHandle_t handle, const aclblasComplex* dLu, aclblasComplex* dInverse,
    const aclblasComplex** dInputArray, aclblasComplex** dOutputArray, int* dInfo)
{
    // The pointer array itself must also be located on the Device; the pointer values on the Host are copied there.
    const aclblasComplex* inputPointers[] = {dLu};
    aclblasComplex* outputPointers[] = {dInverse};
    aclError ret = aclrtMemcpy(
        dInputArray, sizeof(inputPointers), inputPointers, sizeof(inputPointers), ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) {
        std::fprintf(stderr, "copy input pointer array failed: %d\n", ret);
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    }
    ret = aclrtMemcpy(
        dOutputArray, sizeof(outputPointers), outputPointers, sizeof(outputPointers), ACL_MEMCPY_HOST_TO_DEVICE);
    if (ret != ACL_SUCCESS) {
        std::fprintf(stderr, "copy output pointer array failed: %d\n", ret);
        return ACLBLAS_STATUS_EXECUTION_FAILED;
    }
    // nullptr indicates no pivoting; n, lda, and ldc are all 2, and batchSize is 1.
    return aclblasCgetriBatched(handle, 2, dInputArray, 2, nullptr, dOutputArray, 2, dInfo, 1);
}
```

A successful return means the task has been submitted. Before reading the result, or reusing or releasing the Device memory above, the caller needs to synchronize the stream bound to the handle, and then copy dInfo and dInverse back to the Host for checking. The operator implementation itself does not perform stream synchronization.

#### Computation Paths

- n<8: SIMT processes the matrix per warp, reusing LU in UB, with each lane solving one column.
- 8<=n<=128: SIMD solves RHS columns in parallel on 64 vector lanes, using complex forward and backward substitution; for n<=32, 8/4/2 independent matrices are interleaved into the lanes according to size, and pivot permutation and zero-diagonal detection are completed in vector registers. The output staging of 65<=n<=96 uses the free region at the tail of the LU plane, reusing LU, diagonal reciprocals, singularity status, and the pre-generated pivot permutation for subsequent RHS column blocks; pivots are scanned first, saving the execution of the identity permutation when it is confirmed that no row swap is needed. For 65<=n<=72, the tail 1..8 columns are compacted into 8 floats per row, updating 8 rows at a time through block broadcast of the LU coefficients and RHS rows, and the output layout is restored after completion. n>64 uses vector transposition and DMA to write back the output, with synchronization between the SIMT status write-back and the SIMD transposition.
- 129<=n<=320: 64 columns of RHS reside in UB; for n<=256, LU factors are read in 16-column units, 8-column units for 257<=n<=288, and 4-column units for 289<=n<=320, completing forward and backward substitution within the same kernel. Each LU plane is rounded up in units of 64 floats, covering the access range of the last vector instruction.
- n>=321: with 64 rows as a block, the AIV moves the 64 columns of RHS and the triangular blocks into UB and solves using SIMD, and real-valued GEMM combinations of the Cube complete inter-block complex updates. Initialization, update merging, and output use DMA and vector operations.

The full-LU and sliced paths compute the first non-zero row of the RHS according to the actual pivot permutation, omitting the forward substitution updates of all-zero rows before it; this judgment applies to any valid pivot sequence.

All paths retain the column-major and independent matrix pointer semantics, computing according to the actual LU and pivot data, and do not require the matrices to have identical diagonals or identical batch data. For the self-test coverage scope, Release builds, and complete invocation performance statistics, see [Complex-Version Self-Test Description](../../test/getri_batched/cgetri_batched/README_en.md).

#### Build and Test

```bash
bash build.sh --pkg --soc=ascend950 --ops=cgetri_batched
bash build.sh --soc=ascend950 --ops=cgetri_batched --run
```

### aclblasSgetriBatched

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: not supported
- Atlas A2 training products / Atlas A2 inference products: not supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasSgetriBatched(aclblasHandle_t handle, int n, const float *const Aarray[], int lda, const int *PivotArray, float *const Carray[], int ldc, int *infoArray, int batchSize)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| n | Input | int | Number of rows and columns of each matrix Aarray[i] (side length of the square matrix), n >= 0, Host memory |
| Aarray | Input | const float *const [] (FP32) | Device-side pointer array, each element pointing to an already-LU-factorized n x n float matrix in Device memory (column-major), Device memory |
| lda | Input | int | Leading dimension of each matrix Aarray[i], lda >= max(1, n), Host memory |
| PivotArray | Input | const int* | Array of size n x batchSize, storing the pivot sequence of each matrix (from the output of aclblasSgetrfBatched), can be NULL, Device memory |
| Carray | Output | float *const [] (FP32) | Device-side pointer array, each element pointing to an n x n float matrix in Device memory (column-major), used to store the inverse matrix, Device memory |
| ldc | Input | int | Leading dimension of each matrix Carray[i], ldc >= max(1, n), Host memory |
| infoArray | Output | int* | Array of size batchSize, where infoArray[i] = 0 indicates a successful inversion; = k > 0 indicates U(k,k) == 0 (inversion failure), Device memory |
| batchSize | Input | int | Number of matrices contained in the pointer array, batchSize >= 0, Host memory |

#### Constraint Description

- n >= 0 and batchSize >= 0
- lda >= max(1, n) and ldc >= max(1, n)
- When n == 0 or batchSize == 0, success is returned directly and the kernel is not launched
- The memory space of Carray[i] must not overlap with that of Aarray[i]
- LU factorization must be completed using aclblasSgetrfBatched before the invocation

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

int aclblasSgetriBatchedTest(AclContext& ctx)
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
    constexpr int lda = n;
    constexpr int ldc = n;
    constexpr int batchSize = 1;
    constexpr size_t aSize = lda * n * sizeof(float);
    constexpr size_t cSize = ldc * n * sizeof(float);
    constexpr size_t pivotSize = n * sizeof(int);
    constexpr size_t infoSize = batchSize * sizeof(int);

    std::vector<float> hA = {1.0f, 0.0f, 0.0f, 1.0f};
    std::vector<float> hC(n * n, 0.0f);
    std::vector<int> hPivot = {1, 2};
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

    void* rawPivot = nullptr;
    aclRet = aclrtMalloc(&rawPivot, pivotSize, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for pivot failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> dPivotPtr(rawPivot, aclrtFree);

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

    aclRet = aclrtMemcpy(dPivotPtr.get(), pivotSize, hPivot.data(), pivotSize, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for pivot failed. ERROR: %d\n", aclRet); return aclRet);

    float* hAPtrHost = static_cast<float*>(dAPtr.get());
    float* hCPtrHost = static_cast<float*>(dCPtr.get());
    aclRet = aclrtMemcpy(dAPtrs.get(), sizeof(float*), &hAPtrHost, sizeof(float*), ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for APtrs failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(dCPtrs.get(), sizeof(float*), &hCPtrHost, sizeof(float*), ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for CPtrs failed. ERROR: %d\n", aclRet); return aclRet);

    blasRet = aclblasSgetriBatched(
        static_cast<aclblasHandle_t>(handlePtr.get()), n,
        reinterpret_cast<const float* const*>(dAPtrs.get()), lda,
        static_cast<const int*>(dPivotPtr.get()),
        reinterpret_cast<float* const*>(dCPtrs.get()), ldc,
        static_cast<int*>(dInfoPtr.get()), batchSize);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSgetriBatched failed. ERROR: %d\n", blasRet);
              return blasRet);

    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    aclRet = aclrtMemcpy(hC.data(), cSize, dCPtr.get(), cSize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy result failed. ERROR: %d\n", aclRet); return aclRet);

    aclRet = aclrtMemcpy(hInfo.data(), infoSize, dInfoPtr.get(), infoSize, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy info failed. ERROR: %d\n", aclRet); return aclRet);

    LOG_PRINT("info[0] = %d\n", hInfo[0]);
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            LOG_PRINT("C[%d][%d] = %f\n", i, j, hC[j * ldc + i]);
        }
    }

    LOG_PRINT("aclblasSgetriBatched test passed\n");
    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasSgetriBatchedTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasSgetriBatchedTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```
