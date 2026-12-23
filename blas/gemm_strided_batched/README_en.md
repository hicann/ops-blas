# GemmStridedBatched Operator

## Operator Overview

The GemmStridedBatched (Single-precision Strided Batched General Matrix Multiplication) operator implements single-precision floating-point batched matrix multiplication, performing GEMM operations on a batch of matrix triples (A_i, B_i, C_i) with consistent specifications and locating the sub-matrix of each batch through a fixed stride. The core operation is C_i = alpha \* op(A_i) \* op(B_i) + beta * C_i.

Mathematical expression:

```text
C_i = alpha * op(A_i) * op(B_i) + beta * C_i,   i = 0, 1, ..., batchCount-1

*where:*
  A_i = A + i * strideA   (*A is the start address of batch 0, and strideA is the element offset between adjacent batches*)
  B_i = B + i * strideB
  C_i = C + i * strideC
  *A strideA/strideB of 0 means the input matrix is broadcast across batches; the batch output regions of C generally must not overlap. aclblasCgemmStridedBatched of Atlas A2/A3 (arch22) additionally supports strideC=0 with batchCount>1, updating the same C sequentially; see the constraint descriptions of other architectures for their overlap restrictions.*

  op(X) = X       *when trans = ACLBLAS_OP_N*
  op(X) = X^T     *when trans = ACLBLAS_OP_T*
  op(X) = X^H     *when trans = ACLBLAS_OP_C* (X^H == X^T *for real-valued FP32*)
```

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| [aclblasSgemmStridedBatched](#aclblassgemmstridedbatched) | Single-precision floating-point batched matrix multiplication (FP32) |
| [aclblasCgemmStridedBatched](#aclblascgemmstridedbatched) | Single-precision complex batched matrix multiplication (COMPLEX64), supporting transposition and conjugate transposition |

## Operator Execution APIs

### aclblasSgemmStridedBatched

#### Product Support

| Product | Implementation Support | Verification Status |
|---|---|---|
| Ascend 950PR / Ascend 950DT | Supported (arch35) | Original implementation retained |
| Atlas A3 training/inference series (including Atlas 800I A3) | Supported (arch22) | Ascend910_9382: all 1312 test items and 200 performance items passed |
| Atlas A2 training/inference series (including Atlas 800I A2) | Supported (arch22) | Ascend910B3: all 1312 test items and 200 performance items passed |

> aclblasSgemmStridedBatched on Ascend 950PR/Ascend 950DT depends on CANN asc-devkit >= 9.1 (`ASC_DEVKIT_MAJOR >= 9 && ASC_DEVKIT_MINOR >= 1`). On versions earlier than that, this operator is skipped during compilation and running.

#### Function Prototype

```cpp
aclblasStatus_t aclblasSgemmStridedBatched(aclblasHandle_t handle, aclblasOperation_t transA, aclblasOperation_t transB, int m, int n, int k, const float* alpha, const float* A, int lda, int64_t strideA, const float* B, int ldb, int64_t strideB, const float* beta, float* C, int ldc, int64_t strideC, int batchCount)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| transA | Input | aclblasOperation_t | Operation type on matrix A: ACLBLAS_OP_N (no transposition), ACLBLAS_OP_T (transposition), ACLBLAS_OP_C (conjugate transposition, equivalent to T for real-valued FP32), Host memory |
| transB | Input | aclblasOperation_t | Operation type on matrix B (values the same as transA), Host memory |
| m | Input | int | Number of rows of op(A_i) and C_i, m >= 0, Host memory |
| n | Input | int | Number of columns of op(B_i) and C_i, n >= 0, Host memory |
| k | Input | int | Number of columns of op(A_i) and number of rows of op(B_i), k >= 0, Host memory |
| alpha | Input | const float* (FP32) | Host pointer to scalar alpha, shared by all batches, cannot be nullptr, Host memory |
| A | Input | const float* (FP32) | Device memory start address of matrix A of batch 0, stored in column-major order, Device memory |
| lda | Input | int | Leading dimension of matrix A. lda >= max(1, m) when transA=N, and lda >= max(1, k) when transA=T/C, Host memory |
| strideA | Input | int64_t | Start element offset of A between two adjacent batches (counted in elements, not bytes). 0 is allowed (indicating that A is broadcast across all batches), Host memory |
| B | Input | const float* (FP32) | Device memory start address of matrix B of batch 0, stored in column-major order, Device memory |
| ldb | Input | int | Leading dimension of matrix B. ldb >= max(1, k) when transB=N, and ldb >= max(1, n) when transB=T/C, Host memory |
| strideB | Input | int64_t | Start element offset of B between two adjacent batches (counted in elements, not bytes). 0 is allowed (indicating that B is broadcast across all batches), Host memory |
| beta | Input | const float* (FP32) | Host pointer to scalar beta, shared by all batches, cannot be nullptr, Host memory |
| C | Input/Output | float* (FP32) | Device memory start address of matrix C of batch 0, stored in column-major order, read and written in place, Device memory |
| ldc | Input | int | Leading dimension of matrix C, ldc >= max(1, m), Host memory |
| strideC | Input | int64_t | Start element offset of C between two adjacent batches (counted in elements, not bytes), Host memory |
| batchCount | Input | int | Number of batches, batchCount >= 0, Host memory |

#### Constraint Description

- handle cannot be nullptr; otherwise, `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` is returned
- transA and transB must be within {ACLBLAS_OP_N, ACLBLAS_OP_T, ACLBLAS_OP_C}; an invalid value returns `ACLBLAS_STATUS_INVALID_ENUM` on Arch22 and `ACLBLAS_STATUS_INVALID_VALUE` on Arch35
- m >= 0, n >= 0, k >= 0, batchCount >= 0
- alpha and beta cannot be nullptr
- lda >= max(1, m) when transA=N; lda >= max(1, k) when transA=T/C
- ldb >= max(1, k) when transB=N; ldb >= max(1, n) when transB=T/C
- ldc >= max(1, m)
- When k > 0 (and m>0, n>0, batchCount>0), A and B cannot be nullptr
- When m>0, n>0, and batchCount>0, the arch22 implementation requires C to be non-nullptr (beta=0 only exempts reading the old C, and the output is still written to C); the arch35 implementation requires C to be non-nullptr when k>0 (regardless of the beta value), and it also cannot be nullptr when beta!=0. C can be nullptr only when k==0 and beta==0 (in which case there is no output to write)
- All matrices are stored in column-major order, and the lda/ldb/ldc semantics follow the NETLIB/CBLAS BLAS standard
- strideA/strideB have no enforced upper-bound validation, and 0 is allowed (indicating that the corresponding matrix is broadcast and reused across all batches); the caller must ensure that the sub-matrices of each batch do not access device memory out of bounds under the declared shape/ld/stride
- When strideC == 0 and batchCount > 1, each batch writes to the same C region, with write overwrite/race conditions and undefined semantics, which the caller is responsible for avoiding
- When m == 0, n == 0, or batchCount == 0, no computation is performed and `ACLBLAS_STATUS_SUCCESS` is returned directly
- When k == 0 or alpha == 0 (k>0), the matrix multiplication is skipped and C_i = beta * C_i is executed batch by batch (set to zero when beta==0, unchanged when beta==1)

#### Accuracy Verification

The `MIXED_TOLERANCE` mixed tolerance policy is adopted (aligned with the [open-source accuracy standard for ecosystem operators](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md) §2.1):

| Data Type | rtol | atol | required_matched_ratio | max_abs_error_limit |
|----------|------|------|----------------------|-------------------|
| FLOAT32 | 2^-10 (9.77e-4) | 2^-16 (1.53e-5) | 0.99 | 1e-2 or 32·ULP |

ULP (Unit in the Last Place) denotes the spacing between a given floating-point number and the adjacent representable value.
`max_abs_error_limit` is computed element by element for the output: the error upper limit of the `i`-th element is
`max(1e-2, 32 * ULP(abs(golden[i])))`. Accuracy verification must satisfy the following conditions simultaneously:

- At least 99% of the output elements satisfy `abs(actual[i] - golden[i]) <= atol + rtol * abs(golden[i])`.
- All output elements satisfy `abs(actual[i] - golden[i]) <= max_abs_error_limit[i]`.

Therefore, even if `required_matched_ratio` has reached 0.99 or 1.0, the test case still fails verification as long as any element exceeds the corresponding
`max_abs_error_limit`. When `golden[i]` is close to 0, the fixed limit of `1e-2`
plays the main role. When designing test cases with large scaling factors `alpha` or `beta`, the amplification effect of absolute errors must also be considered.

When k == 0 or alpha == 0 (k>0), the matrix multiplication is skipped and C_i = beta * C_i is executed batch by batch, and the result should be bit-exact.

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

    struct BlasHandleDeleter {
        void operator()(aclblasHandle_t h) const { aclblasDestroy(h); }
    };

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

int aclblasSgemmStridedBatchedTest(AclContext& ctx)
{
    aclrtStream stream = ctx.Stream();

    // 1. Create the ops-blas handle
    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasCreate failed. ERROR: %d\n", blasRet);
              return blasRet);
    std::unique_ptr<std::remove_pointer<aclblasHandle_t>::type, BlasHandleDeleter> handlePtr(rawHandle);

    blasRet = aclblasSetStream(handlePtr.get(), stream);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, LOG_PRINT("aclblasSetStream failed. ERROR: %d\n", blasRet);
              return blasRet);

    // 2. Prepare Host data: batchCount=2, m=n=k=4, transA/transB=N, alpha=1.0, beta=0.0
    constexpr int m = 4;
    constexpr int n = 4;
    constexpr int k = 4;
    constexpr int lda = 4;
    constexpr int ldb = 4;
    constexpr int ldc = 4;
    constexpr int64_t strideA = static_cast<int64_t>(m) * k;
    constexpr int64_t strideB = static_cast<int64_t>(k) * n;
    constexpr int64_t strideC = static_cast<int64_t>(m) * n;
    constexpr int batchCount = 2;
    float alpha = 1.0f;
    float beta = 0.0f;

    std::vector<float> hA(static_cast<size_t>(strideA) * batchCount, 0.0f);
    std::vector<float> hB(static_cast<size_t>(strideB) * batchCount, 0.0f);
    std::vector<float> hC(static_cast<size_t>(strideC) * batchCount, 0.0f);
    for (int b = 0; b < batchCount; ++b) {
        for (int i = 0; i < m * k; ++i) {
            hA[static_cast<size_t>(b) * strideA + i] = static_cast<float>(i + b + 1);
        }
        for (int i = 0; i < k * n; ++i) {
            hB[static_cast<size_t>(b) * strideB + i] = static_cast<float>(i + b + 1);
        }
    }

    // 3. Allocate Device memory and copy data
    size_t aBytes = hA.size() * sizeof(float);
    size_t bBytes = hB.size() * sizeof(float);
    size_t cBytes = hC.size() * sizeof(float);

    void* rawA = nullptr;
    auto aclRet = aclrtMalloc(&rawA, aBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for A failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> aDevicePtr(rawA, aclrtFree);

    void* rawB = nullptr;
    aclRet = aclrtMalloc(&rawB, bBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for B failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> bDevicePtr(rawB, aclrtFree);

    void* rawC = nullptr;
    aclRet = aclrtMalloc(&rawC, cBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMalloc for C failed. ERROR: %d\n", aclRet); return aclRet);
    std::unique_ptr<void, aclError (*)(void*)> cDevicePtr(rawC, aclrtFree);

    aclRet = aclrtMemcpy(aDevicePtr.get(), aBytes, hA.data(), aBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for A failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(bDevicePtr.get(), bBytes, hB.data(), bBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for B failed. ERROR: %d\n", aclRet); return aclRet);
    aclRet = aclrtMemcpy(cDevicePtr.get(), cBytes, hC.data(), cBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtMemcpy for C failed. ERROR: %d\n", aclRet); return aclRet);

    // 4. Invoke aclblasSgemmStridedBatched (alpha/beta are Host pointers)
    blasRet = aclblasSgemmStridedBatched(
        static_cast<aclblasHandle_t>(handlePtr.get()), ACLBLAS_OP_N, ACLBLAS_OP_N, m, n, k, &alpha,
        static_cast<float*>(aDevicePtr.get()), lda, strideA, static_cast<float*>(bDevicePtr.get()), ldb, strideB,
        &beta, static_cast<float*>(cDevicePtr.get()), ldc, strideC, batchCount);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS,
              LOG_PRINT("aclblasSgemmStridedBatched failed. ERROR: %d\n", blasRet); return blasRet);

    // 5. Synchronize and wait for the task execution to complete
    aclRet = aclrtSynchronizeStream(stream);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("aclrtSynchronizeStream failed. ERROR: %d\n", aclRet); return aclRet);

    // 6. Copy the result from the Device back to the Host and print it
    aclRet = aclrtMemcpy(hC.data(), cBytes, cDevicePtr.get(), cBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, LOG_PRINT("copy result from device to host failed. ERROR: %d\n", aclRet);
              return aclRet);
    for (int b = 0; b < batchCount; ++b) {
        LOG_PRINT("batch %d result:\n", b);
        for (int row = 0; row < m; ++row) {
            for (int col = 0; col < n; ++col) {
                size_t idx = static_cast<size_t>(b) * strideC + static_cast<size_t>(col) * ldc + row;
                LOG_PRINT("%.1f ", hC[idx]);
            }
            LOG_PRINT("\n");
        }
    }

    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasSgemmStridedBatchedTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, LOG_PRINT("aclblasSgemmStridedBatchedTest failed. ERROR: %d\n", ret); return ret);
    return 0;
}
```

### aclblasCgemmStridedBatched

#### Product Support

- Ascend 950PR / Ascend 950DT: supported (arch35)
- Atlas A3 training products / Atlas A3 inference products: supported (arch22)
- Atlas A2 training products / Atlas A2 inference products: supported (arch22)

> aclblasCgemmStridedBatched on Ascend 950PR/Ascend 950DT depends on CANN asc-devkit >= 9.1 (`ASC_DEVKIT_MAJOR >= 9 && ASC_DEVKIT_MINOR >= 1`). On versions earlier than that, this operator is skipped during compilation and running.

#### Function Prototype

```cpp
aclblasStatus_t aclblasCgemmStridedBatched(aclblasHandle_t handle, aclblasOperation_t transA, aclblasOperation_t transB, int m, int n, int k, const aclblasComplex* alpha, const aclblasComplex* A, int lda, int64_t strideA, const aclblasComplex* B, int ldb, int64_t strideB, const aclblasComplex* beta, aclblasComplex* C, int ldc, int64_t strideC, int batchCount)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| transA | Input | aclblasOperation_t | Operation type on matrix A: ACLBLAS_OP_N (no transposition), ACLBLAS_OP_T (transposition), ACLBLAS_OP_C (conjugate transposition), Host memory |
| transB | Input | aclblasOperation_t | Operation type on matrix B (values the same as transA), Host memory |
| m | Input | int | Number of rows of op(A_i) and C_i, m >= 0, Host memory |
| n | Input | int | Number of columns of op(B_i) and C_i, n >= 0, Host memory |
| k | Input | int | Number of columns of op(A_i) and number of rows of op(B_i), k >= 0, Host memory |
| alpha | Input | const aclblasComplex* | Host pointer to scalar alpha, shared by all batches, cannot be nullptr, Host memory |
| A | Input | const aclblasComplex* | Device memory start address of matrix A of batch 0, Complex64, stored in column-major order, Device memory |
| lda | Input | int | Leading dimension of matrix A. lda >= max(1, m) when transA=N, and lda >= max(1, k) when transA=T/C, Host memory |
| strideA | Input | int64_t | Start element offset of A between two adjacent batches (counted in complex elements, not bytes). 0 is allowed (indicating that A is broadcast across all batches), Host memory |
| B | Input | const aclblasComplex* | Device memory start address of matrix B of batch 0, Complex64, stored in column-major order, Device memory |
| ldb | Input | int | Leading dimension of matrix B. ldb >= max(1, k) when transB=N, and ldb >= max(1, n) when transB=T/C, Host memory |
| strideB | Input | int64_t | Start element offset of B between two adjacent batches (counted in complex elements, not bytes). 0 is allowed (indicating that B is broadcast across all batches), Host memory |
| beta | Input | const aclblasComplex* | Host pointer to scalar beta, shared by all batches, cannot be nullptr, Host memory |
| C | Input/Output | aclblasComplex* | Device memory start address of matrix C of batch 0, Complex64, stored in column-major order, read and written in place, Device memory |
| ldc | Input | int | Leading dimension of matrix C, ldc >= max(1, m), Host memory |
| strideC | Input | int64_t | Start element offset of C between two adjacent batches (counted in complex elements, not bytes), Host memory |
| batchCount | Input | int | Number of batches, batchCount >= 0, Host memory |

#### Constraint Description for Ascend 950PR / 950DT (arch35)

- handle cannot be nullptr; otherwise, `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` is returned
- transA and transB must be within {ACLBLAS_OP_N, ACLBLAS_OP_T, ACLBLAS_OP_C}
- m >= 0, n >= 0, k >= 0, batchCount >= 0
- alpha and beta cannot be nullptr
- lda >= max(1, m) when transA=N; lda >= max(1, k) when transA=T/C
- ldb >= max(1, k) when transB=N; ldb >= max(1, n) when transB=T/C
- ldc >= max(1, m)
- A and B cannot be nullptr for non-empty computation with k > 0
- C cannot be nullptr for non-empty computation
- All matrices are stored in column-major order, and the lda/ldb/ldc semantics follow the NETLIB/CBLAS BLAS standard
- strideA and strideB can be 0, indicating that the corresponding matrix is broadcast and reused across all batches; the caller must ensure that the sub-matrices of each batch do not access device memory out of bounds under the declared shape, leading dimension, and stride
- When strideC == 0 and batchCount > 1, or when other output batch storage regions overlap, the execution semantics are undefined
- When m == 0, n == 0, or batchCount == 0, no computation is performed and `ACLBLAS_STATUS_SUCCESS` is returned directly
- When k == 0 or alpha == (0, 0), the matrix multiplication is skipped and C_i = beta * C_i is executed batch by batch
- When beta == (0, 0), the original C is not read, and the caller does not need to initialize the logical output region
- The kernel is executed asynchronously on the handle stream, and the stream must be synchronized before reading the result

#### Constraint Description for Atlas A2/A3 (arch22)

Each matrix is stored in column-major order, and strides are counted in complex elements. Batch `i` uses `A + i*strideA`,
`B + i*strideB`, and `C + i*strideC`. `N`, `T`, and `C` denote no transposition, transposition, and
conjugate transposition respectively; each batch executes `C = alpha*op(A)*op(B) + beta*C`.

`strideA` and `strideB` can be 0 to reuse the input matrices. When `strideC=0` and `batchCount>1`,
each batch updates the same C sequentially (the result of the previous batch is read when beta is non-zero). The caller must ensure that the device memory ranges corresponding to the matrices and strides are valid,
and that `C` does not overlap with `A` or `B`.

When `m`, `n`, `k`, or `batchCount` is 0, the call is valid and returns success directly; when `alpha=0`,
`A` and `B` are not read; when `beta=0`, the original `C` is not read. `alpha` and `beta` always require valid
Host pointers, and non-empty computation requires a valid Device `C` pointer. Invalid enumerations, negative dimensions, and parameters not satisfying
`lda >= max(1, transa==N ? m : k)`, `ldb >= max(1, transb==N ? k : n)`, or
`ldc >= max(1,m)` return `ACLBLAS_STATUS_INVALID_VALUE`.

The API is asynchronously submitted to the stream bound through `aclblasSetStream`; this stream should be synchronized before reading the output.
Large matrices use the workspace of the handle, and the library-managed workspace expands on demand; if the
workspace provided by the caller is insufficient, `ACLBLAS_STATUS_ALLOC_FAILED` is returned.

#### Accuracy Verification for Ascend 950PR / 950DT (arch35)

The real and imaginary parts each adopt the `MIXED_TOLERANCE` mixed tolerance policy:

| Data Type | rtol | atol | required_matched_ratio | max_abs_error_limit |
|----------|------|------|----------------------|-------------------|
| COMPLEX64 | 2^-10 (9.77e-4) | 2^-16 (1.53e-5) | 0.99 | 1e-2 or 32·ULP |

`EXACT` bit-exact verification is used when alpha == (0, 0).

#### Invocation Example

The sample code is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

The following snippet assumes that ACL has been initialized, a stream has been created and bound, and the Device storage of A, B, and C has been allocated:

```cpp
aclblasComplex alpha{1.0f, 0.0f};
aclblasComplex beta{0.0f, 0.0f};
const int m = 256;
const int n = 256;
const int k = 256;
const int batchCount = 32;
aclblasStatus_t status = aclblasCgemmStridedBatched(
    handle, ACLBLAS_OP_N, ACLBLAS_OP_N, m, n, k,
    &alpha, deviceA, m, static_cast<int64_t>(m) * k,
    deviceB, k, static_cast<int64_t>(k) * n,
    &beta, deviceC, m, static_cast<int64_t>(m) * n, batchCount);
```

## Implementation and Self-Test of Atlas A2/A3 (arch22)

The implementation is located in `arch22/`, using direct invocation of CANN 9.1.0 Ascend C kernels and sharing the preceding public API.
All kernels are submitted to the stream bound to the handle; the Host does not read matrix contents, nor does it synchronize the device in normal invocations.

- Small matrices with a multiplication-accumulation scale not exceeding 4096 and batchCount less than 32, and scale-only scenarios use AIV; `beta=0` does not read the old C, and `alpha=0`/`k=0` does not compute the matrix multiplication.
- General matrices use the FP32 Cube Matmul with HF32 disabled; column-major order is handled through `C^T = op(B)^T op(A)^T`.
- 8³ batched matrices with NN, compact layout, and alpha=1/beta=0 use AIV Gather/FMA; 16³/32³ large batches use static Batch Matmul, and small batches use independent Cube scheduling.
- 8³ uses 32-batch grouping when batchCount is at least 512 to reduce repeated Gather initialization; smaller batches retain the original grouping. The extreme-value fallback retains the full 48-bit product and performs a single FP32 rounding, avoiding exceeding the ULP error bound upon cancellation.
- The AIV branch of Batch Matmul detects extreme inputs in parallel and performs the scaling fallback after the corresponding Cube completes, preserving the Netlib overflow semantics.
- The output is tiled in 128×128 blocks, and the batch is included in the task numbering; K is accumulated in segments when it exceeds 4096.
- `alpha=1,beta=0` writes C directly; other scenarios group and process batches according to the workspace capacity, and then AIV merges alpha/beta. When a single matrix does not fit, it is sliced by columns.
- The workspace must hold at least one column of FP32 temporary output aligned to 8 elements. When this is not satisfied, `ACLBLAS_STATUS_ALLOC_FAILED` is returned; the caller can provide space using `aclblasSetWorkspace`.
- Outputs of positive size must provide a writable Device C pointer. Matrix padding and batch gaps remain unchanged; a negative stride returns an invalid parameter.

In an Ascend Linux environment with Netlib BLAS, LAPACK, and GTest installed, execute from the repository root directory:

```bash
source /usr/local/Ascend/cann/set_env.sh
# When CANN is installed in another directory, use the actual installation path instead: source ${install_path}/cann/set_env.sh
bash build.sh --soc=ascend910b3 --ops=gemm_strided_batched
# Default smoke test: the first 50 CSV cases and 3 independent API checks
build/test/gemm_strided_batched/gemm_strided_batched_test
# Full acceptance: explicitly enable the full CSV and supplementary regression, and then filter by accuracy/performance
GSB_FULL_TEST=1 build/test/gemm_strided_batched/gemm_strided_batched_test --gtest_filter='*-*TC_PF*'
GSB_FULL_TEST=1 build/test/gemm_strided_batched/gemm_strided_batched_test --gtest_filter='*TC_PF*'
```

A3 is recompiled and re-verified with parameters such as `--soc=ascend910_9382` matching the actual device. The test supports overriding the device number through the
`ASCEND_DEVICE_ID` environment variable.

`test/gemm_strided_batched/arch22/` retains the full `gemm_strided_batched_test.csv` (1000 accuracy and 200 performance cases) and additional regression CSVs.
By default, only `gemm_strided_batched_smoke.csv` is loaded, whose content is the header of the full CSV and the first 50 cases, for pipeline smoke testing; after the full CSV is updated, these 50 records must be synchronized.
When `GSB_FULL_TEST=1` is set, the full task CSV and `gemm_strided_batched_regression.csv` are loaded. Both modes retain the independent API checks; passing the smoke test cannot replace full accuracy and performance acceptance.
The additional regression covers cross-K segmentation, NaN/Inf short-circuit, unaligned padding/broadcast, small-matrix batch tails, extreme values, NaN/Inf, and 32 cases each for uniform and normal distributions.
The normal regression cases generate A/B/C using a fixed-seed `std::normal_distribution`, with means in [-5,5] and standard deviations in [0.1,2].
The full mode contains 1313 test items in total, including 110 additional regressions and 3 independent API checks (null handle, negative stride, and an invalid golden transposition enumeration). Among them, 7 additional regressions cover 32-batch grouping boundaries, tail batches, loops, and special values.
Large transposed B is first organized into a contiguous layout in the CPU reference phase, and then the same Netlib SGEMM is invoked; 90 bitwise consistency checks have been performed against the original invocation.
Each case outputs matched_ratio and max_abs_error, and checks element by element that data outside the output region is not modified.

Performance cases warm up 20 times first, then surround 200 invocations with stream events, outputting `[PERF] ... avg_ms=... samples=200 warmup=20`.
This timing includes the kernel sequence of the entire API submission and submission gaps, excluding Host data preparation, copying, and CPU golden computation.
Performance replay requires the case to be `alpha=1,beta=0`; the GTest success status must also be checked.
A3 measurements cannot replace the A2/910B3 performance acceptance required by the task specification.
