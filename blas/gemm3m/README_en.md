# Gemm3m Operator

## Operator Overview

`aclblasSgemm3m` accumulates the matrix products of three groups of FP32 real-valued matrices from the merged input into a single FP32 matrix C within one kernel invocation, and adds beta*C on top. It directly implements the three real-valued GEMM formulas given below; this API does not accept complex matrices, nor does it return the real and imaginary parts of a complex matrix. If it is used in a complex 3M flow, the caller is responsible for constructing each real-valued input and reassembling the required output. All matrices are FP32 (float) and column-major.

Mathematical expression:

```text
C = alpha * (op(A1)*op(B1) + op(A2)*op(B2) + op(A3)*op(B3)) + beta * C
```

op(X) is ACLBLAS_OP_N (no transposition), ACLBLAS_OP_T (transposition), or ACLBLAS_OP_C (conjugate transposition, equivalent to T for real-valued matrices); A contains A1/A2/A3 concatenated along the K dimension, sharing transA and lda; B contains B1/B2/B3 stacked along the K dimension, sharing transB and ldb.

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasSgemm3m | Single-precision (FP32) 3M-method matrix multiplication, computing the weighted sum of three groups of real-valued GEMMs |
| aclblasCgemm3m | Single-precision complex (COMPLEX64) general matrix multiplication, using three real-valued matrix multiplications |

## Operator Execution APIs

### aclblasCgemm3m (Atlas A2/A3)

Atlas A2/A3 (arch22) supports `aclblasCgemm3m`. Matrices A, B, and C are column-major COMPLEX64, computing
`C = alpha * op(A) * op(B) + beta * C`, and all nine combinations of N/T/C are supported. An invalid transposition enumeration returns
`ACLBLAS_STATUS_INVALID_ENUM`.

#### Function Prototype

```cpp
aclblasStatus_t aclblasCgemm3m(
    aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb,
    int m, int n, int k, const aclblasComplex* alpha, const aclblasComplex* A,
    int lda, const aclblasComplex* B, int ldb, const aclblasComplex* beta,
    aclblasComplex* C, int ldc);
```

#### Constraint Description

- alpha/beta reside on the Host and cannot be nullptr; A/B/C reside on the Device, and the leading dimension constraints are the same as those of Cgemm
- An invalid transa/transb enumeration returns `ACLBLAS_STATUS_INVALID_ENUM`; negative dimensions, invalid leading dimensions, or null scalar pointers return
  `ACLBLAS_STATUS_INVALID_VALUE`; a null handle returns `ACLBLAS_STATUS_HANDLE_IS_NULLPTR`
- m=0/n=0 returns SUCCESS without writing C; k=0/alpha=0 only performs beta*C, allowing A/B to be null; when m,n>0, C must be non-null

For the complete parameter description and implementation path, see [aclblasCgemm3m API Description](../gemm/README_en.md#aclblascgemm3m). For the accuracy and performance self-verification scope, see
[Atlas A2/A3 Self-Verification Description](../../test/gemm3m/cgemm3m/arch22/README_en.md).

### aclblasSgemm3m

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: not supported
- Atlas A2 training products / Atlas A2 inference products: not supported

> sgemm3m on Ascend 950PR/Ascend 950DT depends on CANN asc-devkit >= 9.1 (`ASC_DEVKIT_MAJOR >= 9 && ASC_DEVKIT_MINOR >= 1`). On versions earlier than that, this operator is skipped during compilation and running.

#### Function Prototype

```cpp
aclblasStatus_t aclblasSgemm3m(
    aclblasHandle_t handle, aclblasOperation_t transA, aclblasOperation_t transB, int m, int n, int k,
    const float* alpha, const float* A, int lda,
    const float* B, int ldb,
    const float* beta, float* C, int ldc)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle | Context handle of the ops-blas library, carrying the stream, Host memory |
| transA | Input | aclblasOperation_t | Operation type on A: ACLBLAS_OP_N (no transposition), ACLBLAS_OP_T (transposition), ACLBLAS_OP_C (conjugate transposition, equivalent to T for real values), Host memory |
| transB | Input | aclblasOperation_t | Operation type on B (same as transA), Host memory |
| m | Input | int | Number of rows of op(Ai) and C, M >= 0, Host memory |
| n | Input | int | Number of columns of op(Bi) and C, N >= 0, Host memory |
| k | Input | int | Number of columns of op(Ai) / number of rows of op(Bi) (a single sub-matrix), K >= 0, Host memory |
| alpha | Input | const float* (FP32) | Pointer to scalar alpha, Host memory |
| A | Input | const float* (FP32) | Device memory pointer to merged matrix A, containing A1/A2/A3 concatenated along the K dimension. It is M×(3K) with lda>=M when transA=N, and (3K)×M with lda>=3K when transA=T/C, column-major, Device memory |
| lda | Input | int | Leading dimension of A (column-major), Host memory |
| B | Input | const float* (FP32) | Device memory pointer to merged matrix B, containing B1/B2/B3 stacked along the K dimension. It is (3K)×N with ldb>=3K when transB=N, and N×(3K) with ldb>=N when transB=T/C, column-major, Device memory |
| ldb | Input | int | Leading dimension of B (column-major), Host memory |
| beta | Input | const float* (FP32) | Pointer to scalar beta, Host memory |
| C | Input/Output | float* (FP32) | Device memory pointer to matrix C, M×N, column-major, Device memory |
| ldc | Input | int | Leading dimension of C (column-major), ldc >= max(1, m), Host memory |

#### Constraint Description

- m, n, k >= 0
- handle, alpha, and beta cannot be nullptr
- lda >= max(1, m) when transA=N; lda >= max(1, 3*k) when transA=T/C
- ldb >= max(1, 3*k) when transB=N; ldb >= max(1, n) when transB=T/C
- ldc >= max(1, m)
- When m>0, n>0, k>0, and alpha!=0, A and B cannot be nullptr
- Unlike gemm (where C can be nullptr only when k == 0 and beta == 0), gemm3m requires C to be non-nullptr whenever m>0 and n>0, regardless of the values of beta and k
- Only the FP32 data type is supported
- When `m>0`, `n>0`, `k>0`, `alpha!=0`, and (`alpha!=1` or `beta!=0`), a handle workspace of at least `m*n*sizeof(float)` bytes is required; `ACLBLAS_STATUS_EXECUTION_FAILED` is returned when the capacity is insufficient
- `aclblasCreate` provides a 32 MiB workspace by default. When the capacity is insufficient, a larger Device buffer can be configured through `aclblasSetWorkspace`.
- transA=C (conjugate transposition) is equivalent to transA=T for real-valued matrices

Edge case handling:

- When m == 0 or n == 0, ACLBLAS_STATUS_SUCCESS is returned directly and the computation is not executed
- When k == 0 or alpha == 0, the matrix multiplication is skipped and C = beta * C is executed (C is set to zero when beta == 0, unchanged when beta == 1, and scaled element-wise for other values)
- When beta == 0.0f, C is not read and does not need to be initialized before the invocation (but the C pointer itself still cannot be nullptr)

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
    int32_t deviceId_;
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
    void operator()(void* handle) const
    {
        if (handle != nullptr) {
            aclblasDestroy(static_cast<aclblasHandle_t>(handle));
        }
    }
};

// Helper: allocate device memory and copy host data in. Returns nullptr on failure.
static void* MallocAndCopy(const void* hData, size_t bytes)
{
    void* dPtr = nullptr;
    auto ret = aclrtMalloc(&dPtr, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, return nullptr);
    ret = aclrtMemcpy(dPtr, bytes, hData, bytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ACL_SUCCESS, aclrtFree(dPtr); return nullptr);
    return dPtr;
}

int aclblasSgemm3mTest(AclContext& ctx)
{
    // C = alpha * (A1*B1 + A2*B2 + A3*B3) + beta * C, column-major, FP32.
    // M=N=K=2, transA=N, transB=N, alpha=1.0, beta=0.0.
    // A is M×(3K) = 2×6 column-major; B is (3K)×N = 6×2 column-major.
    constexpr int m = 2;
    constexpr int n = 2;
    constexpr int k = 2;
    constexpr int lda = m;      // transA=N: lda >= M
    constexpr int ldb = 3 * k;  // transB=N: ldb >= 3K
    constexpr int ldc = m;
    float alpha = 1.0f;
    float beta = 0.0f;

    // Column-major storage. A = [A1 | A2 | A3] concatenated along columns.
    // A1 = A2 = identity (2×2), A3 = zeros (2×2).
    // A layout (2×6, col-major, lda=2): col0-1=A1, col2-3=A2, col4-5=A3.
    std::vector<float> hA(static_cast<size_t>(lda) * 3 * k, 0.0f);
    // A1: identity at columns 0-1
    hA[0] = 1.0f; hA[1] = 0.0f;  // col 0
    hA[2] = 0.0f; hA[3] = 1.0f;  // col 1
    // A2: identity at columns 2-3
    hA[4] = 1.0f; hA[5] = 0.0f;  // col 2
    hA[6] = 0.0f; hA[7] = 1.0f;  // col 3
    // A3: zeros at columns 4-5 (already zero)

    // B = [B1; B2; B3] stacked along rows.
    // B1 = [[1,2],[3,4]], B2 = ones (2×2), B3 = zeros (2×2).
    // B layout (6×2, col-major, ldb=6): rows 0-1=B1, rows 2-3=B2, rows 4-5=B3.
    std::vector<float> hB(static_cast<size_t>(ldb) * n, 0.0f);
    // col 0: [1, 3, 1, 1, 0, 0]
    hB[0] = 1.0f; hB[1] = 3.0f;  // B1 col 0
    hB[2] = 1.0f; hB[3] = 1.0f;  // B2 col 0
    // col 1: [2, 4, 1, 1, 0, 0]
    hB[6] = 2.0f; hB[7] = 4.0f;  // B1 col 1
    hB[8] = 1.0f; hB[9] = 1.0f;  // B2 col 1

    std::vector<float> hC(static_cast<size_t>(ldc) * n, 0.0f);
    const size_t aBytes = static_cast<size_t>(lda) * 3 * k * sizeof(float);
    const size_t bBytes = static_cast<size_t>(ldb) * n * sizeof(float);
    const size_t cBytes = static_cast<size_t>(ldc) * n * sizeof(float);

    // 1. Create ops-blas handle and bind stream.
    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);
    std::unique_ptr<void, AclblasHandleDeleter> handle(rawHandle);

    blasRet = aclblasSetStream(static_cast<aclblasHandle_t>(handle.get()), ctx.Stream());
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    // 2. Allocate Device memory and copy data from Host.
    std::unique_ptr<void, AclrtMemDeleter> dA(MallocAndCopy(hA.data(), aBytes));
    std::unique_ptr<void, AclrtMemDeleter> dB(MallocAndCopy(hB.data(), bBytes));
    std::unique_ptr<void, AclrtMemDeleter> dC(MallocAndCopy(hC.data(), cBytes));
    if (dA == nullptr || dB == nullptr || dC == nullptr) {
        return -1;
    }

    // 3. Call aclblasSgemm3m.
    blasRet = aclblasSgemm3m(
        static_cast<aclblasHandle_t>(handle.get()), ACLBLAS_OP_N, ACLBLAS_OP_N,
        m, n, k, &alpha,
        static_cast<float*>(dA.get()), lda,
        static_cast<float*>(dB.get()), ldb,
        &beta, static_cast<float*>(dC.get()), ldc);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    // 4. Synchronize and copy result back to Host.
    auto aclRet = aclrtSynchronizeStream(ctx.Stream());
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    aclRet = aclrtMemcpy(hC.data(), cBytes, dC.get(), cBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    // Expected: C = A1*B1 + A2*B2 + A3*B3 = [[2,3],[4,5]] -> col-major [2,4,3,5].
    for (int col = 0; col < n; ++col) {
        for (int row = 0; row < m; ++row) {
            printf("C[%d][%d] = %f\n", row, col, hC[static_cast<size_t>(col) * ldc + row]);
        }
    }

    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasSgemm3mTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    return 0;
}
```
