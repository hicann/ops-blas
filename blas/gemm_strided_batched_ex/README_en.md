# GemmStridedBatchedEx Operator

## Operator Overview

The GemmStridedBatchedEx operator implements general matrix multiplication with a group of identical parameters and matrix start addresses at equal intervals. Matrices are stored in column-major order.

Mathematical expression:

```text
C_i = alpha * op(A_i) * op(B_i) + beta * C_i, i = 0, 1, ..., batchCount - 1
```

`A_i`, `B_i`, and `C_i` denote the matrices of batch `i` respectively, and the element intervals between the start addresses of matrices of adjacent batches are specified by `strideA`, `strideB`, and `strideC` respectively.

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasGemmStridedBatchedEx | General matrix multiplication supporting multiple data types, matrix transposition, and equally spaced batching |

## Operator Execution APIs

### aclblasGemmStridedBatchedEx

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: not supported
- Atlas A2 training products / Atlas A2 inference products: not supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasGemmStridedBatchedEx(aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, int k, const void* alpha, const void* A, aclDataType Atype, int lda, int64_t strideA, const void* B, aclDataType Btype, int ldb, int64_t strideB, const void* beta, void* C, aclDataType Ctype, int ldc, int64_t strideC, int batchCount, aclblasComputeType_t computeType, aclblasGemmAlgo_t algo)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream and workspace, Host memory |
| transa | Input | aclblasOperation_t | Operation type on matrix A, supporting `ACLBLAS_OP_N` (no transposition), `ACLBLAS_OP_T` (transposition), and `ACLBLAS_OP_C` (conjugate transposition), Host memory |
| transb | Input | aclblasOperation_t | Operation type on matrix B, supporting `ACLBLAS_OP_N` (no transposition), `ACLBLAS_OP_T` (transposition), and `ACLBLAS_OP_C` (conjugate transposition), Host memory |
| m | Input | int | Number of rows of matrix `op(A)` and C, Host memory |
| n | Input | int | Number of columns of matrix `op(B)` and C, Host memory |
| k | Input | int | Number of columns of matrix `op(A)` and number of rows of matrix `op(B)`, Host memory |
| alpha | Input | const void* | Scaling factor of the product terms, with the data type determined by `computeType` and the input type, Host memory |
| A | Input | const void* | Start address of the matrix A of the first batch, Device memory |
| Atype | Input | aclDataType | Element type of matrix A, Host memory |
| lda | Input | int | Leading dimension length of matrix A, Host memory |
| strideA | Input | int64_t | Element interval between the start addresses of matrix A of adjacent batches, in units of the number of elements of A, Host memory |
| B | Input | const void* | Start address of the matrix B of the first batch, Device memory |
| Btype | Input | aclDataType | Element type of matrix B, Host memory |
| ldb | Input | int | Leading dimension length of matrix B, Host memory |
| strideB | Input | int64_t | Element interval between the start addresses of matrix B of adjacent batches, in units of the number of elements of B, Host memory |
| beta | Input | const void* | Scaling factor of the original matrix C, with the data type determined by `computeType` and the input type, Host memory |
| C | Input/Output | void* | Start address of the matrix C of the first batch. The input is the matrix before accumulation, and the output is the computation result, Device memory |
| Ctype | Input | aclDataType | Element type of matrix C, Host memory |
| ldc | Input | int | Leading dimension length of matrix C, Host memory |
| strideC | Input | int64_t | Element interval between the start addresses of matrix C of adjacent batches, in units of the number of elements of C, Host memory |
| batchCount | Input | int | Number of batches, Host memory |
| computeType | Input | aclblasComputeType_t | Computation precision type, Host memory |
| algo | Input | aclblasGemmAlgo_t | GEMM algorithm type, Host memory |

#### Constraint Description

- `m`, `n`, `k`, and `batchCount` must be greater than or equal to 0.
- `lda >= max(1, transa == ACLBLAS_OP_N ? m : k)`, `ldb >= max(1, transb == ACLBLAS_OP_N ? k : n)`, and `ldc >= max(1, m)`.
- When `batchCount > 1`, `strideC` cannot be 0; when multiple batches of matrices A and B need to be read, `strideA` and `strideB` cannot be 0. All three strides are in units of the number of elements of the corresponding matrix data type, and negative values are supported.
- When `m == 0`, `n == 0`, or `batchCount == 0`, the API returns success directly; when `k == 0` or `alpha == 0`, A and B can be null pointers. In other non-empty computations, A, B, and C must be valid Device pointers, and `alpha` and `beta` must be valid Host pointers.
- The supported data type combinations are as follows. For the Complex-FP32 combination, the types of `alpha` and `beta` are `aclblasComplex`; `ACLBLAS_COMPUTE_16F` and its PEDANTIC mode correspond to FP16 scalars, `ACLBLAS_COMPUTE_32I` and its PEDANTIC mode correspond to INT32 scalars, and other non-complex combinations correspond to FP32 scalars.

  | computeType | Atype | Btype | Ctype |
  |-------------|-------|-------|-------|
  | `ACLBLAS_COMPUTE_16F` / `ACLBLAS_COMPUTE_16F_PEDANTIC` | `ACL_FLOAT16` | `ACL_FLOAT16` | `ACL_FLOAT16` |
  | `ACLBLAS_COMPUTE_32F` / `ACLBLAS_COMPUTE_32F_PEDANTIC` | `ACL_FLOAT16` | `ACL_FLOAT16` | `ACL_FLOAT16` / `ACL_FLOAT` |
  | `ACLBLAS_COMPUTE_32F` / `ACLBLAS_COMPUTE_32F_PEDANTIC` | `ACL_BF16` | `ACL_BF16` | `ACL_BF16` / `ACL_FLOAT` |
  | `ACLBLAS_COMPUTE_32F` / `ACLBLAS_COMPUTE_32F_PEDANTIC` / `ACLBLAS_COMPUTE_32F_FAST_16F` / `ACLBLAS_COMPUTE_32F_FAST_16BF` / `ACLBLAS_COMPUTE_32F_FAST_TF32` | `ACL_FLOAT` | `ACL_FLOAT` | `ACL_FLOAT` |
  | `ACLBLAS_COMPUTE_32I` / `ACLBLAS_COMPUTE_32I_PEDANTIC` | `ACL_INT8` | `ACL_INT8` | `ACL_INT32` |
  | `ACLBLAS_COMPUTE_32F` / `ACLBLAS_COMPUTE_32F_PEDANTIC` | `ACL_INT8` | `ACL_INT8` | `ACL_FLOAT` |
  | `ACLBLAS_COMPUTE_32F` / `ACLBLAS_COMPUTE_32F_PEDANTIC` / `ACLBLAS_COMPUTE_32F_FAST_16F` / `ACLBLAS_COMPUTE_32F_FAST_16BF` / `ACLBLAS_COMPUTE_32F_FAST_TF32` | `ACL_COMPLEX64` | `ACL_COMPLEX64` | `ACL_COMPLEX64` |
  | `ACLBLAS_COMPUTE_32F` / `ACLBLAS_COMPUTE_32F_PEDANTIC` | `ACL_FLOAT8_E4M3FN` / `ACL_FLOAT8_E5M2` | `ACL_FLOAT8_E4M3FN` / `ACL_FLOAT8_E5M2` | `ACL_FLOAT16` / `ACL_FLOAT` |

- FP64, Complex-FP64, and complex INT8 combinations are not supported, and unsupported combinations return `ACLBLAS_STATUS_NOT_SUPPORTED`.
- `INT8×INT8→INT32` requires the per-batch addresses of A and B as well as `lda`, `ldb`, `strideA`, and `strideB` to satisfy 4-byte alignment.
- `INT8×INT8→INT32/FP32` uses INT32 Cube accumulation, requiring `k <= 131071`.
- FP16 inputs support `ACLBLAS_GEMM_DEFAULT` and `ACLBLAS_GEMM_ALGO0`–`ACLBLAS_GEMM_ALGO7`; other supported types support only `ACLBLAS_GEMM_DEFAULT` and `ACLBLAS_GEMM_ALGO0`.
- The workspace required by general post-processing is `batchCount * m * n * sizeof(float)` bytes; `ACLBLAS_GEMM_ALGO6` additionally multiplies it by the internal `splitK`. When the workspace is insufficient, `ACLBLAS_STATUS_ALLOC_FAILED` is returned.

#### Invocation Example

The following example uses FP32 data to complete the multiplication of two batches of 2×2 matrices. The sample code is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

```cpp
#include <cstddef>
#include <cstdint>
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
    void operator()(aclblasHandle_t handle) const
    {
        if (handle != nullptr) {
            aclblasDestroy(handle);
        }
    }
};

int aclblasGemmStridedBatchedExTest(AclContext& ctx)
{
    constexpr int m = 2;
    constexpr int n = 2;
    constexpr int k = 2;
    constexpr int lda = 2;
    constexpr int ldb = 2;
    constexpr int ldc = 2;
    constexpr int batchCount = 2;
    constexpr int64_t strideA = 4;
    constexpr int64_t strideB = 4;
    constexpr int64_t strideC = 4;
    constexpr size_t matrixElements = static_cast<size_t>(batchCount) * 4;
    constexpr size_t matrixBytes = matrixElements * sizeof(float);

    // Each four consecutive elements represent a column-major 2×2 matrix.
    const std::vector<float> hA = {1.0f, 0.0f, 0.0f, 1.0f, 2.0f, 0.0f, 0.0f, 2.0f};
    const std::vector<float> hB = {1.0f, 3.0f, 2.0f, 4.0f, 5.0f, 7.0f, 6.0f, 8.0f};
    std::vector<float> hC(matrixElements, 0.0f);

    void* rawA = nullptr;
    auto aclRet = aclrtMalloc(&rawA, matrixBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dA(rawA);

    void* rawB = nullptr;
    aclRet = aclrtMalloc(&rawB, matrixBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dB(rawB);

    void* rawC = nullptr;
    aclRet = aclrtMalloc(&rawC, matrixBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    std::unique_ptr<void, AclrtMemDeleter> dC(rawC);

    aclRet = aclrtMemcpy(dA.get(), matrixBytes, hA.data(), matrixBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    aclRet = aclrtMemcpy(dB.get(), matrixBytes, hB.data(), matrixBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);
    aclRet = aclrtMemcpy(dC.get(), matrixBytes, hC.data(), matrixBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    aclblasHandle_t rawHandle = nullptr;
    auto blasRet = aclblasCreate(&rawHandle);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);
    std::unique_ptr<_aclblas_handle, AclblasHandleDeleter> handle(rawHandle);

    blasRet = aclblasSetStream(handle.get(), ctx.Stream());
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    const float alpha = 1.0f;
    const float beta = 0.0f;
    blasRet = aclblasGemmStridedBatchedEx(
        handle.get(), ACLBLAS_OP_N, ACLBLAS_OP_N, m, n, k, &alpha, dA.get(), ACL_FLOAT, lda, strideA,
        dB.get(), ACL_FLOAT, ldb, strideB, &beta, dC.get(), ACL_FLOAT, ldc, strideC, batchCount,
        ACLBLAS_COMPUTE_32F, ACLBLAS_GEMM_DEFAULT);
    CHECK_RET(blasRet == ACLBLAS_STATUS_SUCCESS, return blasRet);

    aclRet = aclrtSynchronizeStream(ctx.Stream());
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    aclRet = aclrtMemcpy(hC.data(), matrixBytes, dC.get(), matrixBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(aclRet == ACL_SUCCESS, return aclRet);

    for (int batch = 0; batch < batchCount; ++batch) {
        const size_t offset = static_cast<size_t>(batch) * static_cast<size_t>(strideC);
        std::printf("batch %d: [%f, %f; %f, %f]\n", batch, hC[offset], hC[offset + 2], hC[offset + 1],
                    hC[offset + 3]);
    }
    return 0;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    ret = aclblasGemmStridedBatchedExTest(ctx);
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    return 0;
}
```
