# GemmBatchedEx Operator

## Operator Overview

General matrix multiplication extension API (GEMM Batched Ex), which executes batched matrix multiplication and supports independent data types for matrices A, B, and C. All batches share the same dimensions (m, n, k), leading dimensions (lda, ldb, ldc), and transposition flags (transa, transb), and the matrix pointer of each batch is independently specified through the device-side pointer array.

Mathematical expression:

```text
C[i] = alpha * op(A[i]) * op(B[i]) + beta * C[i],  for i ∈ [0, batchCount - 1]
```

`op(X)` is determined by the transposition flag: `N` means no transposition, `T` means transposition, and `C` means conjugate transposition. All matrices are stored in column-major order.

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasGemmBatchedEx | Batched extension API for general matrix multiplication |

## Operator Execution APIs

### aclblasGemmBatchedEx

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported (arch22, FLOAT32)
- Atlas A2 training products / Atlas A2 inference products: supported (arch22, FLOAT32)

#### Support Scope of Atlas A2/A3 (arch22)

The Atlas A2/A3 path supports Atype/Btype/Ctype all being ACL_FLOAT, computeType being ACLBLAS_COMPUTE_32F, and algo being ACLBLAS_GEMM_DEFAULT. Other type combinations return NOT_SUPPORTED; the FP16/BF16/FP8 combination table below belongs to the Ascend 950 path.

alpha/beta support Host or Device pointers; the matrices and matrix pointer arrays are all located on the Device. Parameter validation precedes no-op handling; no computation is launched when m, n, or batchCount is zero, and C is only scaled by beta when k or alpha is zero. Conjugate transposition is equivalent to transposition for real values. Synchronize the stream bound to the handle before reading back the result.

The workspace is planned according to the actual capacity of the handle. The library-managed workspace grows on demand; the user-provided fixed workspace keeps its address, capacity, and ownership unchanged. Input packing uses at most 256 MiB, and the packed and striped pipeline path is used only when the capacity is sufficient. When the capacity is insufficient, the original layout is used for direct computation; if temporary results or accuracy determination also do not fit, the zero-workspace sequential vector path is used. Therefore, a 32 MiB fixed workspace can still be used, and the path selection may affect the elapsed time.

Generic alpha/beta uses sequential vector accumulation and compensates for the intermediate rounding of multiplication-accumulation; extreme values use element-wise fused multiplication-accumulation. For the longer reduction of unit scalars, the signed sum and absolute-value sum of the actual A and B data are computed. For batches with non-finite data or where the product of the sign concentration of the two matrices exceeds `2^-12`, sequential FP32 accumulation is used; other batches use the Cube. The longer NN reduction accumulates in segments, controlling the rounding of intermediate results. The determination depends only on the device input of this invocation, each batch is selected independently, and Device alpha/beta updated on the stream is supported. Determination and sequential computation are also part of the API elapsed time.

The test retains the task attachments and upstream extension CSV, special values, and memory check scope. The golden data uses Netlib 3.10 SGEMM, and the accuracy tolerance remains unchanged.

For the test method and scope, see [arch22 Test Description](../../test/gemm_batched_ex/arch22/README_en.md).

#### Function Prototype

```cpp
aclblasStatus_t aclblasGemmBatchedEx(aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, int k, const void* alpha, const void* const Aarray[], aclDataType Atype, int lda, const void* const Barray[], aclDataType Btype, int ldb, const void* beta, void* const Carray[], aclDataType Ctype, int ldc, int batchCount, aclblasComputeType_t computeType, aclblasGemmAlgo_t algo)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, Host memory |
| transa | Input | aclblasOperation_t | Transposition operation on matrix A (N / T / C), Host memory |
| transb | Input | aclblasOperation_t | Transposition operation on matrix B (N / T / C), Host memory |
| m | Input | int | Number of rows of op(A[i]), which is also the number of rows of C[i], Host memory |
| n | Input | int | Number of columns of op(B[i]), which is also the number of columns of C[i], Host memory |
| k | Input | int | Number of columns of op(A[i]), which is also the number of rows of op(B[i]), Host memory |
| alpha | Input | const void* | Scalar scaling factor, with the type determined by computeType, Host memory |
| Aarray | Input | const void* const [] | Device-side pointer array, each element pointing to a matrix A[i] of type Atype, Device memory |
| Atype | Input | aclDataType | Data type of matrix A, Host memory |
| lda | Input | int | Leading dimension of matrix A[i], Host memory |
| Barray | Input | const void* const [] | Device-side pointer array, each element pointing to a matrix B[i] of type Btype, Device memory |
| Btype | Input | aclDataType | Data type of matrix B, Host memory |
| ldb | Input | int | Leading dimension of matrix B[i], Host memory |
| beta | Input | const void* | Scalar scaling factor, with the type determined by computeType, Host memory |
| Carray | Input/Output | void* const [] | Device-side pointer array, each element pointing to a matrix C[i] of type Ctype, Device memory |
| Ctype | Input | aclDataType | Data type of matrix C, Host memory |
| ldc | Input | int | Leading dimension of matrix C[i], Host memory |
| batchCount | Input | int | Number of batches, Host memory |
| computeType | Input | aclblasComputeType_t | Computation precision type, Host memory |
| algo | Input | aclblasGemmAlgo_t | GEMM algorithm selection (currently only ACLBLAS_GEMM_DEFAULT is supported), Host memory |

#### Constraint Description

- m, n, k >= 0
- batchCount >= 0
- lda >= max(1, m) when transa == N; lda >= max(1, k) when transa == T or C
- ldb >= max(1, k) when transb == N; ldb >= max(1, n) when transb == T or C
- ldc >= max(1, m)
- algo currently supports only ACLBLAS_GEMM_DEFAULT
- The alpha/beta scalars are always float (FP32) pointers, including the COMPUTE_16F combination (the implementation dereferences them as float, consistent with gemm_ex); passing them with half semantics reads wrong coefficients
- FP8 inputs must use ACLBLAS_COMPUTE_32F; otherwise, ACLBLAS_STATUS_NOT_SUPPORTED is returned
- Atype/Btype/Ctype/computeType combinations not in the support table return ACLBLAS_STATUS_NOT_SUPPORTED

Supported data type combinations:

| No. | Atype | Btype | Ctype | computeType | Host Type of alpha/beta | Description |
|------|-------|-------|-------|-------------|-------------------|------|
| 1 | ACL_FLOAT16 | ACL_FLOAT16 | ACL_FLOAT16 | ACLBLAS_COMPUTE_16F | float (FP32) | Pure FP16 precision computation |
| 2 | ACL_FLOAT16 | ACL_FLOAT16 | ACL_FLOAT16 | ACLBLAS_COMPUTE_32F | float (FP32) | FP16 input, FP32 accumulation |
| 3 | ACL_BF16 | ACL_BF16 | ACL_BF16 | ACLBLAS_COMPUTE_32F | float (FP32) | BF16 input, FP32 accumulation |
| 4 | ACL_FLOAT8_E4M3FN | ACL_FLOAT8_E4M3FN | ACL_FLOAT16 | ACLBLAS_COMPUTE_32F | float (FP32) | FP8 E4M3 input, FP16 output |
| 5 | ACL_FLOAT8_E5M2 | ACL_FLOAT8_E5M2 | ACL_FLOAT16 | ACLBLAS_COMPUTE_32F | float (FP32) | FP8 E5M2 input, FP16 output |
| 6 | ACL_FLOAT8_E4M3FN | ACL_FLOAT8_E5M2 | ACL_FLOAT16 | ACLBLAS_COMPUTE_32F | float (FP32) | FP8 mixed input (E4M3×E5M2) |
| 7 | ACL_FLOAT8_E5M2 | ACL_FLOAT8_E4M3FN | ACL_FLOAT16 | ACLBLAS_COMPUTE_32F | float (FP32) | FP8 mixed input (E5M2×E4M3) |
| 8 | ACL_FLOAT | ACL_FLOAT | ACL_FLOAT | ACLBLAS_COMPUTE_32F | float (FP32) | FP32 input, accumulation, and output (Ascend 950) |

#### Invocation Example

The sample code is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

The following example demonstrates a batched matrix multiplication invocation in column-major order. It computes `C[i] = 1.0 * A[i] * B[i] + 0.0 * C[i]`, where A is M×K, B is K×N, C is M×N, and there are batchCount batches in total.

```cpp
#include "acl/acl.h"
#include "cann_ops_blas.h"

// Matrix dimensions (column-major)
int M = 256;
int N = 256;
int K = 128;
int batchCount = 4;

// Initialize ACL and the BLAS handle
aclInit(nullptr);
int32_t deviceId = 0;
aclrtSetDevice(deviceId);
aclblasHandle_t handle;
aclblasCreate(&handle);

// Allocate matrix memory on the device side (column-major storage)
size_t sizeA = (size_t)M * K * sizeof(aclFloat16);
size_t sizeB = (size_t)K * N * sizeof(aclFloat16);
size_t sizeC = (size_t)M * N * sizeof(aclFloat16);

void* dA[batchCount];
void* dB[batchCount];
void* dC[batchCount];
for (int i = 0; i < batchCount; i++) {
    aclrtMalloc(&dA[i], sizeA, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dB[i], sizeB, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dC[i], sizeC, ACL_MEM_MALLOC_HUGE_FIRST);
    // ... fill in data ...
}

// Construct the device-side pointer array (in device memory)
void** dAarray;
void** dBarray;
void** dCarray;
aclrtMalloc((void**)&dAarray, batchCount * sizeof(void*), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc((void**)&dBarray, batchCount * sizeof(void*), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc((void**)&dCarray, batchCount * sizeof(void*), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMemcpy(dAarray, batchCount * sizeof(void*), dA, batchCount * sizeof(void*), ACL_MEMCPY_HOST_TO_DEVICE);
aclrtMemcpy(dBarray, batchCount * sizeof(void*), dB, batchCount * sizeof(void*), ACL_MEMCPY_HOST_TO_DEVICE);
aclrtMemcpy(dCarray, batchCount * sizeof(void*), dC, batchCount * sizeof(void*), ACL_MEMCPY_HOST_TO_DEVICE);

// Set alpha and beta (of type float when COMPUTE_32F is used)
float alpha = 1.0f;
float beta  = 0.0f;

// Invoke aclblasGemmBatchedEx
// Column-major: A is M×K (lda=M), B is K×N (ldb=K), and C is M×N (ldc=M)
aclblasStatus_t status = aclblasGemmBatchedEx(
    handle,
    ACLBLAS_OP_N,                          // transa: no transposition
    ACLBLAS_OP_N,                          // transb: no transposition
    M, N, K,                               // Matrix dimensions
    &alpha,                                // alpha (float*)
    (const void* const*)dAarray,           // Aarray (device-side pointer array)
    ACL_FLOAT16,                           // Atype
    M,                                     // lda
    (const void* const*)dBarray,           // Barray (device-side pointer array)
    ACL_FLOAT16,                           // Btype
    K,                                     // ldb
    &beta,                                 // beta (float*)
    (void* const*)dCarray,                 // Carray (device-side pointer array)
    ACL_FLOAT16,                           // Ctype
    M,                                     // ldc
    batchCount,                            // Number of batches
    ACLBLAS_COMPUTE_32F,                   // FP32 accumulation
    ACLBLAS_GEMM_DEFAULT                   // Default algorithm
);

// Synchronize and wait for completion
aclrtSynchronizeStream(nullptr);

// Release resources
aclblasDestroy(handle);
for (int i = 0; i < batchCount; i++) {
    aclrtFree(dA[i]);
    aclrtFree(dB[i]);
    aclrtFree(dC[i]);
}
aclrtFree(dAarray);
aclrtFree(dBarray);
aclrtFree(dCarray);
aclrtResetDevice(deviceId);
aclFinalize();
```

Transposed invocation example: when A needs to be transposed (`transa = ACLBLAS_OP_T`), the physical storage of A is K×M (column-major), with lda >= max(1, K):

```cpp
// A^T * B: transa=T, A is physically stored as K×M (lda=K)
aclblasStatus_t status = aclblasGemmBatchedEx(
    handle,
    ACLBLAS_OP_T,                          // transa: transpose A
    ACLBLAS_OP_N,                          // transb: no transposition
    M, N, K,
    &alpha,
    (const void* const*)dAarray, ACL_FLOAT16, K,   // lda = K (when transposed)
    (const void* const*)dBarray, ACL_FLOAT16, K,
    &beta,
    (void* const*)dCarray, ACL_FLOAT16, M,
    batchCount,
    ACLBLAS_COMPUTE_32F,
    ACLBLAS_GEMM_DEFAULT
);
```
