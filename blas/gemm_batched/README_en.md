# GemmBatched Operator

## Operator Overview

Batched matrix multiplication API (GEMM Batched), which performs matrix-matrix multiplication on a batch of matrices with the same dimensions and transposition modes. All batches share the same dimensions (m, n, k), leading dimensions (lda, ldb, ldc), and transposition flags (transa, transb), and the matrix pointer of each batch is independently specified through the device-side pointer array.

Mathematical expression:

```text
C[i] = alpha * op(A[i]) * op(B[i]) + beta * C[i],  for i ∈ [0, batchCount - 1]
```

`op(X)` is determined by the transposition flag: `N` means no transposition, `T` means transposition, and `C` means conjugate transposition. All matrices are stored in column-major order.

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasSgemmBatched | Single-precision floating-point (FP32) batched matrix multiplication |
| aclblasCgemmBatched | Single-precision complex (Complex FP32) batched matrix multiplication |
| aclblasHgemmBatched | Half-precision floating-point (FP16) batched matrix multiplication |

## Operator Execution APIs

### aclblasSgemmBatched

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

> sgemmBatched on Ascend 950PR/Ascend 950DT depends on CANN asc-devkit >= 9.1 (`ASC_DEVKIT_MAJOR >= 9 && ASC_DEVKIT_MINOR >= 1`). On versions earlier than that, this operator is skipped during compilation and running.
> The implementation of the Atlas A2/A3 architecture (`arch22`) is located in `blas/gemm_batched/arch22/` and depends on CANN >= 9.1.0.

#### Function Prototype

```cpp
aclblasStatus_t aclblasSgemmBatched(aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, int k, const float* alpha, const float* const Aarray[], int lda, const float* const Barray[], int ldb, const float* beta, float* const Carray[], int ldc, int batchCount)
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
| alpha | Input | const float* | Scalar scaling factor alpha, Host memory |
| Aarray | Input | const float* const [] | Device-side pointer array, each element pointing to a matrix A[i] of type float, Device memory |
| lda | Input | int | Leading dimension of matrix A[i], Host memory |
| Barray | Input | const float* const [] | Device-side pointer array, each element pointing to a matrix B[i] of type float, Device memory |
| ldb | Input | int | Leading dimension of matrix B[i], Host memory |
| beta | Input | const float* | Scalar scaling factor beta, Host memory |
| Carray | Input/Output | float* const [] | Device-side pointer array, each element pointing to a matrix C[i] of type float, Device memory |
| ldc | Input | int | Leading dimension of matrix C[i], Host memory |
| batchCount | Input | int | Number of batches, Host memory |

#### Constraint Description

- m, n, k >= 0
- batchCount >= 0
- lda >= max(1, m) when transa == N; lda >= max(1, k) when transa == T or C
- ldb >= max(1, k) when transb == N; ldb >= max(1, n) when transb == T or C
- ldc >= max(1, m)
- The C[i] matrices must not overlap with each other
- Invalid parameters return `ACLBLAS_STATUS_INVALID_VALUE`; invalid transa/transb enumerations return `ACLBLAS_STATUS_INVALID_ENUM` (consistent with HgemmBatched within the API family); a null handle returns `ACLBLAS_STATUS_HANDLE_IS_NULLPTR`
- Each element of the Aarray/Barray/Carray arrays must point to valid Device memory and must not be null (a null element causes an invalid address access on the device side; the host side only validates the base pointer of the array)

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

When alpha == 0 (and alpha is non-null), `EXACT` bit-exact verification is used (the C = beta * C result should be bit-exact).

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
size_t sizeA = (size_t)M * K * sizeof(float);
size_t sizeB = (size_t)K * N * sizeof(float);
size_t sizeC = (size_t)M * N * sizeof(float);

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

// Set alpha and beta
float alpha = 1.0f;
float beta  = 0.0f;

// Invoke aclblasSgemmBatched
// Column-major: A is M×K (lda=M), B is K×N (ldb=K), and C is M×N (ldc=M)
aclblasStatus_t status = aclblasSgemmBatched(
    handle,
    ACLBLAS_OP_N,                          // transa: no transposition
    ACLBLAS_OP_N,                          // transb: no transposition
    M, N, K,                               // Matrix dimensions
    &alpha,                                // alpha
    (const float* const*)dAarray,           // Aarray (device-side pointer array)
    M,                                     // lda
    (const float* const*)dBarray,           // Barray (device-side pointer array)
    K,                                     // ldb
    &beta,                                 // beta
    (float* const*)dCarray,                 // Carray (device-side pointer array)
    M,                                     // ldc
    batchCount                             // Number of batches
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
aclblasStatus_t status = aclblasSgemmBatched(
    handle,
    ACLBLAS_OP_T,                          // transa: transpose A
    ACLBLAS_OP_N,                          // transb: no transposition
    M, N, K,
    &alpha,
    (const float* const*)dAarray, K,        // lda = K (when transposed)
    (const float* const*)dBarray, K,
    &beta,
    (float* const*)dCarray, M,
    batchCount
);
```

### aclblasCgemmBatched

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products (including Atlas 800I A3): supported
- Atlas A2 training products / Atlas A2 inference products (including Atlas 800I A2): supported

For the build environment and strict re-verification steps of arch22, see
the reproduction and acceptance description in the MR description.
A2 and A3 need to be verified on real devices separately, and the running results and logs are saved outside the repository.

> cgemmBatched on Ascend 950PR/Ascend 950DT depends on CANN asc-devkit >= 9.1 (`ASC_DEVKIT_MAJOR >= 9 && ASC_DEVKIT_MINOR >= 1`). On versions earlier than that, this operator is skipped during compilation and running.

#### Function Prototype

```cpp
aclblasStatus_t aclblasCgemmBatched(aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, int k, const aclblasComplex* alpha, const aclblasComplex* const Aarray[], int lda, const aclblasComplex* const Barray[], int ldb, const aclblasComplex* beta, aclblasComplex* const Carray[], int ldc, int batchCount)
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
| alpha | Input | const aclblasComplex* | Complex scalar scaling factor alpha, Host memory |
| Aarray | Input | const aclblasComplex* const [] | Device-side pointer array, each element pointing to a matrix A[i] of type aclblasComplex, Device memory |
| lda | Input | int | Leading dimension of matrix A[i], Host memory |
| Barray | Input | const aclblasComplex* const [] | Device-side pointer array, each element pointing to a matrix B[i] of type aclblasComplex, Device memory |
| ldb | Input | int | Leading dimension of matrix B[i], Host memory |
| beta | Input | const aclblasComplex* | Complex scalar scaling factor beta, Host memory |
| Carray | Input/Output | aclblasComplex* const [] | Device-side pointer array, each element pointing to a matrix C[i] of type aclblasComplex, Device memory |
| ldc | Input | int | Leading dimension of matrix C[i], Host memory |
| batchCount | Input | int | Number of batches, Host memory |

#### Constraint Description

- m, n, k >= 0
- batchCount >= 0
- `transa` and `transb` accept only `ACLBLAS_OP_N`, `ACLBLAS_OP_T`, or `ACLBLAS_OP_C`; if any value is invalid, `ACLBLAS_STATUS_INVALID_VALUE` is returned.
- lda >= max(1, m) when transa == N; lda >= max(1, k) when transa == T or C
- ldb >= max(1, k) when transb == N; ldb >= max(1, n) when transb == T or C
- ldc >= max(1, m)
- The C[i] matrices must not overlap with each other
- Complex matrices are stored with interleaved real/imaginary parts (interleaved complex), that is, A\[i\]\[0\].real, A\[i\]\[0\].imag, A\[i\]\[1\].real, A\[i\]\[1\].imag, ...
- Invalid parameters return `ACLBLAS_STATUS_INVALID_VALUE`; invalid transa/transb enumerations return `ACLBLAS_STATUS_INVALID_ENUM` (consistent with HgemmBatched and the arch22 implementation within the API family); a null handle returns `ACLBLAS_STATUS_HANDLE_IS_NULLPTR`
- Each element of the Aarray/Barray/Carray arrays must point to valid Device memory and must not be null (a null element causes an invalid address access on the device side; the host side only validates the base pointer of the array)
- m = 0, n = 0, or batchCount = 0 is a valid no-op (returning success without executing the computation); when k = 0 or alpha = (0,0), `C[i] = beta * C[i]` is executed batch by batch (C remains unchanged when beta = (1,0); C is set to zero when beta = (0,0), and C does not need to be initialized in advance)
- The Atlas A2/A3 (arch22) implementation reuses the shared complex BLAS-3 framework in the repository: AIV splits the real and imaginary parts (including conjugation for op=C), AIC performs 4 real-valued GEMMs using the Matmul API (C^T = op(B)^T * op(A)^T, with transposition semantics absorbed by the Matmul read direction), and AIV merges the complex alpha/beta write-back; when batch exceeds the workspace capacity, it is automatically executed in multiple rounds
- arch22 selects direct complex reduction, UB vector computation, or the FP32 Cube based on the size, layout, and scalars. Small panels can fuse preprocessing and write-back. Some layouts of small outputs retain sequential complex reduction, and numerical correction is used for extreme values. For the specific dispatch, see `cgemm_batched_host.cpp`.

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

When alpha == 0 (that is, both the real and imaginary parts are 0, and alpha is non-null), the matrix multiplication is skipped, C_i = beta * C_i is executed batch by batch, and the result should be bit-exact.

#### Invocation Example

The sample code is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

The following example demonstrates a complex batched matrix multiplication invocation in column-major order. It computes `C[i] = (1.0+0.0j) * A[i] * B[i] + (0.0+0.0j) * C[i]`, with batchCount batches in total.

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

// Allocate complex matrix memory on the device side (column-major storage, interleaved real and imaginary parts)
size_t sizeA = (size_t)M * K * sizeof(aclblasComplex);
size_t sizeB = (size_t)K * N * sizeof(aclblasComplex);
size_t sizeC = (size_t)M * N * sizeof(aclblasComplex);

void* dA[batchCount];
void* dB[batchCount];
void* dC[batchCount];
for (int i = 0; i < batchCount; i++) {
    aclrtMalloc(&dA[i], sizeA, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dB[i], sizeB, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dC[i], sizeC, ACL_MEM_MALLOC_HUGE_FIRST);
    // ... fill in complex data ...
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

// Set complex alpha and beta
aclblasComplex alpha = {1.0f, 0.0f};
aclblasComplex beta  = {0.0f, 0.0f};

// Invoke aclblasCgemmBatched
aclblasStatus_t status = aclblasCgemmBatched(
    handle,
    ACLBLAS_OP_N,                                        // transa: no transposition
    ACLBLAS_OP_N,                                        // transb: no transposition
    M, N, K,                                             // Matrix dimensions
    &alpha,                                              // alpha (complex)
    (const aclblasComplex* const*)dAarray,                // Aarray (device-side pointer array)
    M,                                                   // lda
    (const aclblasComplex* const*)dBarray,                // Barray (device-side pointer array)
    K,                                                   // ldb
    &beta,                                               // beta (complex)
    (aclblasComplex* const*)dCarray,                      // Carray (device-side pointer array)
    M,                                                   // ldc
    batchCount                                           // Number of batches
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

### aclblasHgemmBatched

#### Product Support

- Ascend 950PR: supported
- Ascend 950DT: not supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

> hgemmBatched on Ascend 950PR depends on CANN asc-devkit >= 9.1 (`ASC_DEVKIT_MAJOR > 9 || (ASC_DEVKIT_MAJOR == 9 && ASC_DEVKIT_MINOR > 0)`). On versions earlier than that, this operator is skipped during compilation and running.
> The implementation of the Atlas A2/A3 architecture (`arch22`) is located in `blas/gemm_batched/arch22/` and depends on CANN >= 9.1.0.
> This API aligns with the cuBLAS `cublasHgemmBatched` parameter sequence, shares the same API with other product lines, and does not define a product-line-private parallel API.

#### Function Prototype

```cpp
aclblasStatus_t aclblasHgemmBatched(aclblasHandle_t handle, aclblasOperation_t transa, aclblasOperation_t transb, int m, int n, int k, const aclblasHalf* alpha, const aclblasHalf* const Aarray[], int lda, const aclblasHalf* const Barray[], int ldb, const aclblasHalf* beta, aclblasHalf* const Carray[], int ldc, int batchCount)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, Host memory |
| transa | Input | aclblasOperation_t | Transposition operation on matrix A (N / T / C), Host memory; T and C are equivalent for FP16 real values |
| transb | Input | aclblasOperation_t | Transposition operation on matrix B (N / T / C), Host memory; T and C are equivalent for FP16 real values |
| m | Input | int | Number of rows of op(A[i]), which is also the number of rows of C[i], Host memory |
| n | Input | int | Number of columns of op(B[i]), which is also the number of columns of C[i], Host memory |
| k | Input | int | Number of columns of op(A[i]), which is also the number of rows of op(B[i]), Host memory |
| alpha | Input | const aclblasHalf* | FLOAT16 scalar scaling factor alpha, Host memory; cannot be nullptr |
| Aarray | Input | const aclblasHalf* const [] | Device-side pointer array, each element pointing to a FLOAT16 matrix A[i], Device memory |
| lda | Input | int | Leading dimension of matrix A[i], Host memory |
| Barray | Input | const aclblasHalf* const [] | Device-side pointer array, each element pointing to a FLOAT16 matrix B[i], Device memory |
| ldb | Input | int | Leading dimension of matrix B[i], Host memory |
| beta | Input | const aclblasHalf* | FLOAT16 scalar scaling factor beta, Host memory; cannot be nullptr; C[i] does not need to be a valid input when beta == 0 |
| Carray | Input/Output | aclblasHalf* const [] | Device-side pointer array, each element pointing to a FLOAT16 matrix C[i] (overwritten in place), Device memory |
| ldc | Input | int | Leading dimension of matrix C[i], Host memory |
| batchCount | Input | int | Number of batches, Host memory |

#### Constraint Description

- m, n, k >= 0; batchCount >= 0
- lda >= max(1, m) when transa == N; lda >= max(1, k) when transa == T or C
- ldb >= max(1, k) when transb == N; ldb >= max(1, n) when transb == T or C
- ldc >= max(1, m)
- Only the FLOAT16 main path is supported; alpha and beta are FLOAT16 scalar pointers and cannot be nullptr
- `m == 0`, `n == 0`, or `batchCount == 0` is a valid no-op that returns `ACLBLAS_STATUS_SUCCESS` without accessing the arrays; when `batchCount > 0`, Aarray/Barray/Carray cannot be nullptr (even when m == 0 or n == 0); the array pointers are not validated when `batchCount == 0`
- When `k == 0`, only `C[i] = beta * C[i]` is executed per batch (set to zero when beta == 0), without referencing A/B
- Parameter validation order (consistent with the implementation `ValidateHgemmBatchedParams`): handle null check -> alpha/beta null check -> non-negativity of m/n/k/batchCount -> validity of the transa/transb enumeration -> lda/ldb/ldc leading dimension constraints -> null check of Aarray/Barray/Carray when batchCount > 0 -> short-circuit return at the main entry when m/n/batchCount == 0. Therefore, when `batchCount > 0` and an invalid enumeration and a null array pointer exist simultaneously, the enumeration check is hit first, returning `ACLBLAS_STATUS_INVALID_ENUM`
- Invalid parameters return `ACLBLAS_STATUS_INVALID_VALUE`; invalid transa/transb enumerations return `ACLBLAS_STATUS_INVALID_ENUM`; a null handle returns `ACLBLAS_STATUS_HANDLE_IS_NULLPTR`
- Each element of the Aarray/Barray/Carray arrays must point to valid Device memory and must not be null (a null element causes an invalid address access on the device side; the host side only validates the base pointer of the array)
- Only column-major order is supported; the matrices of each batch are stored contiguously, and only the lda/ldb/ldc leading dimension semantics are supported; broadcast, dynamic shape, and deterministic computation requirements are not supported

#### Accuracy Verification

The golden data is obtained from the FLOAT32 reference implementation (Netlib `cblas_sgemm`, computed batch by batch), converted to FLOAT16 with IEEE 754 round-to-nearest, and compared element by element. The `MIXED_TOLERANCE` mixed tolerance policy is adopted (aligned with the FLOAT16 tier of the [open-source accuracy standard for ecosystem operators](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md)):

| Data Type | rtol | atol | required_matched_ratio | max_abs_error_limit |
|----------|------|------|----------------------|-------------------|
| FLOAT16 | 2^-10 (9.77e-4) | 2^-10 (9.77e-4) | 0.99 | 1e-1 or 32·ULP |

Determination: the per-element pass condition is `abs(actual - golden) <= atol + rtol * abs(golden)`; the test case passes when `matched_ratio >= 0.99` and `max_abs_error <= max(1e-1, 32·ULP)` are satisfied simultaneously. Inf/NaN follow the task specification rules: golden and actual are both NaN, both are Inf of the same sign, or one is NaN and the other is ±Inf, which are considered equivalent; if one is finite and the other is non-finite, the case does not pass.

#### Invocation Example

The sample code is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

```cpp
#include "acl/acl.h"
#include "cann_ops_blas.h"

int M = 256, N = 256, K = 128, batchCount = 4;
aclInit(nullptr);
aclrtSetDevice(0);
aclblasHandle_t handle;
aclblasCreate(&handle);
aclrtStream stream = nullptr;
aclrtCreateStream(&stream);
aclblasSetStream(handle, stream);

size_t sizeA = (size_t)M * K * sizeof(aclblasHalf);
size_t sizeB = (size_t)K * N * sizeof(aclblasHalf);
size_t sizeC = (size_t)M * N * sizeof(aclblasHalf);
void* dA[batchCount];
void* dB[batchCount];
void* dC[batchCount];
for (int i = 0; i < batchCount; i++) {
    aclrtMalloc(&dA[i], sizeA, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dB[i], sizeB, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dC[i], sizeC, ACL_MEM_MALLOC_HUGE_FIRST);
    // ... fill in FLOAT16 data ...
}
void** dAarray; void** dBarray; void** dCarray;
aclrtMalloc((void**)&dAarray, batchCount * sizeof(void*), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc((void**)&dBarray, batchCount * sizeof(void*), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc((void**)&dCarray, batchCount * sizeof(void*), ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMemcpy(dAarray, batchCount * sizeof(void*), dA, batchCount * sizeof(void*), ACL_MEMCPY_HOST_TO_DEVICE);
aclrtMemcpy(dBarray, batchCount * sizeof(void*), dB, batchCount * sizeof(void*), ACL_MEMCPY_HOST_TO_DEVICE);
aclrtMemcpy(dCarray, batchCount * sizeof(void*), dC, batchCount * sizeof(void*), ACL_MEMCPY_HOST_TO_DEVICE);

// FLOAT16 scalars (bit patterns of 1.0h / 0.0h)
aclblasHalf alpha = 0x3C00; // 1.0
aclblasHalf beta  = 0x0000; // 0.0

aclblasStatus_t status = aclblasHgemmBatched(
    handle, ACLBLAS_OP_N, ACLBLAS_OP_N, M, N, K,
    &alpha, (const aclblasHalf* const*)dAarray, M,
    (const aclblasHalf* const*)dBarray, K,
    &beta, (aclblasHalf* const*)dCarray, M, batchCount);

aclrtSynchronizeStream(stream);
aclrtDestroyStream(stream);
aclblasDestroy(handle);
// ... release dA/dB/dC/dAarray/dBarray/dCarray ...
aclrtResetDevice(0);
aclFinalize();
```
