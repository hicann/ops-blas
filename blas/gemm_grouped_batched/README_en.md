# GemmGroupedBatched Operator

## Operator Overview

Grouped batched matrix multiplication (GEMM Grouped Batched), which independently performs GEMM operations on the batch matrices within multiple groups. It is one of the core operators of BLAS Level 3. Each group can have different (m, n, k, transa, transb, alpha, beta, lda, ldb, ldc) parameters and groupSize batches. All matrices are stored in column-major order.

Mathematical expression:

```text
C[i] = alpha[g] * op(A[i]) * op(B[i]) + beta[g] * C[i]
```

`i` belongs to group `g`, and `op(A)` / `op(B)` are determined by transa / transb: `N` means no transposition and `T` means transposition.

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasSgemmGroupedBatched | Single-precision floating-point grouped batched matrix multiplication |

## Operator Execution APIs

### aclblasSgemmGroupedBatched

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasSgemmGroupedBatched(aclblasHandle_t handle, int groupCount, const aclblasOperation_t* transaArray, const aclblasOperation_t* transbArray, const int* mArray, const int* nArray, const int* kArray, const float* alphaArray, const float* const* Aarray, const int* ldaArray, const float* const* Barray, const int* ldbArray, const float* betaArray, float* const* Carray, const int* ldcArray, const int* groupSizeArray)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, Host memory |
| groupCount | Input | int | Number of groups, Host memory |
| transaArray | Input | const aclblasOperation_t* | Array of operation types of matrix A for each group. Currently N/T are supported, Host memory |
| transbArray | Input | const aclblasOperation_t* | Array of operation types of matrix B for each group. Currently N/T are supported, Host memory |
| mArray | Input | const int* | Array of output row counts for each group, Host memory |
| nArray | Input | const int* | Array of output column counts for each group, Host memory |
| kArray | Input | const int* | Array of inner-product dimensions for each group, Host memory |
| alphaArray | Input | const float* | Array of scalar multipliers for each group (float), Host memory |
| Aarray | Input | const float\* const* | Array of matrix A pointers (Host-side array, with elements being Device matrix addresses), length = sum(groupSize[g]), Host memory |
| ldaArray | Input | const int* | Array of leading dimensions of matrix A for each group, Host memory |
| Barray | Input | const float\* const* | Array of matrix B pointers (Host-side array, with elements being Device matrix addresses), length = sum(groupSize[g]), Host memory |
| ldbArray | Input | const int* | Array of leading dimensions of matrix B for each group, Host memory |
| betaArray | Input | const float* | Array of scalar multipliers for each group (of the same type as alphaArray), Host memory |
| Carray | Input/Output | float\* const* | Array of matrix C pointers (Host-side array, with elements being Device matrix addresses), length = sum(groupSize[g]), Host memory |
| ldcArray | Input | const int* | Array of leading dimensions of matrix C for each group, Host memory |
| groupSizeArray | Input | const int* | Array of batch counts for each group, Host memory |

#### Constraint Description

- groupCount >= 0
- m, n, k >= 0 (for each group)
- groupSize >= 0 (for each group)
- lda >= max(1, m when transa=N, k when transa=T)
- ldb >= max(1, k when transb=N, n when transb=T)
- ldc >= max(1, m)
- Aarray/Barray/Carray are Host-side pointer arrays, with elements pointing to matrix data on the Device; a Device-side pointer array must not be passed in
- When alpha=0, the matrix multiplication is skipped and only C = beta * C is executed
- k=0 is equivalent to C = beta * C
- transa/transb each support N/T, with the four combinations NN / NT / TN / TT

#### Execution, Synchronization, and Workspace

- Atlas A2/A3 (arch22) enqueues the computation tasks into the stream bound to the handle after parameter validation, and returns after the enqueue. A successful return does not mean that C on the Device has been completed. Before reading C, or releasing or reusing the Device memory corresponding to the matrices, this stream must be synchronized. This path encapsulates the group parameters and matrix addresses in the kernel parameters, and does not request grouped metadata scratch from the handle workspace.
- Ascend 950 (arch35) uses the valid workspace of the handle to store the Device scratch for tiling, group parameters, and the A/B/C pointer arrays. The required space grows with groupCount and the sum of all groupSize values. When the workspace is insufficient, `ACLBLAS_STATUS_EXECUTION_FAILED` is returned; a larger Device workspace can be provided through `aclblasSetWorkspace`. The computation kernel is still enqueued into the stream bound to the handle. After a successful return, this stream must be synchronized before reading C, or releasing or reusing the Device memory corresponding to the matrices.

#### Invocation Example

The sample code is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

```cpp
#include "acl/acl.h"
#include "cann_ops_blas.h"

// Initialize ACL and the handle
aclInit(nullptr);
aclrtSetDevice(0);
aclblasHandle_t handle = nullptr;
aclblasCreate(&handle);

// Define 2 groups
int groupCount = 2;

// Group 0: 4×4 GEMM, NN, 3 batches
// Group 1: 8×8 GEMM, TN, 2 batches
aclblasOperation_t transaArray[] = {ACLBLAS_OP_N, ACLBLAS_OP_T};
aclblasOperation_t transbArray[] = {ACLBLAS_OP_N, ACLBLAS_OP_N};
int mArray[]      = {4, 8};
int nArray[]      = {4, 8};
int kArray[]      = {4, 4};
float alphaArray[] = {1.0f, 1.0f};
float betaArray[]  = {0.0f, 1.0f};
int ldaArray[]     = {4, 4};   // Group 0: trans=N, lda>=m=4; Group 1: trans=T, lda>=k=4
int ldbArray[]     = {4, 4};
int ldcArray[]     = {4, 8};
int groupSizeArray[] = {3, 2};

// The largest matrix in this example is 8×8; each item in the Host pointer array must point to a valid Device matrix. The device is reset at the end of the example to release these buffers.
constexpr int matrixBufferBytes = 64 * sizeof(float);
void* dA[5] = {nullptr};
void* dB[5] = {nullptr};
void* dC[5] = {nullptr};
const float* Aarray[5] = {nullptr};
const float* Barray[5] = {nullptr};
float*       Carray[5] = {nullptr};
for (int i = 0; i < 5; ++i) {
    aclrtMalloc(&dA[i], matrixBufferBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dB[i], matrixBufferBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(&dC[i], matrixBufferBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemset(dA[i], matrixBufferBytes, 0, matrixBufferBytes);
    aclrtMemset(dB[i], matrixBufferBytes, 0, matrixBufferBytes);
    aclrtMemset(dC[i], matrixBufferBytes, 0, matrixBufferBytes);
    Aarray[i] = static_cast<const float*>(dA[i]);
    Barray[i] = static_cast<const float*>(dB[i]);
    Carray[i] = static_cast<float*>(dC[i]);
}

aclblasStatus_t ret = aclblasSgemmGroupedBatched(
    handle, groupCount,
    transaArray, transbArray, mArray, nArray, kArray,
    alphaArray, Aarray, ldaArray,
    Barray, ldbArray, betaArray,
    Carray, ldcArray, groupSizeArray);

// Cleanup
aclblasDestroy(handle);
aclrtResetDevice(0);
aclFinalize();
```
