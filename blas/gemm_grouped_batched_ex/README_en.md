# GemmGroupedBatchedEx Operator

[简体中文](README.md)

## Operator Overview

The general matrix multiplication grouped batched extension API (GEMM Grouped Batched Ex) executes multiple groups of column-major GEMMs in a single invocation. Matrix instances in the same group share the matrix shapes, transpose operations, leading dimension, and scaling factors, and can contain multiple independent matrix instances; Atype/Btype/Ctype and computeType take effect for the entire invocation.

Mathematical expression:

```text
C[index] = alpha[g] * op(A[index]) * op(B[index]) + beta[g] * C[index]
```

where `index` is numbered consecutively in group order, and the total number of instances is `sum(groupSize[g])`.

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasGemmGroupedBatchedEx | General matrix multiplication grouped batched extension API |

## Operator Execution APIs

### aclblasGemmGroupedBatchedEx

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported (arch22, FLOAT32 main path)
- Atlas A2 training products / Atlas A2 inference products: supported (arch22, FLOAT32 main path)

#### Function Prototype

```cpp
aclblasStatus_t aclblasGemmGroupedBatchedEx(aclblasHandle_t handle, const aclblasOperation_t transaArray[], const aclblasOperation_t transbArray[], const int mArray[], const int nArray[], const int kArray[], const void* alphaArray, const void* const Aarray[], aclDataType Atype, const int ldaArray[], const void* const Barray[], aclDataType Btype, const int ldbArray[], const void* betaArray, void* const Carray[], aclDataType Ctype, const int ldcArray[], int groupCount, const int groupSize[], aclblasComputeType_t computeType)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | BLAS handle. The stream in it is used to asynchronously dispatch device tasks and cannot be null, Host memory |
| transaArray | Input | const aclblasOperation_t[] | Length is groupCount, the operation of A in each group, which can be ACLBLAS_OP_N, ACLBLAS_OP_T, or ACLBLAS_OP_C; for real types, C is equivalent to T, and for complex types, C is the conjugate transpose, Host memory |
| transbArray | Input | const aclblasOperation_t[] | Length is groupCount, the operation of B in each group, with values same as transaArray, Host memory |
| mArray | Input | const int[] | Length is groupCount, the number of rows of the output matrix C in each group, must be >= 0, Host memory |
| nArray | Input | const int[] | Length is groupCount, the number of columns of the output matrix C in each group, must be >= 0, Host memory |
| kArray | Input | const int[] | Length is groupCount, the reduction dimension of the multiplication in each group, must be >= 0, Host memory |
| alphaArray | Input | const void* | Length is groupCount; for real types, values are stored as FP16 when computeType is ACLBLAS_COMPUTE_16F and as FP32 when it is ACLBLAS_COMPUTE_32F; for ACL_COMPLEX64, values are stored as aclblasComplex (two floats: real and imag), Host memory |
| Aarray | Input | const void* const [] | Device pointer array of length sum(groupSize), each element pointing to a column-major A matrix, Device memory |
| Atype | Input | aclDataType | Element type of all A matrices, Host memory |
| ldaArray | Input | const int[] | Length is groupCount, the leading dimension of A; at least max(1, m[g]) when non-transposed and at least max(1, k[g]) when transposed, Host memory |
| Barray | Input | const void* const [] | Device pointer array of length sum(groupSize), each element pointing to a column-major B matrix, Device memory |
| Btype | Input | aclDataType | Element type of all B matrices; for FP8 inputs, mixing E4M3 and E5M2 is allowed, Host memory |
| ldbArray | Input | const int[] | Length is groupCount, the leading dimension of B; at least max(1, k[g]) when non-transposed and at least max(1, n[g]) when transposed, Host memory |
| betaArray | Input | const void* | Length is groupCount, the element storage type is the same as that of alphaArray, Host memory |
| Carray | Input/Output | void* const [] | Device pointer array of length sum(groupSize), each element pointing to a column-major input/output C matrix, Device memory |
| Ctype | Input | aclDataType | Element type of all C matrices, Host memory |
| ldcArray | Input | const int[] | Length is groupCount, the leading dimension of C, at least max(1, m[g]), Host memory |
| groupCount | Input | int | Number of groups, must be >= 0; when it is 0, success is returned only after the handle is valid and the data type combination is supported, Host memory |
| groupSize | Input | const int[] | Length is groupCount, the number of matrix instances in each group, and each value must be >= 0, Host memory |
| computeType | Input | aclblasComputeType_t | Scaling factor and computation precision type, supporting ACLBLAS_COMPUTE_16F or ACLBLAS_COMPUTE_32F, Host memory |

#### Constraint Description

- groupCount >= 0
- m, n, k >= 0 (each group)
- groupSize >= 0 (each group)
- lda >= max(1, m[g] when non-transposed, k[g] when transposed)
- ldb >= max(1, k[g] when non-transposed, n[g] when transposed)
- ldc >= max(1, m[g])
- Aarray, Barray, and Carray themselves and the matrices they point to are all located on the Device; the other arrays are located on the Host
- Ascend 950 adds ACL_FLOAT/ACL_FLOAT/ACL_FLOAT + ACLBLAS_COMPUTE_32F, a Host float scalar array; FP32 computation is reused through aclblasSgemmBatched of each group, and N/T/C (C same as T), independent dimensions, leading dimensions, alpha/beta, and zero work groups of each group are all supported.
- Ascend 950 supports ACL_COMPLEX64/ACL_COMPLEX64/ACL_COMPLEX64 + ACLBLAS_COMPUTE_32F; alphaArray and betaArray are continuous aclblasComplex arrays on the Host, and matrix elements also use the aclblasComplex layout. N does not transpose, T only transposes, and C is the conjugate transpose. Mixed complex and real types and other computeTypes are not supported.
- When the total number of instances is greater than 0, none of the three device pointer arrays can be empty
- The total number of FP32 and COMPLEX64 instances of Ascend 950 must not exceed UINT32_MAX.

Supported data types:

| Atype | Btype | Ctype | computeType |
|-------|-------|-------|-------------|
| ACL_FLOAT | ACL_FLOAT | ACL_FLOAT | ACLBLAS_COMPUTE_32F |
| ACL_COMPLEX64 | ACL_COMPLEX64 | ACL_COMPLEX64 | ACLBLAS_COMPUTE_32F |
| ACL_FLOAT16 | ACL_FLOAT16 | ACL_FLOAT16 | ACLBLAS_COMPUTE_16F, ACLBLAS_COMPUTE_32F |
| ACL_BF16 | ACL_BF16 | ACL_BF16 | ACLBLAS_COMPUTE_32F |
| ACL_FLOAT8_E4M3FN | ACL_FLOAT8_E4M3FN | ACL_FLOAT16 | ACLBLAS_COMPUTE_32F |
| ACL_FLOAT8_E5M2 | ACL_FLOAT8_E5M2 | ACL_FLOAT16 | ACLBLAS_COMPUTE_32F |
| ACL_FLOAT8_E4M3FN | ACL_FLOAT8_E5M2 | ACL_FLOAT16 | ACLBLAS_COMPUTE_32F |
| ACL_FLOAT8_E5M2 | ACL_FLOAT8_E4M3FN | ACL_FLOAT16 | ACLBLAS_COMPUTE_32F |

## Atlas A2/A3 (arch22) Support Scope

arch22 supports Atype/Btype/Ctype all being `ACL_FLOAT` with computeType being
`ACLBLAS_COMPUTE_32F`. Other combinations return `ACLBLAS_STATUS_NOT_SUPPORTED`; the
COMPLEX64/FP16/BF16/FP8 type table above is the support scope of arch35, which does not mean
that arch22 also supports them.
The public API still reuses the existing declarations in `include/cann_ops_blas.h`.

Aarray, Barray, and Carray themselves and the matrices are located on the Device; instances within a group are expanded in group order.
The length of a Host group array must be groupCount, and broadcasting is not allowed.

The alphaArray and betaArray of arch22 are continuous FLOAT32 scalar arrays and support
Host or Device storage; Device scalars are read on the stream bound to the handle. When computation
tasks exist, they are asynchronously dispatched to this stream, and a successful return does not mean that
Device C has completed; this stream must be synchronized before reading results or releasing inputs.
The workspace is managed by the handle; the library synchronizes this stream before expanding its workspace, and
`ACLBLAS_STATUS_ALLOC_FAILED` is returned when the user workspace is insufficient.

The real alphaArray and betaArray of arch35 are read as Host FLOAT16 or FLOAT32 scalar arrays, with the specific
layout determined by computeType; COMPLEX64 is read as a Host aclblasComplex array. After the computation kernel is dispatched,
the entry synchronizes the stream bound to the handle;
when success is returned, the computation of this invocation has been completed, and the caller does not need to synchronize this stream again for this invocation.
The FP32 groups of arch35 reuse the computation path of `aclblasSgemmBatched`. When temporary products are needed, the product space in the handle workspace
that can hold the largest group is reused by default. The Cube directly writes the continuous product with the batch stride, and each group reuses
the product space in the same stream order, with one final synchronization, requiring no additional temporary pointer tables. When the reservation of the maximum product workspace fails, the fallback is to reserve
the workspace and synchronize group by group. When a temporary product has been dispatched and synchronization fails, best-effort resynchronization is performed once on the same stream, and
the `ACLBLAS_STATUS_EXECUTION_FAILED` of the first synchronization failure is still returned.
COMPLEX64 slices the Device pointer table group by group and calls `aclblasCgemmBatched` on the stream bound to the handle.
Groups computed directly execute in stream order without waiting group by group. Computations such as scaling that need a temporary workspace wait for
the tasks of the previous group using that workspace to complete before reusing it. Empty groups and groups whose product is zero and β=(1,0) skip the computation.
Before the API returns, it uniformly waits for the submitted tasks to complete. When a dispatch fails, subsequent groups are stopped, the submitted tasks are waited for, and the first error is returned.
FP16/BF16/FP8 temporarily request Device workspaces on demand and release them before returning. When the workspace capacity is insufficient or the request fails,
`ACLBLAS_STATUS_ALLOC_FAILED` is returned.

All matrices are column-major, supporting N/T/C (C is equivalent to T for real numbers) and valid leading dimension
padding. m/n/k, groupCount, and groupSize are non-negative. The handle is checked first, and then the data type combination is validated;
after both checks pass, groupCount=0 returns success without reading the group arrays or matrix pointer arrays.
When groupCount>0, the Host arrays and all group parameters are validated, and then the three device pointer
arrays are required to be non-empty when the total number of instances is greater than 0. Groups with empty m/n or groupSize do not perform computation.

For `groupCount=0`, the API checks the handle and supported data-type combination first.
It returns `ACLBLAS_STATUS_SUCCESS` only after both checks pass and reads no per-group
arrays or matrix pointer arrays.

When k=0 or alpha=0 (for complex numbers, both the real and imaginary parts are zero), the A/B matrices and the corresponding individual pointers are not read; beta=1 keeps C, and beta=0
directly writes zeros, while other values scale C. For a normal GEMM, beta=0 also does not read the old C. The result only covers
the logical m×n region of C, and the padding remains unchanged.

For both architectures, invalid transa/transb returns `ACLBLAS_STATUS_INVALID_ENUM`,
consistent with the common CPU reference implementation and §2.4/§2.5 of the A2/A3 task specification.

Return values include SUCCESS, HANDLE_IS_NULLPTR, NOT_SUPPORTED, INVALID_ENUM,
INVALID_VALUE, ALLOC_FAILED, and EXECUTION_FAILED; arch35 synchronization failures are reported through the return value,
and for arch22 asynchronous device errors, the stream synchronization result must also be checked.
The bare array API does not carry array lengths, and CSV length errors are detected separately by the test loader.

The dense small matrices of arch22 use Cube when Host α=1, β=0, and m/ldc satisfy the direct write-out constraints,
and the A/B exponent bits are checked on the AIV in the same stream; when extremely large values, Inf, or NaN exist, the matrix is recomputed in K order per
Netlib. Detection and recomputation are both part of operator execution and are completed sequentially in the same stream.
Other small matrices retain the AIV path; K is segmented in units of 1024, and the tail block writes only the valid logical elements.
