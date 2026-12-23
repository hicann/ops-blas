# Trmm Operator

## Operator Overview

The Trmm (Triangular Matrix Multiplication) operator family implements the multiplication of a triangular matrix and a normal matrix, with the result multiplied by the scalar alpha and written into the output matrix C.
The family contains two APIs: single-precision floating-point `aclblasStrmm` and single-precision complex `aclblasCtrmm`.

**`aclblasStrmm`** (single-precision floating-point) implements the multiplication of a single-precision floating-point triangular matrix and a normal matrix, with the result multiplied by the scalar alpha and written into the output matrix C.

Mathematical expression:

```text
LEFT mode: C := alpha * op(A) * B
RIGHT mode: C := alpha * B * op(A)
```

A is a triangular matrix (storing only the upper or lower triangle), B is the input matrix, C is the output matrix, and op(A) is A, A^T, or A^H.

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasStrmm | Single-precision floating-point triangular matrix multiplication |
| aclblasCtrmm | Single-precision complex triangular matrix multiplication, supporting arch22 (A2/A3) and arch35 (950) |

## Operator Execution APIs

### aclblasStrmm

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

> strmm on Ascend 950PR/Ascend 950DT depends on CANN asc-devkit >= 9.1 (`ASC_DEVKIT_MAJOR >= 9 && ASC_DEVKIT_MINOR >= 1`). On versions earlier than that, this operator is skipped during compilation and running.

#### Function Prototype

```cpp
aclblasStatus_t aclblasStrmm(aclblasHandle_t handle, aclblasSideMode_t side, aclblasFillMode_t uplo, aclblasOperation_t trans, aclblasDiagType_t diag, int m, int n, const float *alpha, const float *A, int lda, const float *B, int ldb, float *C, int ldc)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| side | Input | aclblasSideMode_t | Position of matrix A: computing `alpha * op(A) * B` when ACLBLAS_SIDE_LEFT, and computing `alpha * B * op(A)` when ACLBLAS_SIDE_RIGHT; the order of A is m or n respectively, Host memory |
| uplo | Input | aclblasFillMode_t | The valid storage triangle of A: ACLBLAS_UPPER (upper triangle) or ACLBLAS_LOWER (lower triangle); the other side does not participate in reading, Host memory |
| trans | Input | aclblasOperation_t | Operation type on matrix A: A2/A3 supports ACLBLAS_OP_N (no transposition) and ACLBLAS_OP_T (transposition); Ascend 950 also supports ACLBLAS_OP_C, Host memory |
| diag | Input | aclblasDiagType_t | Diagonal type: ACLBLAS_UNIT (the diagonal is treated as 1, and the diagonal positions of A are not read) or ACLBLAS_NON_UNIT (using the diagonal elements stored in A), Host memory |
| m | Input | int | Number of rows of matrices B/C, m >= 0, Host memory |
| n | Input | int | Number of columns of matrices B/C, n >= 0, Host memory |
| alpha | Input | const float* (FP32) | Scalar alpha, cannot be nullptr, supporting Host or Device memory |
| A | Input | const float* (FP32) | Triangular matrix, stored in column-major order, m×m when side=LEFT and n×n when side=RIGHT, Device memory |
| lda | Input | int | Leading dimension of matrix A (column-major). lda >= max(1, m) when side=LEFT, and lda >= max(1, n) when side=RIGHT, Host memory |
| B | Input | const float* (FP32) | m×n input matrix, stored in column-major order, Device memory |
| ldb | Input | int | Leading dimension of matrix B (column-major), ldb >= max(1, m), Host memory |
| C | Output | float* (FP32) | Column-major m×n logical output; the valid elements are the first m elements of each column, and the ldc padding rows do not belong to the result, Device memory |
| ldc | Input | int | Leading dimension of matrix C (column-major), ldc >= max(1, m), Host memory |

#### Constraint Description

- handle cannot be nullptr; otherwise, ACLBLAS_STATUS_HANDLE_IS_NULLPTR is returned
- side must be ACLBLAS_SIDE_LEFT or ACLBLAS_SIDE_RIGHT, uplo must be ACLBLAS_UPPER or ACLBLAS_LOWER, and diag must be ACLBLAS_UNIT or ACLBLAS_NON_UNIT. The trans of A2/A3 supports only ACLBLAS_OP_N and ACLBLAS_OP_T, with invalid enumerations (including ACLBLAS_OP_C) returning ACLBLAS_STATUS_INVALID_VALUE; Ascend 950 also supports ACLBLAS_OP_C, with invalid enumerations returning ACLBLAS_STATUS_INVALID_ENUM
- m >= 0 and n >= 0; otherwise, ACLBLAS_STATUS_INVALID_VALUE is returned
- When m==0 or n==0, ACLBLAS_STATUS_SUCCESS is returned directly, without accessing any pointers and without validating the ld parameters (BLAS standard)
- The following constraints take effect only when m>0 and n>0:
- lda >= max(1, m) when side=LEFT; otherwise, ACLBLAS_STATUS_INVALID_VALUE is returned
- lda >= max(1, n) when side=RIGHT; otherwise, ACLBLAS_STATUS_INVALID_VALUE is returned
- ldb >= max(1, m); otherwise, ACLBLAS_STATUS_INVALID_VALUE is returned
- ldc >= max(1, m); otherwise, ACLBLAS_STATUS_INVALID_VALUE is returned
- alpha cannot be nullptr; otherwise, ACLBLAS_STATUS_INVALID_VALUE is returned
- C cannot be nullptr; otherwise, ACLBLAS_STATUS_INVALID_VALUE is returned (C is a pure output matrix, with no beta*C term, so a valid write target must be provided, even when alpha==0; unlike symm, where C can be nullptr when beta==0)
- When alpha == 0, A and B do not need to be valid input pointers (they can be nullptr), and the m×n region of the result C is all 0
- When alpha != 0, A and B cannot be nullptr; otherwise, ACLBLAS_STATUS_INVALID_VALUE is returned
- When `alpha` is a Device pointer, the API performs one D2H scalar read on the stream bound to the handle and synchronizes that stream, and then dispatches the multiplication tasks; `ACLBLAS_STATUS_INTERNAL_ERROR` is returned when the scalar read or synchronization fails. This scalar synchronization does not occur when `alpha` is a Host pointer
- The multiplication tasks are executed asynchronously on the stream bound to the handle; returning `ACLBLAS_STATUS_SUCCESS` only means the tasks have been dispatched, and that stream must be synchronized before reading or reusing C. When the library workspace is insufficient and is automatically expanded, the stream bound to the handle is synchronized first

#### In-place Invocation

`aclblasStrmm` supports `B` and `C` pointing to the same Device buffer (`C == B`) for in-place computation; in that case, `ldb == ldc` is required. This note applies only to the case where both point to exactly the same buffer.

#### Accuracy Verification

The `MIXED_TOLERANCE` mixed tolerance policy is adopted (aligned with the [open-source accuracy standard for ecosystem operators](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md) §2.1):

| Data Type | rtol | atol | required_matched_ratio | max_abs_error_limit |
|----------|------|------|----------------------|-------------------|
| FLOAT32 (Ascend 950) | 2^-10 (9.77e-4) | 2^-16 (1.53e-5) | 0.99 | 1e-2 or 32·ULP |
| FLOAT32 (Atlas A2/A3 task acceptance) | 2^-13 (1.22e-4) | 2^-13 (1.22e-4) | 0.99 | 1e-2 or 32·ULP |

When alpha == 0 (and alpha is non-null), `EXACT` bit-exact verification is used (the m×n region of the result C should be all zeros, bit-exact).

#### Invocation Example

The sample code is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

```cpp
#include "acl/acl.h"
#include "cann_ops_blas.h"

int main()
{
    aclInit(nullptr);
    aclrtSetDevice(0);

    aclblasHandle_t handle = nullptr;
    aclblasCreate(&handle);

    constexpr int m = 4;
    constexpr int n = 4;
    constexpr int lda = 4;
    constexpr int ldb = 4;
    constexpr int ldc = 4;
    constexpr int dimA = m;  // side=LEFT → dimA=m
    constexpr size_t aBytes = lda * dimA * sizeof(float);
    constexpr size_t bBytes = ldb * n * sizeof(float);
    constexpr size_t cBytes = ldc * n * sizeof(float);
    float alpha = 1.0f;

    // Column-major storage: A[col*lda + row] = A[row][col]
    // Upper triangular A (4x4):
    //   1  2  3  4
    //   0  5  6  7
    //   0  0  8  9
    //   0  0  0 10
    float hA[lda * dimA] = {
        1.0f, 0.0f, 0.0f, 0.0f,
        2.0f, 5.0f, 0.0f, 0.0f,
        3.0f, 6.0f, 8.0f, 0.0f,
        4.0f, 7.0f, 9.0f, 10.0f
    };
    // Column-major storage: B[col*ldb + row] = B[row][col]
    float hB[ldb * n] = {
        1.0f, 5.0f, 9.0f, 13.0f,
        2.0f, 6.0f, 10.0f, 14.0f,
        3.0f, 7.0f, 11.0f, 15.0f,
        4.0f, 8.0f, 12.0f, 16.0f
    };
    float hC[ldc * n] = {0};

    aclrtStream stream;
    aclrtCreateStream(&stream);
    aclblasSetStream(handle, stream);

    float *dA = nullptr;
    float *dB = nullptr;
    float *dC = nullptr;
    aclrtMalloc((void**)&dA, aBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&dB, bBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&dC, cBytes, ACL_MEM_MALLOC_HUGE_FIRST);

    aclrtMemcpy(dA, aBytes, hA, aBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dB, bBytes, hB, bBytes, ACL_MEMCPY_HOST_TO_DEVICE);

    aclblasStatus_t status = aclblasStrmm(
        handle, ACLBLAS_SIDE_LEFT, ACLBLAS_UPPER, ACLBLAS_OP_N, ACLBLAS_NON_UNIT,
        m, n, &alpha, dA, lda, dB, ldb, dC, ldc);

    aclrtSynchronizeStream(stream);

    aclrtMemcpy(hC, cBytes, dC, cBytes, ACL_MEMCPY_DEVICE_TO_HOST);

    aclrtFree(dA);
    aclrtFree(dB);
    aclrtFree(dC);
    aclblasDestroy(handle);

    aclrtDestroyStream(stream);

    aclrtResetDevice(0);
    aclFinalize();

    return 0;
}
```

### aclblasCtrmm (Ascend 950PR/950DT, arch35)

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: not supported
- Atlas A2 training products / Atlas A2 inference products: not supported

> ctrmm on Ascend 950PR/Ascend 950DT depends on CANN asc-devkit >= 9.1 (`ASC_DEVKIT_MAJOR >= 9 && ASC_DEVKIT_MINOR >= 1`). On versions earlier than that, this operator is skipped during compilation and running.

#### Function Prototype

```cpp
aclblasStatus_t aclblasCtrmm(
    aclblasHandle_t handle, aclblasSideMode_t side, aclblasFillMode_t uplo, aclblasOperation_t trans,
    aclblasDiagType_t diag, int m, int n, const aclblasComplex* alpha, const aclblasComplex* A, int lda,
    const aclblasComplex* B, int ldb, aclblasComplex* C, int ldc);
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| side | Input | aclblasSideMode_t | Position of matrix A: ACLBLAS_SIDE_LEFT (left side) or ACLBLAS_SIDE_RIGHT (right side), Host memory |
| uplo | Input | aclblasFillMode_t | Storage mode of matrix A: ACLBLAS_UPPER (upper triangle) or ACLBLAS_LOWER (lower triangle), Host memory |
| trans | Input | aclblasOperation_t | Operation type on matrix A: ACLBLAS_OP_N (no transposition), ACLBLAS_OP_T (transposition), ACLBLAS_OP_C (conjugate transposition), Host memory |
| diag | Input | aclblasDiagType_t | Diagonal type: ACLBLAS_UNIT (unit triangular, with the diagonal treated as 1 and the diagonal positions of A not read) or ACLBLAS_NON_UNIT (non-unit triangular, with diagonal elements read as usual), Host memory |
| m | Input | int | Number of rows of matrices B/C, m >= 0, Host memory |
| n | Input | int | Number of columns of matrices B/C, n >= 0, Host memory |
| alpha | Input | const aclblasComplex* (COMPLEX64) | Complex scalar alpha, cannot be nullptr, supporting Host or Device memory |
| A | Input | const aclblasComplex* (COMPLEX64) | Triangular matrix, stored in column-major order, m×m when side=LEFT and n×n when side=RIGHT, Device memory |
| lda | Input | int | Leading dimension of matrix A (column-major). lda >= max(1, m) when side=LEFT, and lda >= max(1, n) when side=RIGHT, Host memory |
| B | Input | const aclblasComplex* (COMPLEX64) | m×n input matrix, stored in column-major order, Device memory |
| ldb | Input | int | Leading dimension of matrix B (column-major), ldb >= max(1, m), Host memory |
| C | Output | aclblasComplex* (COMPLEX64) | Column-major m×n logical output; the valid elements are the first m elements of each column, and the ldc padding rows do not belong to the result; the same pointer as B is allowed (in-place computation), Device memory |
| ldc | Input | int | Leading dimension of matrix C (column-major), ldc >= max(1, m), Host memory |

#### Constraint Description

- Only COMPLEX64 is supported; only the elements within the triangle specified by uplo are referenced, and the other side is not read;
- `handle` cannot be nullptr; otherwise, ACLBLAS_STATUS_HANDLE_IS_NULLPTR is returned;
- ACLBLAS_STATUS_INVALID_VALUE is returned when `m < 0`, `n < 0`, the enumerations are invalid, or the leading dimensions do not satisfy the constraints;
- `alpha` cannot be nullptr; otherwise, ACLBLAS_STATUS_INVALID_VALUE is returned;
- `C` cannot be nullptr when `m > 0 and n > 0`; otherwise, ACLBLAS_STATUS_INVALID_VALUE is returned (even when alpha == (0,0));
- A and B cannot be nullptr when `alpha != (0,0)`; otherwise, ACLBLAS_STATUS_INVALID_VALUE is returned;
- A and B are not referenced when `alpha == (0,0)` (they can be nullptr), with the m×n region of C entirely set to zero;
- It is a no-op when `m == 0` or `n == 0`, returning ACLBLAS_STATUS_SUCCESS;
- When `diag == ACLBLAS_NON_UNIT`, the diagonal elements are read from A as usual and **zero is allowed** (this operator is multiplication, unlike solving-type operators, and does not guarantee a non-zero diagonal);
- `C == B` is allowed (in-place computation), consistent with the rule of cuBLAS `cublasCtrmm` (other partial overlaps are not supported);
- `m ≤ 4096` and `n ≤ 4096` (`ACLBLAS_STATUS_INVALID_VALUE` is returned when exceeded); this upper limit is the **API contract upper limit**
  (taken from the task specification and the maximum dimensions of the accompanying task cases), **not taken from the dimension limits of the matrix multiplication instructions**—what Phase-B dispatches to
  `MmadParams` is the L0 tiling dimensions (constrained by `PB_BASE_M/N/K = 16/16/8`), and the full m/n never reach the instructions;
- The workspace of the pipeline tier (`m×n ≥ 4096`) grows linearly with `lda/ldb` and the problem scale (on the order of
  `(6·lda·dimA + 4·m·n)` floats plus a shadow area); when `lda/ldb` is significantly larger than the dimension lower bound (such as a 4096-order
  `lda ≳ 19100`, about 4.7×m), the required workspace will exceed the 2 GB platform upper limit, and the invocation returns
  `ACLBLAS_STATUS_ALLOC_FAILED`—the invocation is legal under BLAS semantics, being a resource limit rather than a parameter error;
- Inputs containing Inf/NaN are guaranteed to have bitwise identical propagation patterns to the reference implementation only when `m,n ≤ 32` (non-pipeline tier);
  large scales (`m×n ≥ 4096`) go through the Gauss 3M pipeline, and non-finite value propagation may differ from the 4M reference;
- This operator currently supports only `device` pointers for `A`/`B`/`C` (`alpha` supports Host or Device memory,
  with an internal synchronous read-back when it is a Device pointer).
- Additional layouts beyond the non-contiguous tensor semantics are not supported (only the lda/ldb/ldc leading dimensions); broadcast and dynamic shape are not involved.
- When `alpha` is a Device pointer, the API first performs an 8-byte D2H scalar read on the stream bound to the handle with synchronization, and then dispatches the computation; `ACLBLAS_STATUS_INTERNAL_ERROR` is returned when the scalar read or synchronization fails. Returning `ACLBLAS_STATUS_SUCCESS` only means the tasks have been dispatched

#### Accuracy Verification

The `MIXED_TOLERANCE` mixed tolerance policy is adopted (aligned with the [open-source accuracy standard for ecosystem operators](https://gitcode.com/cann/opbase/blob/master/docs/zh/ops_precision_standard/mixed_tolerance_standard.md) §2.1);
the input/output is single-precision complex, with **the real and imaginary parts judged separately by FLOAT32**:

| Data Type | rtol | atol | required_matched_ratio | max_abs_error_limit |
|----------|------|------|----------------------|-------------------|
| COMPLEX64 (real/imaginary parts as FLOAT32 components) | 2^-10 (9.77e-4) | 2^-16 (1.53e-5) | 0.99 | 1e-2 or 32·ULP |

The reference implementation (golden) is generated by the complex triangular matrix multiplication `cblas_ctrmm` of Netlib BLAS, provided with the test project.

#### Invocation Example

The sample code is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

```cpp
#include "acl/acl.h"
#include "cann_ops_blas.h"

int main()
{
    aclInit(nullptr);
    aclrtSetDevice(0);

    aclblasHandle_t handle = nullptr;
    aclblasCreate(&handle);

    constexpr int m = 4;
    constexpr int n = 4;
    constexpr int lda = 4;
    constexpr int ldb = 4;
    constexpr int ldc = 4;
    constexpr int dimA = m;  // side=LEFT → dimA=m
    constexpr size_t aBytes = static_cast<size_t>(lda) * dimA * sizeof(aclblasComplex);
    constexpr size_t bBytes = static_cast<size_t>(ldb) * n * sizeof(aclblasComplex);
    constexpr size_t cBytes = static_cast<size_t>(ldc) * n * sizeof(aclblasComplex);

    // Complex scalar alpha = 1 + 0i
    aclblasComplex alpha{1.0f, 0.0f};

    // Column-major storage: A[col*lda + row] = A[row][col], with the lower triangle storing only in-triangle elements
    aclblasComplex hA[lda * dimA] = {
        {1.0f, 0.5f}, {2.0f, -0.5f}, {0.0f, 0.0f}, {0.0f, 0.0f},
        {3.0f, 0.25f}, {4.0f, 1.5f}, {5.0f, -0.25f}, {0.0f, 0.0f},
        {6.0f, -1.0f}, {7.0f, 0.75f}, {8.0f, 0.5f}, {9.0f, -0.75f},
        {10.0f, 1.25f}, {11.0f, -1.5f}, {12.0f, 0.25f}, {13.0f, 2.0f}
    };
    aclblasComplex hB[ldb * n] = {
        {1.0f, 1.0f}, {5.0f, -1.0f}, {9.0f, 0.5f}, {13.0f, -0.5f},
        {2.0f, -1.0f}, {6.0f, 1.0f}, {10.0f, -0.5f}, {14.0f, 0.5f},
        {3.0f, 0.5f}, {7.0f, -0.5f}, {11.0f, 1.0f}, {15.0f, -1.0f},
        {4.0f, -0.5f}, {8.0f, 0.5f}, {12.0f, -1.0f}, {16.0f, 1.0f}
    };
    aclblasComplex hC[ldc * n] = {};

    aclrtStream stream;
    aclrtCreateStream(&stream);
    aclblasSetStream(handle, stream);

    aclblasComplex *dA = nullptr;
    aclblasComplex *dB = nullptr;
    aclblasComplex *dC = nullptr;
    aclrtMalloc((void**)&dA, aBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&dB, bBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc((void**)&dC, cBytes, ACL_MEM_MALLOC_HUGE_FIRST);

    aclrtMemcpy(dA, aBytes, hA, aBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dB, bBytes, hB, bBytes, ACL_MEMCPY_HOST_TO_DEVICE);

    aclblasStatus_t status = aclblasCtrmm(
        handle, ACLBLAS_SIDE_LEFT, ACLBLAS_LOWER, ACLBLAS_OP_N, ACLBLAS_NON_UNIT,
        m, n, &alpha, dA, lda, dB, ldb, dC, ldc);

    aclrtSynchronizeStream(stream);

    aclrtMemcpy(hC, cBytes, dC, cBytes, ACL_MEMCPY_DEVICE_TO_HOST);

    aclrtFree(dA);
    aclrtFree(dB);
    aclrtFree(dC);
    aclblasDestroy(handle);

    aclrtDestroyStream(stream);

    aclrtResetDevice(0);
    aclFinalize();

    return 0;
}
```

### aclblasCtrmm (Atlas A2/A3, arch22)

#### Product Support

| Product | Support |
| --- | --- |
| Atlas A2 training/inference series, including Atlas 800T A2 and Atlas 800I A2 | Supported |
| Atlas A3 training/inference series, including Atlas 800I A3 | Supported |
| Ascend 950PR / 950DT | Not supported by this implementation |

CANN 9.1.0; the current real-device self-verification is A2 910B3, and A3 uses the same arch22 implementation, with no real-device results yet.

#### Function Prototype

```cpp
aclblasStatus_t aclblasCtrmm(aclblasHandle_t handle, aclblasSideMode_t side, aclblasFillMode_t uplo, aclblasOperation_t trans, aclblasDiagType_t diag, int m, int n, const aclblasComplex* alpha, const aclblasComplex* A, int lda, const aclblasComplex* B, int ldb, aclblasComplex* C, int ldc)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream and workspace, Host memory |
| side | Input | aclblasSideMode_t | Position of A: ACLBLAS_SIDE_LEFT corresponds to C=alpha·op(A)·B, and ACLBLAS_SIDE_RIGHT corresponds to C=alpha·B·op(A), Host memory |
| uplo | Input | aclblasFillMode_t | The valid triangle of A before transposition: ACLBLAS_UPPER (upper triangle) or ACLBLAS_LOWER (lower triangle), Host memory |
| trans | Input | aclblasOperation_t | Operation on A: ACLBLAS_OP_N (no transposition), ACLBLAS_OP_T (transposition), or ACLBLAS_OP_C (conjugate transposition), Host memory |
| diag | Input | aclblasDiagType_t | ACLBLAS_UNIT treats the diagonal as 1+0i and does not read diagonal elements; ACLBLAS_NON_UNIT uses the actual diagonal elements, Host memory |
| m | Input | int | Number of rows of matrices B/C, m >= 0, Host memory |
| n | Input | int | Number of columns of matrices B/C, n >= 0, Host memory |
| alpha | Input | const aclblasComplex* (COMPLEX64) | Complex scaling scalar, cannot be nullptr, supporting only Host memory |
| A | Input | const aclblasComplex* (COMPLEX64) | Column-major triangular matrix; m×m when side=LEFT and n×n when side=RIGHT, accessing only the valid triangle, Device memory |
| lda | Input | int | Column span of A, counted in complex elements; at least the order of A for non-zero-dimension invocations, Host memory |
| B | Input | const aclblasComplex* (COMPLEX64) | m×n column-major input matrix, Device memory |
| ldb | Input | int | Column span of B, counted in complex elements; ldb >= m for non-zero-dimension invocations, Host memory |
| C | Output | aclblasComplex* (COMPLEX64) | m×n column-major output matrix, supporting in-place computation with B=C, Device memory |
| ldc | Input | int | Column span of C, counted in complex elements; ldc >= m for non-zero-dimension invocations, Host memory |

#### Constraint Description

- The data type is COMPLEX64; each `aclblasComplex` contains the FP32 real part `real` and imaginary part `imag`. A/B/C are all column-major, with the index of element `(row, col)` being `col * ld + row`.
- handle cannot be nullptr; otherwise, ACLBLAS_STATUS_HANDLE_IS_NULLPTR is returned.
- side, uplo, trans, and diag must use the enumeration values in the parameter table, m/n must be non-negative, and alpha cannot be nullptr; ACLBLAS_STATUS_INVALID_VALUE is returned if any condition is not satisfied.
- After the preceding checks pass, ACLBLAS_STATUS_SUCCESS is returned when m==0 or n==0, without reading the value of alpha, accessing A/B/C, or validating lda/ldb/ldc, and ld=0 is allowed.
- When m>0 and n>0, letting q=(side==ACLBLAS_SIDE_LEFT ? m : n), lda>=q, ldb>=m, and ldc>=m must be satisfied, and C cannot be nullptr; otherwise, ACLBLAS_STATUS_INVALID_VALUE is returned. The byte count of the matrix storage range must not overflow size_t.
- alpha must point to a readable Host scalar, and A/B/C must provide valid Device storage within the corresponding access range; the output writes only the m×n valid region of C, without modifying inter-column padding.
- When alpha==0+0i, A/B can be nullptr, with the valid region of C written as 0+0i; the leading dimension and C storage constraints of non-zero-dimension invocations must still be satisfied.
- A/B cannot be nullptr when alpha!=0+0i; C must not overlap with the storage range of A, and only B=C in-place computation with exactly the same start address is allowed with B. ldb/ldc can differ when B=C, but the shared buffer must accommodate both layouts; other B/C overlaps return ACLBLAS_STATUS_INVALID_VALUE.
- The invalid triangle does not participate in the computation; when diag=ACLBLAS_UNIT, the diagonal of A is not read and is treated as 1+0i.
- The workspace upper limit required by the operator is 2 GiB, and ACLBLAS_STATUS_ALLOC_FAILED is returned when the upper limit is exceeded, the workspace capacity provided by the user is insufficient, or the allocation fails. ACLBLAS_STATUS_INTERNAL_ERROR is returned when a valid AIV core count cannot be obtained.
- The operator is executed asynchronously on the stream bound to the handle, and synchronization is required before reading back C or releasing the input/output buffers. The default workspace expansion follows the library synchronization mechanism, and invocations after configuring a sufficient workspace in advance require no Host synchronization.
- `alpha` is a Host pointer, and no extra stream synchronization is performed for reading the scalar; returning `ACLBLAS_STATUS_SUCCESS` only means the tasks have been dispatched

#### Accuracy Verification

The real/imaginary parts each use atol=rtol=2^-13, with a matched ratio ≥0.99 and a maximum absolute error ≤max(0.01, 32*ULP(g_low)); g_low is the FP32 golden at the maximum error position. The log also retains the fixed 0.01 determination information;
NaN/Inf types and the Inf sign are checked separately.
The design description is located in the independent cann-competitions repository:
`04_tasks/01_community-task-2026/tasklist/09-71-aclblasCtrmm-A2A3/Xztxzt/docs/design.md`.
For the reproduction method, see [Compilation, Accuracy, and Performance Test Steps](../../test/trmm/ctrmm/arch22/README_en.md).

#### Invocation Example

The following example computes the left upper-triangular multiplication of 2×2 complex matrices. `AclContext` and `std::unique_ptr` are used
to manage the ACL context, stream, BLAS handle, and Device memory.
For the compilation and execution methods, see [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

```cpp
#include <cmath>
#include <cstddef>
#include <cstdint>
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
    explicit AclContext(int32_t deviceId) : deviceId_(deviceId) {}

    ~AclContext()
    {
        if (stream_ != nullptr) {
            aclrtDestroyStream(stream_);
        }
        if (deviceSet_) {
            aclrtResetDevice(deviceId_);
        }
        if (aclInited_) {
            aclFinalize();
        }
    }

    int Init()
    {
        auto ret = aclInit(nullptr);
        CHECK_RET(ret == ACL_SUCCESS, std::printf("aclInit failed: %d\n", ret); return ret);
        aclInited_ = true;
        ret = aclrtSetDevice(deviceId_);
        CHECK_RET(ret == ACL_SUCCESS, std::printf("aclrtSetDevice failed: %d\n", ret); return ret);
        deviceSet_ = true;
        ret = aclrtCreateStream(&stream_);
        CHECK_RET(ret == ACL_SUCCESS, std::printf("aclrtCreateStream failed: %d\n", ret); return ret);
        return ACL_SUCCESS;
    }

    aclrtStream Stream() const { return stream_; }

private:
    int32_t deviceId_;
    aclrtStream stream_ = nullptr;
    bool aclInited_ = false;
    bool deviceSet_ = false;
};

using DevicePtr = std::unique_ptr<void, decltype(&aclrtFree)>;

int PrepareBuffer(DevicePtr& buffer, const void* source, size_t bytes)
{
    void* raw = nullptr;
    auto ret = aclrtMalloc(&raw, bytes, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ACL_SUCCESS, std::printf("aclrtMalloc failed: %d\n", ret); return ret);
    buffer.reset(raw);
    if (source != nullptr) {
        ret = aclrtMemcpy(buffer.get(), bytes, source, bytes, ACL_MEMCPY_HOST_TO_DEVICE);
        CHECK_RET(ret == ACL_SUCCESS, std::printf("aclrtMemcpy H2D failed: %d\n", ret); return ret);
    }
    return ACL_SUCCESS;
}

int CtrmmExample(AclContext& ctx)
{
    aclblasHandle_t rawHandle = nullptr;
    auto status = aclblasCreate(&rawHandle);
    CHECK_RET(status == ACLBLAS_STATUS_SUCCESS, std::printf("aclblasCreate failed: %d\n", status); return status);
    std::unique_ptr<_aclblas_handle, decltype(&aclblasDestroy)> handle(rawHandle, aclblasDestroy);
    status = aclblasSetStream(handle.get(), ctx.Stream());
    CHECK_RET(status == ACLBLAS_STATUS_SUCCESS, std::printf("aclblasSetStream failed: %d\n", status); return status);

    constexpr int m = 2;
    constexpr int n = 2;
    constexpr int lda = 2;
    constexpr int ldb = 2;
    constexpr int ldc = 2;
    const aclblasComplex alpha{0.5f, 0.5f};
    // Column-major: A = [[1+i, 2-i], [0, 3]], B = [[1, 2+i], [i, 1-i]].
    const aclblasComplex hA[lda * m] = {{1.0f, 1.0f}, {0.0f, 0.0f}, {2.0f, -1.0f}, {3.0f, 0.0f}};
    const aclblasComplex hB[ldb * n] = {{1.0f, 0.0f}, {0.0f, 1.0f}, {2.0f, 1.0f}, {1.0f, -1.0f}};
    aclblasComplex hC[ldc * n]{};
    const aclblasComplex expected[ldc * n] = {{-0.5f, 2.5f}, {-1.5f, 1.5f}, {1.0f, 1.0f}, {3.0f, 0.0f}};
    DevicePtr dA(nullptr, aclrtFree), dB(nullptr, aclrtFree), dC(nullptr, aclrtFree);
    auto ret = PrepareBuffer(dA, hA, sizeof(hA));
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = PrepareBuffer(dB, hB, sizeof(hB));
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    ret = PrepareBuffer(dC, nullptr, sizeof(hC));
    CHECK_RET(ret == ACL_SUCCESS, return ret);

    status = aclblasCtrmm(handle.get(), ACLBLAS_SIDE_LEFT, ACLBLAS_UPPER, ACLBLAS_OP_N, ACLBLAS_NON_UNIT,
        m, n, &alpha, static_cast<const aclblasComplex*>(dA.get()), lda,
        static_cast<const aclblasComplex*>(dB.get()), ldb, static_cast<aclblasComplex*>(dC.get()), ldc);
    CHECK_RET(status == ACLBLAS_STATUS_SUCCESS, std::printf("aclblasCtrmm failed: %d\n", status); return status);
    ret = aclrtSynchronizeStream(ctx.Stream());
    CHECK_RET(ret == ACL_SUCCESS, std::printf("aclrtSynchronizeStream failed: %d\n", ret); return ret);
    ret = aclrtMemcpy(hC, sizeof(hC), dC.get(), sizeof(hC), ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ACL_SUCCESS, std::printf("aclrtMemcpy D2H failed: %d\n", ret); return ret);
    for (int col = 0; col < n; ++col) {
        for (int row = 0; row < m; ++row) {
            const int index = col * ldc + row;
            std::printf("C(%d,%d) = %g%+gi\n", row, col, hC[index].real, hC[index].imag);
            CHECK_RET(std::abs(hC[index].real - expected[index].real) <= 1e-6f &&
                std::abs(hC[index].imag - expected[index].imag) <= 1e-6f,
                std::printf("Unexpected result at (%d,%d)\n", row, col); return 1);
        }
    }
    return ACL_SUCCESS;
}

int main()
{
    AclContext ctx(0);
    auto ret = ctx.Init();
    CHECK_RET(ret == ACL_SUCCESS, return ret);
    return CtrmmExample(ctx);
}
```
