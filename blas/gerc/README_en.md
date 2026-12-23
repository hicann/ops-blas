# Gerc Operator

## Operator Overview

`aclblasCgerc` completes the conjugated rank-1 update of a single-precision complex matrix:

```text
A := alpha * x * conj(y)^T + A
```

Matrix `A` is stored in column-major order. For each `0 <= i < m` and `0 <= j < n`, the update formula is:

```text
A(i,j) := A(i,j) + alpha * x(i) * conj(y(j))
```

## Operator Execution APIs

### aclblasCgerc

#### Product Support

- Ascend 950PR: supported
- Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasCgerc(
    aclblasHandle_t handle, int m, int n, const aclblasComplex* alpha,
    const aclblasComplex* x, int incx, const aclblasComplex* y, int incy,
    aclblasComplex* A, int lda);
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|-----------|----------|------|
| handle | Input | aclblasHandle_t | aclBLAS handle, cannot be `nullptr` |
| m | Input | int | Number of rows of matrix `A`, required to be `m >= 0` |
| n | Input | int | Number of columns of matrix `A`, required to be `n >= 0` |
| alpha | Input | const aclblasComplex* | Host-side complex scalar, cannot be `nullptr` |
| x | Input | const aclblasComplex* | Device-side complex vector, with a logical length of `m` |
| incx | Input | int | Element stride of `x`, supporting any non-zero positive or negative integer |
| y | Input | const aclblasComplex* | Device-side complex vector, with a logical length of `n` |
| incy | Input | int | In non-empty computation, Arch22 requires `incy == 1`; Arch35 supports any non-zero positive or negative integer |
| A | Input/Output | aclblasComplex* | Device-side column-major complex matrix, updated in place |
| lda | Input | int | Leading dimension of `A`, required to be `lda >= max(1, m)` |

A negative `incx` on Arch22 and Arch35, and a negative `incy` on Arch35, all follow BLAS semantics,
traversing from the corresponding reverse logical start point in the physical array. Non-empty computation of Arch22 requires `incy == 1`. A vector requires at least
`1 + (length - 1) * abs(inc)` allocated complex elements.

#### Constraints and Behavior

- Parameter validation precedes quick return.
- `handle == nullptr` returns `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` with priority; other invalid parameters return
  `ACLBLAS_STATUS_INVALID_VALUE`, even if a quick return would have been possible afterwards.
- `incx/incy == 0` is invalid; a negative stride is not a no-op, but participates in the computation from the reverse BLAS logical start point.
- The lower bound of `lda` comes from the `m` valid rows of each column of the column-major matrix, so it is `max(1,m)`; it is independent of the column count `n`.
- When `m == 0`, `n == 0`, or `alpha == (0, 0)`, the computation is not started and success is returned.
- In non-empty computation, `x`, `y`, and `A` cannot be `nullptr`.
- The computation is asynchronously submitted to the stream bound to `handle`; call `aclrtSynchronizeStream` before reading the output.
- The input/output data type is `COMPLEX64`, that is, two adjacent FP32 components represent the real and imaginary parts in sequence.

#### Ascend 950PR Implementation Description

- This adds the `arch35` implementation, reusing the existing `aclblasCgerc` declaration in the public header file `include/cann_ops_blas.h`;
  the API has no `uplo`, `trans`, `diag`, or `side` parameters.
- The updates of the cores are mutually exclusive matrix regions, written back to `A` in place directly, without using an additional GM workspace. The temporary data of the SIMD path is
  allocated by `TPipe` in the intra-core UB, and the SIMT path uses thread-local scalars, so the handle workspace does not need to be requested or read.
- The SIMD path is selected when the layout is contiguous, `alpha=(1,0)`, and the row count satisfies the vector alignment and UB capacity constraints; other inputs go through the
  generic SIMT path, including negative strides and `lda` padding. The selection conditions are derived from the input, the number of device cores, and the UB capacity,
  and do not depend on test case numbers or specific matrix sizes.
- The SIMT complex outer product retains `volatile` FP32 product intermediate values, forming an independent evaluation boundary before component addition/subtraction, to preserve the
  non-fused operation and the overflow and Inf/NaN propagation semantics; this is retained together with the file-level `-ffp-contract=off` compilation option.

#### Invocation Example

The following example omits Host/Device data copying and error handling:

```cpp
#include "acl/acl.h"
#include "cann_ops_blas.h"

int main()
{
    aclInit(nullptr);
    aclrtSetDevice(0);

    aclrtStream stream = nullptr;
    aclrtCreateStream(&stream);
    aclblasHandle_t handle = nullptr;
    aclblasCreate(&handle);
    aclblasSetStream(handle, stream);

    constexpr int m = 4;
    constexpr int n = 4;
    constexpr int lda = m;
    aclblasComplex alpha{1.0F, 0.0F};
    aclblasComplex* dx = nullptr;
    aclblasComplex* dy = nullptr;
    aclblasComplex* dA = nullptr;
    aclrtMalloc(reinterpret_cast<void**>(&dx), m * sizeof(aclblasComplex), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(reinterpret_cast<void**>(&dy), n * sizeof(aclblasComplex), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(reinterpret_cast<void**>(&dA), lda * n * sizeof(aclblasComplex), ACL_MEM_MALLOC_HUGE_FIRST);

    aclblasCgerc(handle, m, n, &alpha, dx, 1, dy, 1, dA, lda);
    aclrtSynchronizeStream(stream);

    aclrtFree(dx);
    aclrtFree(dy);
    aclrtFree(dA);
    aclblasDestroy(handle);
    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return 0;
}
```
