# Hpr Operator

## Operator Overview

hpr (Hermitian Packed Rank-1 Update) implements the rank-1 update of a Hermitian matrix in packed format. This operator adds `alpha * x * x^H` to the specified triangular region of the packed Hermitian matrix, and sets the diagonal imaginary parts to zero.

Mathematical expression:

```text
A := alpha * x * x^H + A
```

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasChpr | Single-precision complex Hermitian packed rank-1 update |

## Operator Execution APIs

### aclblasChpr

#### Product Support

- Ascend 950PR: supported
- Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasChpr(aclblasHandle_t handle, aclblasFillMode_t uplo, int n, const float *alpha, const aclblasComplex *x, int incx, aclblasComplex *ap)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| uplo | Input | aclblasFillMode_t | ACLBLAS_UPPER(121) or ACLBLAS_LOWER(122), specifying the triangular region to update, Host memory; other values return `ACLBLAS_STATUS_INVALID_VALUE` when n>0 (quick return without validating uplo when the handle is valid and n=0) |
| n | Input | int | Matrix order, n >= 0, Host memory |
| alpha | Input | const float* (FP32) | Real-valued scalar multiplier pointer, Host/Device memory |
| x | Input | const aclblasComplex* | Input vector pointer, of length at least 1 + (n-1) * abs(incx), Device memory |
| incx | Input | int | Element stride within x, incx != 0 and incx != INT_MIN, Host memory |
| ap | Input/Output | aclblasComplex* | Packed Hermitian matrix pointer, of length n*(n+1)/2, Device memory |

#### Constraint Description

- n >= 0
- incx != 0 and incx != INT_MIN; for a negative stride, reverse traversal starts from the physical offset `(n-1)*abs(incx)`.
- alpha is a real-valued scalar
- alpha supports Host/Device pointer input (issue #849 aligned with the rules of csyr/cher): Host pointers are read directly; Device pointers are read back through internal D2H
- `ap` uses column-compressed storage: the offset of upper-triangle `A(i,j)` is `j*(j+1)/2+i`, and the lower triangle is `j*(2*n-j+1)/2+i-j`.
- The input imaginary parts of diagonal elements are ignored during the update, and the output diagonal imaginary parts are zero; `x` remains read-only.
- arch35 processes parameters in the order of handle, `n<0`, `n=0`, uplo, incx, and alpha/x/ap. A null handle returns `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` with priority; when the handle is valid and `n=0`, success is returned directly and the remaining parameters are not accessed; `alpha=0` with `n>0` returns directly after successful parameter validation, and `ap` remains unchanged.
- For a Host `alpha` in arch35, it is read directly, without triggering scalar D2H synchronization. A Device `alpha` first performs D2H read-back on the handle stream and synchronizes that stream before judging zero; a read-back or synchronization failure returns `ACLBLAS_STATUS_INTERNAL_ERROR`.
- When the Device `alpha` is non-zero, the CHPR kernel is asynchronously dispatched after scalar synchronization; a successful return only means the kernel has been dispatched, and it does not guarantee that `ap` has completed. The handle stream must still be synchronized before reading or releasing `x` or `ap`.

#### arch35 Implementation

The implementation shares the same API and file layout as arch22, located in `blas/hpr/arch35/`: `chpr_host.cpp` handles validation and dispatch,
`chpr_kernel.cpp` implements the Ascend C kernel, and `chpr_kernel.h` and `chpr_tiling_data.h` define the internal dispatch API and parameters.
Adjacent SIMT threads process contiguous elements in packed columns, with column groups assigned cyclically to thread groups; vectors that can be accommodated are cached in UB, and larger vectors use the GM path.
The computation applies for no workspace and does not expand the full matrix. For the test and reproduction steps, see [Chpr Test Description](../../test/hpr/chpr/README_en.md).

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

    const int n = 4;
    float alpha = 1.0f;
    aclblasComplex x[4] = {{1.0f, 2.0f}, {3.0f, 4.0f}, {5.0f, 6.0f}, {7.0f, 8.0f}};
    aclblasComplex ap[10] = {};

    aclblasComplex* dX = nullptr;
    aclblasComplex* dAp = nullptr;
    aclrtMalloc(reinterpret_cast<void**>(&dX), sizeof(x), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(reinterpret_cast<void**>(&dAp), sizeof(ap), ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(dX, sizeof(x), x, sizeof(x), ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(dAp, sizeof(ap), ap, sizeof(ap), ACL_MEMCPY_HOST_TO_DEVICE);

    aclblasChpr(handle, ACLBLAS_UPPER, n, &alpha, dX, 1, dAp);
    aclrtSynchronizeDevice();

    aclrtFree(dX);
    aclrtFree(dAp);
    aclblasDestroy(handle);
    aclrtResetDevice(0);
    aclFinalize();
    return 0;
}
```
