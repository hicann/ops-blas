# aclblasCgetrfBatched (Ascend 950PR / 950DT)

Batched single-precision complex LU factorization. The input is a column-major complex64 square matrix, with L/U written back in place; the unit diagonal of L is not stored separately. Both pivot and no-pivot modes are supported.

## API

The public declaration is located in `include/cann_ops_blas.h`:

```cpp
aclblasStatus_t aclblasCgetrfBatched(
    aclblasHandle_t handle, int n, aclblasComplex* const Aarray[],
    int lda, int* PivotArray, int* infoArray, int batchSize);
```

| Parameter | Meaning |
| --- | --- |
| handle | Valid operator handle, using its stream for asynchronous execution |
| n | Order of each square matrix, required to be n ≥ 0 |
| Aarray | Array of matrix pointers on the Device; each matrix is also located on the Device and the matrices cannot overlap |
| lda | Inter-column span, required to be lda ≥ max(1, n), with inter-column padding supported |
| PivotArray | n × batchSize 1-based pivot numbers on the Device; pivoting is not performed when null |
| infoArray | batchSize integers on the Device; 0 indicates success, and a positive value indicates the position of the first zero pivot |
| batchSize | Number of batches, required to be batchSize ≥ 0 |

The pivot is selected as the maximum value of `|re| + |im|` in the current column, with the first row taken in case of a tie. Singular matrices are still processed, the API returns SUCCESS, and the specific status is expressed by info. Pivot mode requires infoArray to be non-null; no-pivot mode allows infoArray to be null.

handle, n, batchSize, and lda are checked first, followed by handling the no-operation return of n=0 or batchSize=0. A null handle returns HANDLE_IS_NULLPTR, and invalid parameters return INVALID_VALUE. The stream should be synchronized before reading the result.

The implementation selects the processing method according to the vector width, on-chip capacity, and contiguous size ranges, and does not match by test number, random seed, or specified order.

## Supported Products

| Product | Support |
| --- | --- |
| Ascend 950PR / Ascend 950DT (arch35) | Supported |
| Atlas A2/A3 (arch22) | Not supported by this implementation |
| Ascend 310P (arch20) | Not supported by this implementation |

## Invocation Example

The following invocation snippet assumes that the caller has created the device context, handle, and stream, and has prepared the device memory.
`deviceMatrices` itself and each of its matrix pointers point to device memory; the matrices are stored in column-major order.
`devicePivots` holds at least `n * batchSize` integers, and `deviceInfo` holds at least `batchSize` integers.

```cpp
#include "acl/acl.h"
#include "cann_ops_blas.h"

aclblasStatus_t FactorBatch(
    aclblasHandle_t handle, aclrtStream stream, int n,
    aclblasComplex* const deviceMatrices[], int lda,
    int* devicePivots, int* deviceInfo, int batchSize)
{
    if (handle == nullptr) {
        return ACLBLAS_STATUS_HANDLE_IS_NULLPTR;
    }
    const auto status = aclblasSetStream(handle, stream);
    if (status != ACLBLAS_STATUS_SUCCESS) {
        return status;
    }
    return aclblasCgetrfBatched(
        handle, n, deviceMatrices, lda, devicePivots, deviceInfo, batchSize);
}
```

A successful invocation means the computation has been submitted. The caller should check the
return value of `aclrtSynchronizeStream(stream)` before reading the result or releasing the device memory above. Then copy the matrices, pivots, and status back to the host,
and check the result corresponding to each `deviceInfo`. Passing a null `devicePivots` enables no-pivot mode.

The matrix addresses and batched pivot addresses are computed in 64 bits. If the inter-column padding exceeds the representation range of the DMA stride field,
the generic path supporting that span is automatically adopted; the input matrices and output buffers must still be fully allocated by the caller.
