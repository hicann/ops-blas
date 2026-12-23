# Ger Operator

## Operator Overview

The Ger (Rank-1 Update) operator implements the rank-1 update operation of a matrix.

Mathematical expression:

```text
A = A + alpha * x * y^T
```

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasSger | Single-precision floating-point matrix rank-1 update |
| aclblasCgeru | Single-precision complex matrix rank-1 update without conjugation |

## Operator Execution APIs

### aclblasSger

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasSger(aclblasHandle_t handle, int m, int n, const float *alpha, const float *x, int incx, const float *y, int incy, float *A, int lda)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| m | Input | int | Number of rows of matrix A, Host memory |
| n | Input | int | Number of columns of matrix A, Host memory |
| alpha | Input | const float* (FP32) | Scalar multiplier, Host memory |
| x | Input | const float* (FP32) | Column vector of length m, Device memory |
| incx | Input | int | Stride of vector x, Host memory |
| y | Input | const float* (FP32) | Column vector of length n, Device memory |
| incy | Input | int | Stride of vector y, Host memory |
| A | Input/Output | float* (FP32) | m x n matrix, updated in place, Device memory |
| lda | Input | int | Leading dimension of matrix A, Host memory |

#### Constraint Description

- m >= 0 and n >= 0
- incx != 0 and incy != 0
- When m > 0 and n > 0, incx == INT_MIN or incy == INT_MIN is invalid, and `ACLBLAS_STATUS_INVALID_VALUE` is returned.
- lda >= max(1, m)

### aclblasCgeru

#### Product Support

| Product | Support |
|------|----------|
| Ascend 950PR | Supported |
| Ascend 950DT | Supported |
| Atlas A3 training products / Atlas A3 inference products | Supported |
| Atlas A2 training products / Atlas A2 inference products | Supported |

#### Function Prototype

```cpp
aclblasStatus_t aclblasCgeru(aclblasHandle_t handle, int m, int n, const aclblasComplex* alpha, const aclblasComplex* x, int incx, const aclblasComplex* y, int incy, aclblasComplex* A, int lda)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| m | Input | int | Number of rows of matrix A, Host memory |
| n | Input | int | Number of columns of matrix A, Host memory |
| alpha | Input | const aclblasComplex* | Complex64 scalar multiplier, Host memory |
| x | Input | const aclblasComplex* | Complex64 column vector of length m, Device memory |
| incx | Input | int | Non-zero stride of vector x, Host memory |
| y | Input | const aclblasComplex* | Complex64 column vector of length n, Device memory |
| incy | Input | int | Non-zero stride of vector y, Host memory |
| A | Input/Output | aclblasComplex* | m x n column-major Complex64 matrix, updated in place, Device memory |
| lda | Input | int | Leading dimension of matrix A, Host memory |

`aclblasCgeru` computes `A = A + alpha * x * y^T` without taking the conjugate of y. Positive and negative non-zero strides are supported;
Device data is not accessed when `m == 0`, `n == 0`, or alpha is a complex zero.

For any non-empty vector, the physical storage span is at least `1+(count-1)*|inc|` Complex64 elements, where the count of x is m and
the count of y is n; the units of `incx` and `incy` are both complex elements, and the library does not check the actual length of the underlying allocation. The base pointer convention for negative strides
is consistent with the Netlib folding: when `incx < 0` (or `incy < 0`), `x`/`y` must be passed as the pointer at the low-address end of the physical storage, and logical element
`j` is located at `ptr[(count-1-j)*|inc|]`. For example, when `m=4` and `incx=-2`,
logical `x[0]` is located at `ptr[6]` and `x[3]` is located at `ptr[0]`. Passing parameters according to the common C-BLAS intuition that "element `j` is located at `x+j*incx`,
with negative offsets allowed" yields wrong results.

#### Constraint Description

- m >= 0 and n >= 0
- incx != 0 and incy != 0
- When `incx`/`incy` is `INT_MIN`, it is considered addressable only when the length of the corresponding vector is <= 1 (zero-dimension or single element, with no stepping);
  an `INT_MIN` stride (|INT_MIN| = 2^31) with a length > 1 has a physical span beyond the 32-bit stride carrying domain, and both architectures uniformly reject it at the
  scalar validation phase (before alpha and the zero-dimension quick return) and return `ACLBLAS_STATUS_INVALID_VALUE`
- For a column-major matrix, lda >= max(1, m), not using the column count n as the lower bound
- handle and alpha are not null; x, y, and A are not null in non-quick-return cases
- The additional GM workspace requirement is 0 bytes (all paths of arch35; both the paired-swap byte offset table and the interleaved sign table of arch22 are computed on the fly within UB
  as arithmetic progressions, occupying neither the resident buffer of the handle nor the GM workspace)

#### Invocation Example

The sample code is for reference only. For the detailed compilation and execution process, refer to [Compilation and Running Example](../../docs/en/develop/compile_and_run_example.md).

```cpp
#include <cstdio>
#include <vector>

#include "acl/acl.h"
#include "cann_ops_blas.h"

int main()
{
    constexpr int deviceId = 0;
    constexpr int m = 2;
    constexpr int n = 2;
    constexpr int incx = 1;
    constexpr int incy = 1;
    constexpr int lda = m;
    const aclblasComplex alpha{1.0f, 0.0f};
    const std::vector<aclblasComplex> hostX{{1.0f, 1.0f}, {2.0f, -1.0f}};
    const std::vector<aclblasComplex> hostY{{3.0f, 0.0f}, {0.0f, 2.0f}};
    std::vector<aclblasComplex> hostA(lda * n, {0.0f, 0.0f});

    aclInit(nullptr);
    aclrtSetDevice(deviceId);
    aclrtStream stream = nullptr;
    aclrtCreateStream(&stream);
    aclblasHandle_t handle = nullptr;
    aclblasCreate(&handle);
    aclblasSetStream(handle, stream);

    aclblasComplex* deviceX = nullptr;
    aclblasComplex* deviceY = nullptr;
    aclblasComplex* deviceA = nullptr;
    const size_t xBytes = hostX.size() * sizeof(aclblasComplex);
    const size_t yBytes = hostY.size() * sizeof(aclblasComplex);
    const size_t aBytes = hostA.size() * sizeof(aclblasComplex);
    aclrtMalloc(reinterpret_cast<void**>(&deviceX), xBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(reinterpret_cast<void**>(&deviceY), yBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMalloc(reinterpret_cast<void**>(&deviceA), aBytes, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(deviceX, xBytes, hostX.data(), xBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(deviceY, yBytes, hostY.data(), yBytes, ACL_MEMCPY_HOST_TO_DEVICE);
    aclrtMemcpy(deviceA, aBytes, hostA.data(), aBytes, ACL_MEMCPY_HOST_TO_DEVICE);

    const aclblasStatus_t status =
        aclblasCgeru(handle, m, n, &alpha, deviceX, incx, deviceY, incy, deviceA, lda);
    aclrtSynchronizeStream(stream);
    aclrtMemcpy(hostA.data(), aBytes, deviceA, aBytes, ACL_MEMCPY_DEVICE_TO_HOST);
    std::printf("aclblasCgeru status: %d\n", static_cast<int>(status));

    aclrtFree(deviceX);
    aclrtFree(deviceY);
    aclrtFree(deviceA);
    aclblasDestroy(handle);
    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();
    return status == ACLBLAS_STATUS_SUCCESS ? 0 : 1;
}
```

For a negative-stride invocation, first construct the physical buffer on the Host, then apply for the Device buffer as in the preceding example and perform H2D; the `x` and `y` parameters of `aclblasCgeru` must be passed as Device pointers, and the Host address of `std::vector::data()` cannot be passed directly:

```cpp
// m = 4, incx = -2: logical x = {x0, x1, x2, x3}
std::vector<aclblasComplex> xbuf(1 + (m - 1) * 2);  // Physical length 1+(m-1)*|incx| = 7
xbuf[6] = x0;  // Logical x[0] is located at ptr[(m-1-j)*|incx|]
xbuf[4] = x1;
xbuf[2] = x2;
xbuf[0] = x3;  // Logical x[3] is located at ptr[0], that is, the low-address end of the physical storage
std::vector<aclblasComplex> ybuf(n);

void* deviceXNeg = nullptr;
void* deviceYNeg = nullptr;
const size_t xNegBytes = xbuf.size() * sizeof(aclblasComplex);
const size_t yNegBytes = ybuf.size() * sizeof(aclblasComplex);
aclrtMalloc(&deviceXNeg, xNegBytes, ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMalloc(&deviceYNeg, yNegBytes, ACL_MEM_MALLOC_HUGE_FIRST);
aclrtMemcpy(deviceXNeg, xNegBytes, xbuf.data(), xNegBytes, ACL_MEMCPY_HOST_TO_DEVICE);
aclrtMemcpy(deviceYNeg, yNegBytes, ybuf.data(), yNegBytes, ACL_MEMCPY_HOST_TO_DEVICE);
aclblasCgeru(
    handle, m, n, &alpha, static_cast<const aclblasComplex*>(deviceXNeg), incx,
    static_cast<const aclblasComplex*>(deviceYNeg), incy, deviceA, lda);
aclrtFree(deviceXNeg);
aclrtFree(deviceYNeg);
```

#### Execution Path and Floating-Point Semantics

The Host only performs parameter validation, negative-stride start point folding (`xStart/yStart`), and one-dimensional column splitting:
`colsPerCore = ceil(n / min(n, aivCoreNum))`, with each core processing a segment of contiguous columns; row tiling is not computed.
In the row direction, the kernel traverses with a fixed block of `CGERU_MAX_CHUNK_ROWS = 1024` (generic path).
It quick-returns without launching when m == 0, n == 0, or alpha is a complex zero.

Ascend 950PR/950DT (arch35, SIMT/VF programming model): the RegBase path is selected when the layout is contiguous `incx == 1 && incy == 1 && lda == m`,
`m <= 4096`, and `m * n > 32768`; other layouts select SIMT Cache when the rows and columns of the per-core tile both do not exceed
4096, and DirectGM otherwise. These conditions are layout, core capacity, and workload thresholds, and do not depend on test numbers.

The RegBase path does not slice the row vector, and splits cores only by columns; each core copies in the full x and processes column blocks in a sliding manner according to the UB capacity.
Capacity planning uses 64-bit intermediate values, limiting the total occupancy of x, the matrix column blocks, the parameter buffer, and their alignment padding to within 240 KiB.
If a column cannot fit, it falls back to DirectGM computation of the same tile before applying for the UB buffer.

The SIMT path determines whether any product of the complex multiplication may overflow based on the FP32 exponent; for complex multiplications that may overflow or contain non-finite operands,
independent product evaluation is retained to maintain the Inf/NaN semantics of Netlib BLAS. This protection applies only to the special-value branch, and FMA is not
disabled in the whole file; the regular branch keeps the original optimizations.
The UB scalar write of alpha in RegBase uses `volatile` to retain the actual storage and establishes pipeline order through S→V events,
which differs in purpose from the aforementioned prevention of multiplication-accumulation contraction.

Atlas A2/A3 (arch22, classic vector programming model): a single kernel, splitting cores by columns; within each core, it loops over row fragments, with a fragment length of
`CGERU_ROW_TILE_MAX = 2048` complex numbers (a whole column when m is smaller).

- **Column-based core splitting**: `useCoreNum = min(n, number of AIV cores)` and `colsPerCore = ceil(n / useCoreNum)`, with each core responsible for a segment of
  contiguous columns; each element of A belongs to only one core, so atomic addition or cross-core reduction is not needed.
- **Within a row fragment**: the x fragment is moved into UB once, and `S = (xi, -xr)` is constructed once (paired swap + interleaved signs, with the offset and sign tables computed on the fly by the
  kernel within UB), for reuse by all columns in the fragment; `t = alpha*y[j] = (u, v)` is computed once at the kernel entry
  (the entire y segment is moved into UB when `|incy| == 1`, otherwise scalars are read one by one), and the main loop no longer accesses the GM of y.
- **Two transfer paths**: when both `chunk` and `lda` are integer multiples of 4 (`m % 4 == 0 && lda % 4 == 0`), the column-block path is used
  —one `DataCopyPad` 2D multi-burst moves several columns into 32B-aligned UB slots, rotating among 2/3 slots, accumulating in place column by column and then
  writing back; when the alignment conditions are not satisfied, the per-column 1D path is used—each column is moved into a 32B-aligned slot by one `DataCopyPad` (non-32B tail blocks are padded by hardware),
  with `slotFloats / ceil8(2*chunk)` columns processed per pass, accumulating column by column and then writing back.
- **Per-column computation** (interleaved layout, with A updated in place within UB, of length 2*chunk floats):

  ```text
  acc  = Muls(S, -v)        // (-v*xi, +v*xr)
  acc  = Axpy(acc, X, u)    // (u*xr - v*xi, u*xi + v*xr)
  curA = Add(curA, curA, acc)
  ```

  `u = ar*yr - ai*yi` and `v = ar*yi + ai*yr`, consistent with the rounding order of Netlib `cgeru.f`'s `TEMP = ALPHA*Y(JY)` and
  `A(I,J) = A(I,J) + X(I)*TEMP`. The total UB budget is 192 KiB, and no GM workspace is applied for per invocation.

Floating-point semantics: columns with `ALPHA*Y(J) == 0` are skipped entirely (corresponding to the `IF (TEMP.NE.ZERO)` guard of Netlib cgeru),
avoiding pollution of A by `0*Inf/0*NaN`; other paths deliberately do not implement a "pure real/pure imaginary shortcut", consistent with the
`0*Inf→NaN` behavior of the cblas golden (TC_FL_103).
