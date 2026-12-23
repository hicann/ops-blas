# `aclblasCsbmv` (arch22)

## Operator Overview

`aclblasCsbmv` computes the multiplication of a complex single-precision symmetric banded matrix and a vector:

```text
y = alpha * A * x + beta * y
```

where `A` is a complex64 symmetric banded matrix satisfying `A = A^T`. Mirror elements are copied directly without conjugation, so the semantics of this operator differ from Hermitian banded matrix multiplication.

This file describes the arch22 (`dav-2201`) implementation of `aclblasCsbmv` under `blas/sbmv/arch22/`.

## Product Support Scope

| Product | Implementation Architecture | Supported |
|------|----------|:---:|
| Ascend 950PR | Existing implementation | Supported |
| Ascend 950DT | — | Not yet verified |
| Atlas A3 training products | arch22 | Supported |
| Atlas A3 inference products | arch22 | Supported |
| Atlas A2 training products | arch22 | Supported |
| Atlas A2 inference products | arch22 | Supported |
| Atlas 200I/500 A2 inference products | — | Not supported |
| Other Atlas products | — | Not supported |

This PR adds the arch22 implementation for Atlas A2/A3; the support of Ascend 950PR keeps the existing implementation in the repository.

## API

```cpp
aclblasStatus_t aclblasCsbmv(
    aclblasHandle_t handle, aclblasFillMode_t uplo,
    int n, int k,
    const aclblasComplex* alpha,
    const aclblasComplex* A, int lda,
    const aclblasComplex* x, int incx,
    const aclblasComplex* beta,
    aclblasComplex* y, int incy);
```

`aclblasComplex` uses the complex64 type in the common header file, with a layout of interleaved `real` and `imag` FP32 components. Scalars `alpha` and `beta` are passed in on the Host side; matrix and vector data are located in Device memory, and the invocation is initiated asynchronously on the Stream bound to the handle.

## Banded Storage and Semantics

The matrix stores one triangular band in column-major order:

- `UPPER`: valid elements use `A[k + i - j + lda * j]`, where `i <= j`.
- `LOWER`: valid elements use `A[i - j + lda * j]`, where `i >= j`.
- Unstored mirror elements are read as `A[i][j] = A[j][i]`, without taking the conjugate.
- `lda >= k + 1`; when `k >= n`, the UPPER main diagonal is still located at physical row `k`.
- When `lda` is greater than `k + 1`, the padding area does not participate in the computation.

Vectors support positive, negative, and non-contiguous strides. `incx` and `incy` cannot be zero; `INT_MIN` strides are also rejected to prevent overflow in absolute value computation.

## Implementation Scheme

- The Device uses an AIV-only Kernel, with each Block independently responsible for a group of output rows.
- The Host selects at most `min(n, AIVCoreNum)` Blocks according to the runtime AIV count.
- Narrow-band scenarios are allocated by contiguous rows, preserving access locality; wide-band scenarios are allocated by cyclic rows, balancing the workload of edge rows and interior rows.
- Each output element has only one unique Block write-back, without using atomic operations, cross-core reduction, or an extra workspace.
- Accesses within the stored triangular band are read directly by the physical banded indices; accesses to the mirror half swap the row and column indices and read the same complex value, without negating the imaginary part.
- Wide-band long reductions enable compensated FP32 accumulation; non-finite values fall back to ordinary IEEE addition, to preserve NaN/Inf propagation.
- The A/x read is skipped when `alpha=0`, and the old y read is skipped when `beta=0`; `alpha=0,beta=1` returns success directly.

## Parameter Validation

The Host side validates the following conditions:

- `handle`, `alpha`, `beta`, `A`, `x`, and `y` cannot be null.
- `uplo` must be `ACLBLAS_UPPER` or `ACLBLAS_LOWER`.
- `n >= 0`, `k >= 0`, `k != INT_MAX`, and `lda >= k + 1`.
- `incx != 0` and `incy != 0`, and neither can be `INT_MIN`.
- `n == 0` returns success after the structural parameters, pointers, and address range validations complete, without launching the kernel.
- The byte range computations of A, x, and y must not overflow; both A and x are read-only inputs and can overlap, and y must not overlap with A or x.

Invalid parameters return `ACLBLAS_STATUS_INVALID_VALUE`; a null handle returns the corresponding handle error code; a kernel launch failure returns `ACLBLAS_STATUS_EXECUTION_FAILED`.

## Directory Structure

```text
blas/sbmv/arch22/
├── README.md
├── csbmv_host.cpp
├── csbmv_kernel.cpp
├── csbmv_kernel.h
└── csbmv_tiling_data.h

test/sbmv/csbmv/
├── CMakeLists.txt
├── csbmv_golden.h
├── csbmv_param.h
└── arch22/
    ├── csbmv_npu_wrapper.h
    ├── csbmv_test.cpp
    ├── csbmv_test.csv
    ├── README.md
    ├── run_memcheck.py
    └── run_self_test.py
```

## Build and Run

Execute the following after configuring the CANN environment and connecting an arch22 device:

```bash
bash build.sh --ops=csbmv --soc=ascend910_93
bash build.sh --ops=csbmv --soc=ascend910_93 --run
```

You can also explicitly build the tests using CMake:

```bash
cmake -S . -B build \
  -DSOC_VERSION=ascend910_93 \
  -DBUILD_TEST=ON \
  -DTEST_NAMES=csbmv
cmake --build build --parallel
build/test/sbmv/csbmv/csbmv_test
```

The tests cover UPPER/LOWER, complex real and imaginary parts, `k=0`, `k>=n`, padding, positive and negative strides, alpha/beta fast paths, invalid parameters, NaN/Inf, A/x read-only aliasing, and y-related overlap checks.

## Related Files

- Public API: `include/cann_ops_blas.h`
- Operator family description: `blas/sbmv/README_en.md`
- Test entry: `test/sbmv/csbmv/CMakeLists.txt`
