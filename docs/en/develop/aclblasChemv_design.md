# Requirement Background (required)

## Requirement Source

This design corresponds to the "CANN Training Camp HIT Shenzhen - aclblasChemv operator development (950)" task, implementing the single-precision complex Hermitian matrix-vector multiplication API `aclblasChemv` of the Ascend 950PR platform in ops-blas.

The implementation directory is `blas/symv/arch35/`, the test directory is `test/symv/chemv/arch35/`, and the development environment is CANN 9.1.0.

## Background Introduction

### aclblasChemv operator implementation optimization

A Hermitian matrix satisfies the conjugate symmetry relation, requiring only the upper or lower triangle to be stored. During computation, the specified triangle is read according to `uplo`, with the other side's elements restored by the conjugation relation, and the imaginary parts of diagonal elements treated as zero.

This implementation uses Ascend C kernel direct invocation. Contiguous vectors and common coefficient combinations use SIMD vector computation, and generic coefficients and strides use SIMT, implementing the matrix-vector multiplication and the in-place update of the output vector.

### Analysis of the aclblasChemv implementation status

| Parameter | Meaning | Type and Location | Constraint |
|---|---|---|---|
| handle | BLAS context and execution stream | Host handle | Created by aclblasCreate |
| uplo | Stored triangle of the matrix | Host enumeration | ACLBLAS_UPPER or ACLBLAS_LOWER |
| n | Matrix order | Host int | n≥0 |
| alpha, beta | Complex coefficients | Host complex64 pointers | Valid when n>0 |
| A | Hermitian matrix | Device complex64 pointer | Column-major, with physical shape lda×n |
| lda | Leading dimension | Host int | lda≥n when n>0 |
| x | Input vector | Device complex64 pointer | Logical length n |
| incx, incy | Vector element strides | Host int | Non-zero and not INT_MIN |
| y | Input and in-place output vector | Device complex64 pointer | Logical length n |

The implementation contains two execution paths:

- `alpha=(1,0)`, `beta=(0,0)`, `incx=incy=1`: the RegBase SIMD path, using adaptive row blocks and a triple-buffered transfer pipeline.
- Other coefficient and stride combinations: the SIMT path, with each thread independently computing one output element.

### Functional analysis of the aclblasChemv operator

Computes `y = alpha × A × x + beta × y`. Inputs, outputs, and scalars are all complex64, with float32 used for each of the real and imaginary parts. The output is written back to the logical element positions of y, supporting lda padding and positive/negative vector strides.

# Requirement Analysis (required)

## Requirement Description

Implement `aclblasChemv` on Ascend 950PR / CANN 9.1.0, supporting Hermitian matrix semantics, upper/lower triangle selection, signed strides, and the asynchronous execution stream.

Netlib BLAS/CBLAS 3.10.0 is used to generate reference results. Performance is benchmarked against the cuBLAS GPU baseline provided by the task, with all 200 performance cases satisfying `GPU time / NPU time ≥ 0.4` respectively.

## Requirement Breakdown

1. Declare the API in the common header file `include/cann_ops_blas.h`.
2. Implement column-major addressing, conjugate completion, diagonal imaginary part ignoring, and positive/negative strides.
3. Complete the handle, dimension, enumeration, stride, and pointer validations in the API order.
4. Handle special branches such as n=0, alpha=0, and beta=0/1, reducing unnecessary data access.
5. Submit kernels asynchronously on the stream bound to the handle.
6. Improve computation efficiency with multi-core splitting, triple buffering, and vectorization.
7. Complete the original 1000 accuracy cases, the 200 performance cases, and supplementary tests.

# Detailed Design (required)

## Operator Analysis

### Mathematical Formula

The r-th output element is:

`y[r] = alpha × Σ(j=0…n−1) H(r,j) × x[j] + beta × y[r]`

where `H(r,r)=Re(A[r+r×lda])`. When `uplo=UPPER`:

- r<j: `H(r,j)=A[r+j×lda]`.
- r>j: `H(r,j)=conj(A[j+r×lda])`.

When `uplo=LOWER`, the directions of direct reading and conjugate reading are reversed.

The physical offset of logical element i of a vector is:

`index(i,n,inc) = (inc<0 ? (1−n)×inc : 0) + i×inc`

The caller passes in the start address of the physical array. Address computation is first promoted to int64, and then multiplication and addition are performed.

### Supported Data Types

`aclblasComplex` is used to represent complex64, with members real and imag both being float32. alpha and beta use Host scalar pointers, and A, x, and y use Device pointers.

### Supported Shapes

- A: logical shape n×n, physical storage shape lda×n, column-major.
- x, y: logical length n; when n>0, the physical storage length is at least `1+(n−1)×abs(inc)`.
- n: specified at runtime, returning directly when n=0.
- incx, incy: positive and negative non-zero strides are supported, with values not INT_MIN.

## Operator Implementation

### Implementation Scheme

```cpp
aclblasStatus_t aclblasChemv(
    aclblasHandle_t handle, aclblasFillMode_t uplo, int n,
    const aclblasComplex* alpha, const aclblasComplex* A, int lda,
    const aclblasComplex* x, int incx, const aclblasComplex* beta,
    aclblasComplex* y, int incy);
```

The Host, kernel, and tiling parameters are located in `chemv_host.cpp`, `chemv_RegOrdered.cpp`, and `chemv_tiling_data.h` respectively. The Host passes n, lda, uplo, row block size, thread count, vector strides, and the four scalar components through `ChemvTilingData`.

#### 3.2.1 Host-side design

The parameter processing order is as follows:

1. `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` is returned when handle is null.
2. `ACLBLAS_STATUS_INVALID_VALUE` is returned when n<0; success is returned when n=0.
3. Check uplo, lda, strides, and the alpha/beta pointers.
4. Read the scalars; return success when alpha=0 and beta=1.
5. Check y; check A and x when alpha is non-zero.
6. Obtain the available AIV core count, construct the tiling parameters, and launch the kernel on the stream bound to the handle.

An invalid uplo returns `ACLBLAS_STATUS_INVALID_ENUM`; other invalid parameters return `ACLBLAS_STATUS_INVALID_VALUE`. `ACLBLAS_STATUS_EXECUTION_FAILED` is returned when the available AIV core count is zero.

##### 1. Core splitting strategy

Let the available AIV core count be C. The SIMD path selects 16, 32, or 64 rows upward as the row block size R according to `ceil(n/C)`, with a maximum of 64 rows.
The row group count is `G=ceil(n/R)`, and the launched core count is `B=min(G,C)`. The SIMT path uses 32-row splitting and a 32-thread configuration.

The SIMD path assigns tasks by row group. Letting `q=G/B` and `r=G%B`: UPPER assigns the remainder groups to the first r cores, and LOWER assigns them to the last r cores, to balance the different mirror access volumes of the two sides.

When q=1 and r>1, head-tail pairing is performed for the dual-group cores:

- UPPER: core c<r processes group c and `2r−1−c`.
- LOWER: letting `j=c−(B−r)`, the dual-group cores process groups `G−2r+j` and `G−1−j`.

Other cases use contiguous group assignment. Each output row is computed and written back independently by one core.

##### 2. Data blocking and memory optimization strategy

The column block size is 64, and the maximum row block is 64. The UB matrix row span is 136 floats, that is, 544 bytes, balancing 32-byte alignment and bank mapping.

A and x use a TQue of depth 3. Two actual column blocks are prefetched first, with the next block prefetched before consuming the current block in each round, connecting transfer and computation through FIFO and queue events. The corresponding slot is released after computation completes.

Rectangles fully within the stored triangle use strided `DataCopyPad` batch transfer; diagonal-crossing blocks are transferred by the valid triangle range. The diagonal path transfers one real-part float per element, skipping the imaginary parts in GM.

When aligning the suffix range does not increase the column block count, the end position of the first block is aligned to a 64-column boundary. The prefetch cursor and the consumption cursor advance by the actual column counts respectively, covering the short first block and tail blocks, while keeping the column access order.

The UB budget of the maximum row block is as follows:

| Buffer | Bytes per Slot | Slots | Total Bytes |
|---|---:|---:|---:|
| A column blocks, 64×136 floats | 34816 | 3 | 104448 |
| x original and pre-multiplied values | 1024 | 3 | 3072 |
| Diagonal real parts and padding | 2048 | 1 | 2048 |
| Current row x, output, state, mirror | 512 | 1 each, 4 in total | 2048 |
| Total | — | — | 111616 |

The VECIN queue occupies 8 physical slots in total: A×3, x×3, diag×1, and xRow×1. The output uses queues of an independent direction. Each core retains its own accumulation state and mirror parts, with output rows independent of each other.

##### 3. Tiling key planning strategy

This operator uses kernel direct invocation, selecting the execution branch through uplo, row block size, and scalar parameters in `ChemvTilingData`:

- Contiguous vectors and common coefficient combinations select the SIMD path.
- Generic parameters select the `ChemvCompute<true/false>` SIMT path.
- The quick returns of n=0, alpha=0 with beta=1 are completed by the Host.

#### 3.2.2 Kernel-side design

The kernel type is AIV_ONLY. The SIMD path manages transfer-in, computation, and write-back through TPipe, using Gather and DeInterleave to split the complex real and imaginary parts, and taking the conjugate on mirror paths.

Each output element keeps the column order and computation grouping of the reference implementation: LOWER processes the direct contribution, the diagonal, and the mirror parts in order; UPPER processes the diagonal, the mirror, and the direct contribution in order. A PIPE_V barrier completes the vector computation synchronization at the end of each phase.

The SIMT path launches a 32-thread VF through `asc_vf_call`, with each thread computing one output row. The A/x read is skipped when alpha=0, and the old y read is skipped when beta=0. Complex multiplication uses `fmaf(a,b,0.0f)` to compute the products separately before addition and subtraction, retaining the rounding order of float32.

Kernel compilation uses `-ffp-contract=off` and `-fno-fast-math`.

### Performance Optimization and Measured Results

The main optimizations include adaptive row blocks, head-tail pairing of dual-group cores, matrix batch transfer, suffix column block alignment, and the triple-buffered pipeline. These optimizations improve inter-core load balance, transfer counts, and computation overlap respectively, while keeping the accumulation order of each output element.

On Ascend 950PR / CANN 9.1.0, all 200 performance cases passed. Partial results are as follows:

| Case | GPU Time μs | NPU Mean of First 10 μs | NPU Mean of All 60 μs | Upper Limit μs |
|---|---:|---:|---:|---:|
| TC_PF_1001 | 9.771000 | 7.450900 | 7.446550 | 24.427500 |
| TC_PF_1002 | 14.071000 | 13.230600 | 13.211350 | 35.177500 |
| TC_PF_1003 | 18.284000 | 36.606300 | 36.693167 | 45.710000 |
| TC_PF_1004 | 40.722000 | 87.735799 | 87.730884 | 101.805000 |
| TC_PF_1183 | 40.890000 | 100.690500 | 100.187617 | 102.225000 |

## Supported Hardware

| Product | Supported | Software Environment |
|---|---|---|
| Ascend 950PR | Supported | CANN 9.1.0 |

## Operator Constraints and Limitations

- n≥0; lda≥n when n>0, and incx/incy are non-zero and not INT_MIN.
- alpha/beta use Host scalar pointers, and A/x/y use Device buffers.
- The caller provides independent storage for x and y, with the buffers remaining valid until the stream completes.
- It returns directly when n=0; A/x/y can be null when alpha=0 and beta=1.
- A/x can be null when alpha=0; y still needs to provide writable output space when beta=0.
- Synchronize the stream bound to the handle before reading the result.

# Maintainability and Testability Analysis

## Accuracy Standards / Performance Standards

| Item | Standard | Test Result |
|---|---|---|
| Accuracy | Real and imaginary parts verified separately; atol=rtol=2^-13; finite-value match ratio ≥0.99, maximum absolute error ≤0.01; MERE/MARE and special-value checks executed simultaneously | 1002/1002 items passed |
| Performance | All 200 cases satisfy GPU/NPU≥0.4 respectively; 60 samples per case, with the arithmetic means of the first 10 and all 60 reported | 200/200 items passed |
| Standard build | `bash build.sh --ops=chemv --soc=ascend950 --run` | Build succeeded, with 1202/1202 correctness tests passed |
| Independent memory metrics | Not involved in the task specification §3.4 | Not involved |

Accuracy tests include the original 1000 cases, handle validation, and random scalar tests. The random scalar test internally executes 128 groups of computation, covering uniform and normal distributions. Tests cover the upper and lower triangles, lda padding, positive and negative strides, quick returns, NaN/Inf, and stride holes.

Performance uses the `Task Duration(us)` of `msprof op`. The application performs 5 warm-ups and then 60 valid samples; the tool performs 5 extra replay warm-ups per sample, totaling 300 tool warm-ups per case.

For the build and reproduction methods, see `test/symv/chemv/arch35/README.md`, and for the test summary, see `docs/en/develop/aclblasChemv_validation.md`.

## Compatibility Analysis

The common header adds the `aclblasChemv` declaration, reusing the existing BLAS handle, execution stream, complex types, and status codes. The existing Ssymv/Csymv APIs keep their original signatures, with the arch35 implementation registered through the repository build framework. Tests use Netlib BLAS/CBLAS 3.10.0 as the golden, integrated into the existing GTest and merged test entries.
