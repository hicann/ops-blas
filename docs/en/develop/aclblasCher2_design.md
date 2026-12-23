# Requirement Background (required)

## Requirement Source

October community task: aclblasCher2 operator development (950). The target code repository is [cann/ops-blas](https://gitcode.com/cann/ops-blas), and the developer is `chilpirate`. Complete the single-precision complex Hermitian rank-2 update capability on Ascend 950PR with CANN 9.1.0 through Ascend C kernel direct invocation.

## Background Introduction

The API aligns with cuBLAS `cublasCher2`, with the numerical golden using Netlib BLAS 3.10.0's `cblas_cher2(CblasColMajor, ...)`. The same-family real-valued Ssyr2 and complex symmetric Csyr2 are already in `blas/syr2`; Cher2 newly adds the conjugation and real-diagonal semantics, reusing the in-repository handle, stream, complex types, and build framework.

# Requirement Analysis (required)

## Requirement Description

Computes `A := A + alpha*x*y^H + conj(alpha)*y*x^H`, with A being a column-major complex64 Hermitian matrix. Only the triangle specified by uplo is accessed, with the other triangle and lda padding retained, and the diagonal imaginary parts being positive zero after the update.

The public API is declared uniquely in `include/cann_ops_blas.h`:

```cpp
aclblasStatus_t aclblasCher2(
    aclblasHandle_t handle, aclblasFillMode_t uplo, const int n,
    const aclblasComplex* alpha, const aclblasComplex* x, const int incx,
    const aclblasComplex* y, const int incy, aclblasComplex* A, const int lda);
```

`aclblasComplex` reuses `{float real; float imag;}` from the common header file. alpha is located on the Host, and x/y/A are located on the Device. A is updated in place, no view is returned, and no parallel platform-private API is introduced.

## Requirement Breakdown

| Item | Implementation Requirement |
|---|---|
| Structural parameters | Valid handle; uplo is UPPER/LOWER; n>=0; incx/incy non-zero; lda>=max(1,n); alpha non-null |
| quick return | After the structural validation completes, SUCCESS is returned when n=0 or alpha=(0,0), without accessing x/y/A and without launching the kernel |
| Vector strides | Non-zero positive and negative strides; for negative strides, elements are taken in reverse per the Netlib physical base address convention |
| Non-null data | Normal solving requires x/y/A to be non-null |
| Triangle and padding | Only the specified triangle participates in reads and writes; the remaining storage is preserved byte by byte |
| Diagonal | The old imaginary parts do not participate in the computation; the imaginary parts are 0 after the update; quick return does not modify the diagonal |
| Asynchronous | Uses the current stream of the handle, and the API does not synchronize the device; the caller retains the storage until the stream completes |
| Self-verification | 1000 original accuracy cases, 200 performance cases, supplemented with normal distribution and random alpha coverage, executed through the real C++ API |

The accompanying `neg_n_invalid_uplo` contains multiple errors simultaneously with an expected INVALID_VALUE, so n<0 precedes the enumeration validation; an invalid uplo with null alpha returns INVALID_ENUM. The accompanying INT_MIN stride case expects INVALID_VALUE per its specification, avoiding abs(INT_MIN) overflow; other positive and negative strides use 64-bit address computation.

# Detailed Design (required)

## Operator Analysis

### Mathematical Formula

For column j, first compute `t1 = alpha*conj(y[j])` and `t2 = conj(alpha*x[j])`.

The non-diagonal specified element is `(A[i,j] + x[i]*t1) + y[i]*t2`; the diagonal real part is `real(A[j,j]) + real(x[j]*t1 + y[j]*t2)`, with the imaginary part written as 0 directly. When both x[j] and y[j] are complex zeros, the non-diagonal of that column is retained per the Netlib semantics, with only the diagonal imaginary part cleared.

### Supported Data Types

alpha, x, y, and A are uniformly complex64. Intermediate multiplication-accumulation uses FLOAT32, with half-precision downgrades prohibited; SIMT uses explicit FLOAT32 intermediate value rounding, and AIV uses separated MicroAPI multiplication and addition/subtraction, preserving the rounding and special-value propagation order of the reference expressions.

### Supported Shapes

The physical span of A is `lda*n`, with element address `A[i+j*lda]`; x/y have at least `1+(n-1)*abs(inc)` complex elements. The original C ABI cannot infer the actual allocated lengths, and the caller guarantees valid storage. The Host checks the matrix byte span for overflow. Runtime n supports 0, 1, and general sizes.

## Operator Implementation

### Implementation Scheme

#### 3.2.1 Host-side design

1. Validate handle, n, uplo, incx/incy, lda, and alpha; return the existing in-repository status codes.
2. Check for valid quick returns; for non-empty computation, validate x/y/A and spans further.
3. Query the platform AIV core count, and obtain the stream of the handle.
4. The AIV vector path is taken when `incx=incy=1` and `256<=n<=4096`; the generic SIMT path is taken otherwise. The selection basis is only layout, scale, and platform information.
5. One non-null invocation launches one computation kernel. No CPU fallback, no Device result read-back, and no extra operator workspace.

Tiling passes n, lda, uplo, the real/imaginary parts of alpha, 64-bit incx/incy, and the SIMT thread count. SIMT uses 32 to 256 threads per block, rounded up by n to 32; the core count does not exceed the actual AIV core count and the column count. The AIV core count is taken as the actual core count rounded down to a multiple of 8, matching the lower-triangle UB alignment strategy.

#### 3.2.2 Kernel-side design

**Generic path:** each block processes several columns by `j=blockIdx+k*gridDim`, with threads assigned the rows within the specified triangle of that column. The positive stride offset is `i*inc`; the negative stride offset is `(n-1-i)*(-inc)`. A uses 64-bit column-major addresses. Each output has only one writer, and the unspecified triangle does not enter the memory access branch.

x/y/A only require the 4-byte natural alignment of the common `aclblasComplex`. SIMT checks x/y at runtime:
when both are 8-byte aligned, the original float2 loads are used, otherwise the real and imaginary parts are read per float; A is always read and written as scalars.
The two loading methods reuse the same complex operations and rounding order, without raising the alignment requirements of the caller.

**Contiguous vector path:** based on the same-family AIV implementation, x/y are DMA transferred into UB with exact lengths and de-interleaved into real/imaginary planes, with t1/t2 of each column precomputed. The cores process mutually non-overlapping columns, with A transferring in only the selected contiguous range of that column, performing complex multiplication-accumulation using MicroAPI registers, and then DMA writing back by the actual byte length. Tail padding occurs only within UB.

The lower triangle shifts the vector start by core number mod 8, with the column stride being a multiple of 8, keeping the subsequent SoA row sub-views 32-byte aligned. Each plane has a capacity of 4160 floats, with 10 planes totaling 166400 bytes. Beyond the size limit of 4096, the generic path is used directly, without relying on fixed UB capacity to handle arbitrarily large vectors.

Both paths explicitly handle the diagonal and zero-column branches. The diagonal uses only the old real part, forcing the write-back of a zero imaginary part. The AIV guarantees the UB reuse and write-back order through DMA/vector/scalar synchronization; cross-core splitting is by column, with no atomic accumulation.

### Project Organization

| Location | Content |
|---|---|
| `include/cann_ops_blas.h` | The uniquely added public declaration |
| `blas/syr2/arch35/cher2_host.cpp` | Parameter contract, path selection, asynchronous scheduling |
| `blas/syr2/arch35/cher2_tiling_data.h` | Tiling and launch conventions |
| `blas/syr2/arch35/cher2_kernel.cpp` | Generic SIMT implementation |
| `blas/syr2/arch35/cher2_aiv_kernel.cpp` | Contiguous input vector implementation |
| `test/syr2/cher2/arch35/` | CSV, GPU baseline, GTest |
| `test/syr2/cher2/` | Parameter reading, CBLAS comparison, README, test CMake integration, accuracy verification, and msprof collection scripts |

The build reuses the in-repository filtering mechanism by file name prefix and architecture, with tests registered through `ops_blas_add_gtest_tests`. Formal self-verification logs, reports, and screenshots are delivered to a personal private repository, not placed into the upstream source directory.

## Supported Hardware

| Chip Version | Support |
|---|---|
| Ascend 950PR | Supported |

## Operator Constraints and Limitations

Only the complex64, column-major, and incx/incy/lda layouts agreed by the task are supported; no broadcast. alpha is a Host pointer, with no device pointer probing or D2H scalar reads. The caller guarantees the operand storage and asynchronous lifecycle.

# Maintainability and Testability Analysis

## Accuracy Standards / Performance Standards

| Standard | Determination | Source |
|---|---|---|
| Golden | Netlib BLAS 3.10.0 `cblas_cher2`, CblasColMajor | Task specification §3.1/§3.2 |
| Regular accuracy | Real/imaginary parts each atol=rtol=2^-13, matched_ratio>=0.99; max_abs<=max(0.01,32*ULP) | Task specification §3.2 and the specified opbase standard |
| Non-finite values | Non-finite values counted in a separate column: NaN/NaN, same-sign Inf, and NaN/Inf are equivalent; finite/non-finite are not equivalent | Task specification §3.2 |
| Completeness | Selected triangle comparison; NaN payload sentinels of the unreferenced triangle/padding checked byte by byte; x/y read-only checks | Task specification §3.2/§3.5 |
| Performance | Per-case GPU mean elapsed time / NPU kernel mean elapsed time >= 0.4 for all 200 cases; using msprof op task duration | Task specification §3.3 |
| Sampling | 60 valid kernel samples collected per case after 5 warm-ups and averaged arithmetically; each 20-kernel range of msprof op additionally performs 5 tool warm-ups, satisfying the accompanying guide's >50 rule | Task specification and accompanying test guide |
| Memory | The task specification does not require a memory acceptance report; the upstream mssanitizer instrumented check is retained, with a fixed regression of 27 contracts/representative shapes and 4 traversal boundaries, verifying the complete GTest execution and paired error-free check records of SIMT/AIV positive numbers | Task specification §3.4 and the upstream integration gate |

The original 1000-case accuracy CSV keeps its parameters and uniform distribution semantics, with paired normal distribution executions added, covering 50% uniform and 50% normal for the random inputs of x/y/A. Another 32 random alpha cases cover independent sampling of the real and imaginary parts, with 16 each for uniform/normal. Fixed alpha boundary scenarios continue to use the original values. The performance list and GPU baseline keep their original values, paired with contiguous layouts per the original input rule.

C++ loading and Python verification separately fix checks of the original CSV totaling 1200 rows, 1000 accuracy rows, 200 performance rows, and name uniqueness,
with Python additionally rejecting missing/extra fields, and fixing checks of the 2233 expanded test names, preventing the CSV from shrinking together with the test set.
The retained 148 upstream regressions are run separately, covering 4-byte alignment, positive/negative large strides, special values, and dispatch boundaries;
`run_memcheck.py` checks per fixture in separate processes, with commands and log formats in the test README. Old acceptance reports do not replace the newly added verification results.

The accuracy pass counts are based on the actual GTest results and the per-case real/imaginary metrics. The complete test contains 2233 items, of which 200 are single-update numerical comparisons of performance cases. Performance is parsed from native msprof data, excluding the GTest whole-case wall-clock time, input restoration, and other computation; sample counts, orders, and failure states are checked. Performance uses MSTX range collection, with 20 kernels per range and 3 ranges per case; only the native Task Duration of msprof op is included in the mean. Container device mapping adaptation only lets the profiler obtain the device number through the public aclrtGetDevice, without changing the operator, frequency, or duration. Multiple profilings use new output directories, with the final report retaining the original CSV, commands, and stdout/stderr, with results corresponding to the committed version.

## Compatibility Analysis

New function declarations and the arch35 implementation are added, reusing the existing public complex types, without modifying the Ssyr2/Csyr2 APIs or implementations. Other product lines share this public declaration; their implementations are integrated independently per their own tasks. This task only declares Ascend 950PR support.

## Delivery and Reproduction

Provide the design document, test code and README, self-verification steps, accuracy/performance logs and report materials, raw msprof evidence, and screenshots per the official template. The development side fills in the accuracy and performance XLSX report based on the real-device results; the user fills in the platform acceptance page. The personal private repository invites `Ascend-CANN` as developer, providing the personal code repository, branch, operator directory, and complete commit links.

References: [Netlib Cher2](https://www.netlib.org/blas/cher2.f), [ops-blas contribution guide](https://gitcode.com/cann/ops-blas/blob/master/CONTRIBUTING.md), [community task process](https://gitcode.com/org/cann/discussions/39). The performance numbers in this design are acceptance targets, with actual results to be submitted separately in the real-device report after completion.
