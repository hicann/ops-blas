# GemmEx, SgemmEx, CgemmEx

Computes the column-major matrix `C = alpha * op(A) * op(B) + beta * C`. `op(A)` is m×k, `op(B)` is k×n, and C is m×n. Operation N keeps the original matrix, T transposes, and C conjugate-transposes; for real values, C is equivalent to T, and for complex values, C negates the imaginary part.
In CgemmEx of arch35, when A and B are complex and `Ctype=ACL_FLOAT`, C stores only the real part of the complex result on the right side of the formula, and the imaginary part is not written to C.

## Products and Types

| API | Atlas A2/A3 (arch22) | Ascend 950PR/950DT (arch35) |
|---|---|---|
| aclblasGemmEx | FLOAT32, with all three matrix types being ACL_FLOAT | Type combinations of the existing arch35 implementation |
| aclblasSgemmEx | FLOAT32, with all three matrix types being ACL_FLOAT | FLOAT32 |
| aclblasCgemmEx | COMPLEX64, with all three matrix types being ACL_COMPLEX64 | Retains the existing real-valued/complex and half-precision combinations; unified public aclDataType API |

arch22 supports the Atlas A2/A3 series. For the real-device self-test scope and the final results of the current submission, see the self-acceptance report. The task allows covering one model. If A3 has not been tested, the architecture support must not be described as A3 tested. The GemmEx of arch22 accepts only `ACLBLAS_COMPUTE_32F` and `ACLBLAS_GEMM_DEFAULT`. Other valid dtypes or unsupported combinations return NOT_SUPPORTED, and invalid dtype values return INVALID_VALUE, without implicit conversion to FP32.

The arch35 GemmEx retains the existing combinations: FP16/FP16/FP16 with `ACLBLAS_COMPUTE_16F` or `ACLBLAS_COMPUTE_32F`, BF16/BF16/BF16 and FLOAT/FLOAT/FLOAT with `ACLBLAS_COMPUTE_32F`, and FP8 E4M3FN/E5M2 input combinations with FP16 output and `ACLBLAS_COMPUTE_32F`. These existing paths are not part of the arch22 real-device verification results of this task.

## Public APIs

The declarations are unified in `include/cann_ops_blas.h`. GemmEx has 19 parameters; SgemmEx and CgemmEx have 17 parameters, including the dtypes of the three matrices but not computeType/algo. Callers of the old 15-parameter SgemmEx need to migrate. The private dtype values 0/1/2/3 of the old 950 CgemmEx are migrated to the public ACL_FLOAT/ACL_COMPLEX64/ACL_FLOAT16/ACL_COMPLEX32 respectively; the integer semantics of the two enumerations differ, so callers must update the types and recompile, and cannot force-cast the original values. The internal storage enumerations, supported combinations, and existing computation implementations of 950 are retained. The A2 real-device test of this task does not equal 950 hardware verification.

```cpp
aclblasStatus_t aclblasGemmEx(
    aclblasHandle_t handle, aclblasOperation_t transA, aclblasOperation_t transB,
    int m, int n, int k, const void* alpha,
    const void* A, aclDataType Atype, int lda,
    const void* B, aclDataType Btype, int ldb, const void* beta,
    void* C, aclDataType Ctype, int ldc,
    aclblasComputeType_t computeType, aclblasGemmAlgo_t algo);

aclblasStatus_t aclblasSgemmEx(
    aclblasHandle_t handle, aclblasOperation_t transA, aclblasOperation_t transB,
    int m, int n, int k, const float* alpha,
    const void* A, aclDataType Atype, int lda,
    const void* B, aclDataType Btype, int ldb, const float* beta,
    void* C, aclDataType Ctype, int ldc);

aclblasStatus_t aclblasCgemmEx(
    aclblasHandle_t handle, aclblasOperation_t transA, aclblasOperation_t transB,
    int m, int n, int k, const aclblasComplex* alpha,
    const void* A, aclDataType Atype, int lda,
    const void* B, aclDataType Btype, int ldb, const aclblasComplex* beta,
    void* C, aclDataType Ctype, int ldc);
```

The alpha/beta of arch22 are Host scalar pointers; A/B/C are Device matrix pointers. The arch35 CgemmEx retains the Host/Device scalar resolution of the upstream. Complex numbers are stored with real/imag interleaved according to `aclblasComplex`, and lda/ldb/ldc are counted in complex elements. The handle binds a stream through `aclblasSetStream`; a successful API return means it has been submitted on that stream, and synchronization is required before reading back the result.

## arch22 Parameters and Boundary Behavior

| Parameter | Requirement |
|---|---|
| handle | Valid handle that has been created; nullptr returns HANDLE_IS_NULLPTR |
| m, n, k | All non-negative |
| transA, transB | N, T, or C; other values return INVALID_ENUM |
| lda | At least max(1,m) when transA=N, and at least max(1,k) otherwise |
| ldb | At least max(1,k) when transB=N, and at least max(1,n) otherwise |
| ldc | At least max(1,m) |
| alpha, beta | Non-null Host pointers |
| A, B | Must be non-null when k>0 and alpha is non-zero |
| C | Must be non-null when beta is non-zero |

The validation order is handle, dimensions/leading dimensions, alpha/beta, dtype, transposition enumeration, matrix pointers, and the computeType/algo of GemmEx, with the no-op decision made last. The validation order of the arch35 implementation differs: handle, dimensions and transposition enumeration, leading dimensions, non-null alpha/beta, algo, and dtype combinations. m=0 or n=0 exits early with success (no-op) at this stage, and the matrix pointers are validated last. Invalid leading dimensions or other parameters return INVALID_VALUE; valid but unsupported computeType/algo returns NOT_SUPPORTED.

- m=0 or n=0 returns successfully after validation is complete, without computation.
- k=0 or alpha=0 only processes `C=beta*C`, without reading A/B. beta=1 does not change C, beta=0 does not read the original C, and other beta values scale by logical elements.
- beta=0 and C=nullptr returns successfully directly, without reading or writing C throughout, including the k=0 branch.
- Only the logical m rows of C are written, and the padding in the leading dimension keeps its original value. Column-major leading dimensions are supported; other arbitrary stride views or broadcasts are not provided.

## Implementation and Accuracy

The three public APIs invoke their own dispatch entries respectively, and the dedicated kernels are saved in separate files. The thin wrappers of GemmEx and SgemmEx are still in the same host file, the common base code and some fallbacks are reused inside gemm_ex, and the normal aclblasSgemm is not rewritten. One API passing does not imply that another API passes. The tiling, packing, and scaling paths are selected based on the public size, transposition, leading dimension, and scalar values, not by test case number or a GPU table. The host entries and dispatches are centralized in the corresponding host files, and independent source files that only carry thin forwarding functions are removed. The common host-side planning binds the dedicated entries of GemmEx/SgemmEx through an explicit kernel function table; the shared helper code is placed in private headers in three categories: host planning, device tile, and DMA write-back. The dedicated symbols of SgemmEx are declared directly, without macro renaming. The device kernel entries, parameter layouts, and the synchronization compilation options of each entry are retained respectively. The computation and output kernels of the same operator with the same compilation configuration are merged into the same cpp by responsibility, and they are still independent kernel functions invoked in the original order.

arch22 has 20 files in total (13 cpp and 7 private headers). The main device implementations are grouped as follows:

| File | Responsibility and Compilation Boundary |
|---|---|
| `gemmex_short_nn_kernel.cpp` | GemmEx short-NN computation and output, with explicit synchronized compilation |
| `sgemm_parity_nn_kernel.cpp` | Independent short-NN computation and output of SgemmEx, with explicit synchronized compilation |
| `sgemm_short_nn_kernel.cpp` | Short-NN fallback computation and output, retaining the default synchronized compilation |
| `sgemm_backend_kernel.cpp` | Native backend of SgemmEx and the small-TT and stagger paths, retaining the same macros and default synchronized compilation |
| `cgemm_longk_kernel.cpp` | Long-K packing and matrix multiplication of CgemmEx, with two kernels launched separately |
| Other host, fallback, and complex main bodies | Full responsibilities retained, without merging the dedicated backends of the three operators into one kernel |

The corresponding six independent source files for output/packing/small shapes are no longer retained; the build collects from a clean source directory to avoid duplicate definitions caused by residual old cpp files. Historical DMA copy, fusion experiments, and old short-K/complex conversion entries without call sites have been cleaned up; active dispatches are retained, and the number of source entries is not used as a substitute for performance or correctness verification.

For non-unit scalars with |alpha|≤1, problems with more than 256³ multiplication-accumulation terms use the generic backend and the alpha/beta epilogue; the small-output direct path limits k≤4096. |alpha|>1 still retains the compensated computation: computing the FP32 product first and then scaling up may exceed the maximum error limit of the golden. This numerical fallback guarantees the original accuracy semantics, but the acceleration of large matrices with large-magnitude alpha remains to be verified, and it cannot be regarded that the performance issues of all non-unit alphas have been resolved.

Short NN selects the contiguous shape family by even/odd core pairs composed of two 368-row tiles (368<m≤736, n≥16, 16<k≤32, compact NN, and alpha=1/beta=0); at runtime, the grid must not exceed the number of available Cube cores and the output column groups must not exceed the number of AIV cores. The original 721–736 was only a previous tuning window and has now been deleted; this window must not be interpreted as a hardware boundary.

The short NN of GemmEx uses independent input/computation and output kernels, interleaving the transfer and multiplication-accumulation order of two K segments by row-core parity within the applicable short-K shape family, with each product computed only once; after the floating-point accumulation order changes, it is still checked against the same Netlib criterion. SgemmEx has an independent short NN, small-N transposition, and input-ready synchronization path; the independent kernel of the applicable short-K shape family also uses the same row-wise K-segment interleaving scheme, and the two APIs are still verified separately. Short K uses NZ output and batch DMA to restore the layout, and medium K uses a multi-K-step NZ pipeline; all necessary transfer, computation, and output phases are counted in the API elapsed time.

Complex numbers use direct vector, small-output four-real-product, and real-valued block matrix expansion paths, and long-K applicable shapes use independent packing and matrix multiplication kernels. The expansion handles transposition/conjugation and explicitly clears the padding; after the products are completed, the real-imaginary interleaving is restored and alpha/beta is applied. Single-core pipelines use corresponding event synchronization, and phases are executed in order on the same stream. The workspace comes from the existing mechanism of the handle.

The complex short-NN shape family has an independent Cube path: when the public K is in the range 17–32, M is in the range 512–1536, and N is in the range 128–1024, up to 64 expanded real-valued K coordinates are loaded into L0 at once, the output is still written back to the original padding layout, and then the common output step restores the common C. The imaginary-part sign handling of mode 3 independently uses scalar multiplication with an odd-position mask; this optimization does not change the tiling of short NN. The two implementations are dispatched by layout and public parameters, do not replace each other, and do not change the dedicated backends of GemmEx/SgemmEx.

arch22 does not use HF32/FP16 to replace FP32 input computation. The test golden is Netlib BLAS/CBLAS 3.10.0: cblas_sgemm for real values, cblas_cgemm for complex values, with the real and imaginary parts compared separately. The task accuracy is rtol=atol=2^-13 and matched_ratio>=0.99, with the maximum absolute error not exceeding max(0.01, 32×ULP(golden at the maximum error point)); the EXACT rules for non-finite values and alpha=0 are checked separately.

## Testing and Reproduction

Each of the original three CSV groups contains 1000 accuracy/boundary cases and 200 performance cases, retaining their data, seeds, and GPU baselines. For the build, golden version, msprof op sampling, raw timeline parsing, and report description, see [arch22 Self-Test Steps](../../test/gemm_ex/arch22/README_en.md). The implementation and test results are based only on the source code, dependencies, dynamic libraries, and actual devices locked by the final report.
