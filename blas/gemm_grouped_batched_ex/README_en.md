# GemmGroupedBatchedEx

[简体中文](README.md)

## Overview

`aclblasGemmGroupedBatchedEx` processes groups of column-major matrix products in one call.
Each group shares dimensions, transpose operations, leading dimensions and scaling factors.
The data types and compute type apply to the entire call.

```text
C[i] = alpha[g] * op(A[i]) * op(B[i]) + beta[g] * C[i]
```

Matrix indices follow group order. With `groupSize = {2, 1}`, group 0 uses indices 0 and 1,
and group 1 uses index 2.

## Interface

```cpp
aclblasStatus_t aclblasGemmGroupedBatchedEx(aclblasHandle_t handle, const aclblasOperation_t transaArray[], const aclblasOperation_t transbArray[], const int mArray[], const int nArray[], const int kArray[], const void* alphaArray, const void* const Aarray[], aclDataType Atype, const int ldaArray[], const void* const Barray[], aclDataType Btype, const int ldbArray[], const void* betaArray, void* const Carray[], aclDataType Ctype, const int ldcArray[], int groupCount, const int groupSize[], aclblasComputeType_t computeType)
```

### Arguments

| Argument | Description |
| --- | --- |
| `handle` | A valid BLAS handle. Its bound stream executes the work. |
| `groupCount`, `groupSize` | Number of groups and number of matrices per group. Both counts must be nonnegative. |
| `transaArray`, `transbArray` | Per-group operations. N leaves the matrix unchanged, T transposes it and C takes the conjugate transpose. For real inputs C is equivalent to T. |
| `mArray`, `nArray`, `kArray` | Nonnegative output row count, output column count and inner dimension per group. |
| `ldaArray` | At least max(1, m) for N and max(1, k) otherwise. |
| `ldbArray` | At least max(1, k) for N and max(1, n) otherwise. |
| `ldcArray` | At least max(1, m). Padding is preserved. |
| `alphaArray`, `betaArray` | One scalar per group, with storage determined by the platform and type combination below. |
| `Aarray`, `Barray`, `Carray` | Flat Device pointer tables of length `sum(groupSize)`. A and B are inputs. C receives the result. All matrices reside on Device. |
| `Atype`, `Btype`, `Ctype`, `computeType` | Matrix element types and computation type for all groups. |

Per-group arrays have length `groupCount` and reside on Host, except for the optional Device
scalars on Atlas A2/A3. A positive total matrix count requires all three pointer tables.

## Ascend 950PR and 950DT (arch35)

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

Real scalars use Host FP16 or FP32 according to the compute type. For complex64, both
scalars and matrix elements use `aclblasComplex` with FP32 real and imaginary components.
FP32 and complex64 support up to UINT32_MAX matrices per call.

FP32 groups reuse the largest temporary product buffer in stream order. If that reservation
fails, the backend allocates workspace and synchronizes per group. Complex64 groups slice
the pointer tables and call `aclblasCgemmBatched` on the bound stream. Direct groups run in
stream order without a per-group wait. Scaling and other groups that use scratch wait before
reusing outstanding workspace, including across intervening direct groups. Empty groups and
identity scaling with no product submit no work. The operator waits for pending work once at
the end. A failed dispatch drains pending work, returns the first error and stops subsequent groups.

## Atlas A2 and A3 training and inference products (arch22)

Use `ACL_FLOAT` for all three matrix types and `ACLBLAS_COMPUTE_32F` for computation.
FP32 scalars may reside on Host or Device. Execution is asynchronous. Synchronize the
handle stream before reading results or releasing inputs. The library synchronizes before
growing its workspace. A user-provided workspace cannot grow.

Eligible dense small products with Host alpha equal to one and beta equal to zero use
Cube with a same-stream exponent check. Extreme or nonfinite inputs trigger recomputation
in K order. Other small matrices use the vector path.

## Validation and edge cases

The API checks the handle and type combination before accepting zero groups. It validates
all group parameters before dispatch. Empty batches or zero output dimensions skip computation.
Zero K or zero alpha requires only scaling C by beta. In this case individual A and B
entries are unused. Zero beta skips the old C values, and only logical output elements change.

Invalid operations return `ACLBLAS_STATUS_INVALID_ENUM`. Unsupported type combinations
return `ACLBLAS_STATUS_NOT_SUPPORTED`. Other errors include null handles, invalid arguments,
insufficient workspace and execution failures. On arch22, check stream synchronization
for asynchronous errors.

Run `gemm_grouped_batched_ex_test` with
`--gtest_filter='GemmGroupedBatchedExTestComplex64.*'` for complex64 coverage on arch35.
