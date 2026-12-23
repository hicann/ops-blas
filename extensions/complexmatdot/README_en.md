# ComplexMatDot Operator

## Operator Overview

The ComplexMatDot (complex matrix dot product) operator implements the element-wise multiplication of two complex matrices, being one of the extension operators in the BLAS basic linear algebra library. This operator is optimized for the characteristics of complex operations, using GatherMask to efficiently complete the element-wise multiplication of complex matrices.

Mathematical expression:

```text
result[i, j] = matx[i, j] * maty[i, j]
```

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasComplexMatDot | Element-wise dot product of complex matrices |

## Operator Execution APIs

### aclblasComplexMatDot

#### Product Support

- Ascend 950PR / Ascend 950DT: not supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasComplexMatDot(
    aclblasHandle_t handle, int m, int n, const aclblasComplex* matx, const aclblasComplex* maty,
    aclblasComplex* result);
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Execution context handle, Host memory |
| m | Input | int | Number of rows of the matrix, Host memory |
| n | Input | int | Number of columns of the matrix, Host memory |
| matx | Input | const aclblasComplex* | Complex matrix, with dimensions m x n, Device memory |
| maty | Input | const aclblasComplex* | Complex matrix, with dimensions m x n, Device memory |
| result | Output | aclblasComplex* | Complex matrix, with dimensions m x n, Device memory |

#### Return Semantics

This API executes in the stream currently bound to `handle` and synchronizes that stream before the function returns. When `ACLBLAS_STATUS_SUCCESS` is returned, the write of `result` has completed; `ACLBLAS_STATUS_INTERNAL_ERROR` is returned when stream synchronization fails.

#### Constraint Description

- `m > 0` and `n > 0`; zero dimensions or negative dimensions are not supported.
- The result of `m * n` must not exceed `0xFFFFFFFF`, with the product computed as unsigned 64 bits.
- `handle` cannot be `nullptr`; when both `m` and `n` are positive, `matx`, `maty`, and `result` also cannot be `nullptr`.
- `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` is returned when `handle` is null; `ACLBLAS_STATUS_INVALID_VALUE` is returned for other invalid dimensions, products, or matrix pointers.
