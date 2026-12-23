# Rotm Operator

## Operator Overview

Modified Givens Rotation operator, applying a modified Givens rotation to vectors x and y.

Mathematical expression:

```text
[x[i]; y[i]] := H * [x[i]; y[i]]
```

The storage order of `param` is `[flag, h11, h21, h12, h22]`, and `flag` determines the matrix `H` according to the table below:

| flag | Matrix `H` | Parameter Slots Used |
|------|----------|----------------|
| -1 | `[[h11, h12], [h21, h22]]` | `param[1..4]` are `h11, h21, h12, h22` respectively |
| 0 | `[[1, h12], [h21, 1]]` | `param[2]=h21`, `param[3]=h12` |
| 1 | `[[h11, 1], [-1, h22]]` | `param[1]=h11`, `param[4]=h22` |
| -2 | `[[1, 0], [0, 1]]` | Identity transformation, `param[1..4]` do not participate in the computation |

When `flag=-2`, the invocation succeeds and x and y remain unchanged.

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasSrotm | Modified Givens rotation of real-valued vectors |

## Operator Execution APIs

### aclblasSrotm

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasSrotm(aclblasHandle_t handle, int n, float *x, int incx, float *y, int incy, const float *param)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| n | Input | int | Vector length, Host memory |
| x | Input/Output | float* (FP32) | Input/output vector x, Device memory |
| incx | Input | int | Stride of x (can be positive or negative), Host memory |
| y | Input/Output | float* (FP32) | Input/output vector y, Device memory |
| incy | Input | int | Stride of y (can be positive or negative), Host memory |
| param | Input | const float* (FP32) | 5-element rotation parameter array: [flag, h11, h21, h12, h22]; supports Host or Device memory. A Device pointer first performs a 5-element D2H copy, and is then parsed by the Host side |

#### Constraint Description

- When n <= 0, ACLBLAS_STATUS_SUCCESS is returned directly, without reading x, y, or param, and without checking incx/incy; the vector rotation is executed only when n > 0.
- When n > 0, incx and incy cannot be 0, and cannot be INT32_MIN (the stride has no valid use case, and it is explicitly rejected to align with the already-fixed rule in this repository, issue #1407). They can be positive or negative: the physical index of logical element i is `i * inc` (positive stride) or `(n - 1 - i) * abs(inc)` (negative stride); the corresponding vector requires at least `1 + (n - 1) * abs(inc)` floats of physical storage. When n == 1, only one element is accessed regardless of the stride sign.
