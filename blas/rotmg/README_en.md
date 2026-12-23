# Rotmg Operator

## Operator Overview

Construct Modified Givens Rotation, constructing the parameters of the modified Givens rotation matrix H from the input scalar values, such that H satisfies a specific diagonalization condition. rotmg is a pure scalar computation, operating only on 4 scalar values (d1, d2, x1, y1), and constructs rotation parameters whose outputs are usually directly used as inputs to the downstream rotm operator.

Mathematical expression:

```text
H^T * diag(d1_new, d2_new) * H = diag(d1, d2)
H * [x1, y1]^T = [x1_new, 0]^T    (sflag != -2)
```

The first equation applies to non-negative weights `d1` and `d2`; the second describes the actual rotation branch. When `sflag == -2`, H is the identity matrix and the inputs remain unchanged; for example, when `d2 == 0` and `y1 != 0`, the second equation is not guaranteed. H is a 2x2 transformation matrix, encoded by the `param` array according to the BLAS standard:

| param[0] (sflag) | H Matrix | Stored Elements |
|------------------|--------|-----------|
| -1.0 | [[h11, h12], [h21, h22]] | All of param[1..4] stored |
| 0.0 | [[1, h12], [h21, 1]] | param[2]=h21, param[3]=h12 |
| 1.0 | [[h11, 1], [-1, h22]] | param[1]=h11, param[4]=h22 |
| -2.0 | [[1, 0], [0, 1]] | None (identity transformation, only sflag set) |

The following APIs are included:

| API Name | Brief Description |
|--------|---------|
| aclblasSrotmg | Single-precision floating-point construction of modified Givens rotation parameters |

## Operator Execution APIs

### aclblasSrotmg

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### Function Prototype

```cpp
aclblasStatus_t aclblasSrotmg(aclblasHandle_t handle, float *d1, float *d2, float *x1, const float *y1, float *param)
```

#### Parameter Description

| Parameter | Input/Output | Type | Description |
|--------|----------|---------|------|
| handle | Input | aclblasHandle_t | Context handle of the ops-blas library, carrying the stream, Host memory |
| d1 | Input/Output | float* (FP32) | Scaling factor of x, Host or Device memory |
| d2 | Input/Output | float* (FP32) | Scaling factor of y, Host or Device memory |
| x1 | Input/Output | float* (FP32) | First component of the vector, Host or Device memory |
| y1 | Input | const float* (FP32) | Second component of the vector, Host or Device memory |
| param | Output | float* (FP32) | 5-element rotation parameter array, Host or Device memory |

#### Constraint Description

- d1, d2, x1, y1, and param must all be on the Host side or all on the Device side; mixed Host/Device pointers return ACLBLAS_STATUS_INVALID_VALUE
- Host path: direct CPU computation, with no kernel overhead and no data movement
- Device path: launches a device kernel (1 block SIMT), with both the computation and the result staying on the device
