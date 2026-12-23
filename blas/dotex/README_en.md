# DotEx Operator

## Operator Overview

Extended-precision vector dot product operator that computes the dot product of two vectors and supports mixed-precision computation. Internally, accumulation is performed uniformly in FP32 precision, and the final result is converted to the input type.

Mathematical expression:

```text
result = Σ(x[i * incx] * y[i * incy]),  i = 0 ... n-1
```

The following APIs are included:

| API Name     | Brief Description              |
|-------------|----------------------|
| aclblasDotEx | Extended-precision vector dot product |

## Operator Execution APIs

### aclblasDotEx

#### Product Support

- Ascend 950PR / Ascend 950DT: supported
- Atlas A3 training products / Atlas A3 inference products: supported
- Atlas A2 training products / Atlas A2 inference products: supported

#### API Description

```cpp
aclblasStatus_t aclblasDotEx(
    aclblasHandle_t handle, int n,
    const void *x, aclDataType xType, int incx,
    const void *y, aclDataType yType, int incy,
    void *result, aclDataType resultType,
    aclDataType executionType)
```

| Parameter          | Input/Output | Description              |
|--------------|---------|-------------------|
| handle       | Input     | Operator handle            |
| n            | Input     | Number of vector elements         |
| x            | Input     | Device address of vector x     |
| xType        | Input     | Data type of x         |
| incx         | Input     | Storage stride of x         |
| y            | Input     | Device address of vector y     |
| yType        | Input     | Data type of y         |
| incy         | Input     | Storage stride of y         |
| result       | Output     | Device address of the dot product result     |
| resultType   | Input     | Data type of result     |
| executionType | Input    | Precision of intermediate computation, fixed to ACL_FLOAT |

#### Return Values

| Value                              | Description           |
|---------------------------------|---------------|
| ACLBLAS_STATUS_SUCCESS          | Success           |
| ACLBLAS_STATUS_HANDLE_IS_NULLPTR | handle is null     |
| ACLBLAS_STATUS_INVALID_VALUE    | Invalid parameter        |
| ACLBLAS_STATUS_NOT_SUPPORTED    | Unsupported type combination  |
| ACLBLAS_STATUS_ALLOC_FAILED     | Memory allocation failure     |
| ACLBLAS_STATUS_EXECUTION_FAILED | Execution failure        |

#### Supported Data Types

| x/y Type | result Type | execution Type |
|----------|------------|---------------|
| FP32     | FP32       | FP32          |
| FP16     | FP16       | FP32          |
| BF16     | BF16       | FP32          |

#### Precautions

- The data types of x and y must be the same
- The result type must be consistent with the x/y type
- executionType must be ACL_FLOAT

## Compilation and Running

```bash
bash build.sh --run --ops=dotex --soc=ascend950
```
