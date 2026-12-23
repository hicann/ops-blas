# aclblasCsscal

A single-precision real-valued scalar scales a single-precision complex vector, executing `x[i*incx].real/imag *= alpha` in place, benchmarked against cuBLAS cublasCsscal.

| Product | Support |
|---|---|
| Ascend 950PR | Supported (arch35 implementation; real-device regression completed: 1203/1203 passed, with the three performance cases at 12.1 / 18.9 / 31.6 microseconds, all better than the benchmarks) |
| Ascend 950DT and other products | Not verified |

```cpp
aclblasStatus_t aclblasCsscal(aclblasHandle_t handle, int n,
    const float* alpha, aclblasComplex* x, int incx);
```

handle is an ops-blas handle, and alpha supports Host or Device float pointers (automatically detected by pointer location: Host is read directly, and Device is read back asynchronously D2H through the handle stream with synchronization, issue #1094 aligned with the same-family rule of sscal). x points to a Device complex64. For a positive stride, the physical length of x is at least `1+(n-1)*incx`. Only the selected complex numbers are updated, and strided elements remain unchanged.

A null handle returns `ACLBLAS_STATUS_HANDLE_IS_NULLPTR` with priority; n≤0 returns success; incx<0 returns `ACLBLAS_STATUS_NOT_SUPPORTED`, and incx==0 returns `ACLBLAS_STATUS_INVALID_VALUE` (consistent with the rules of scopy/sswap/rotex/scalex); in other cases, alpha/x being null returns `ACLBLAS_STATUS_INVALID_VALUE`. alpha=1 can return early; alpha=0 still performs the multiplication and preserves the special floating-point semantics. `ACLBLAS_STATUS_EXECUTION_FAILED` is returned when the core count cannot be queried.

The contiguous path uses AIV, processing in place within a single-block UB, with full blocks and tail blocks separated, and register multiplication using full masks; the strided path uses SIMT, with address computation in 64 bits. There is no extra GM workspace, with a UB limit of 248 KiB/core. The invocation is asynchronous, and the handle stream must be synchronized before reading the result.

For the build, run, and source integration steps, see the README in the delivery package root directory; for the detailed implementation, see the design document. The three performance targets are 13.57 / 21.05 / 43.02 microseconds, all accepted by the average of more than 50 valid samples after warm-up; the real-device averages of 60 samples are 12.05 / 18.89 / 31.62 microseconds (2026-09-21, mean of 3 rounds), with all three cases better than the benchmarks.
