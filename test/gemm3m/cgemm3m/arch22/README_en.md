# aclblasCgemm3m Self-Verification on Atlas A2/A3

This directory retains the A2/A3 self-verification cases and determination rules. The current test discovery rules of the repository skip the
`cgemm3m_test` here, with test build integration to be handled by a later PR.

## Verification Rules

Uses Atlas 800T A2 (910B3), CANN 9.1.0, and Netlib BLAS 3.10.0. The test links Netlib BLAS and LAPACK, with the accuracy golden using `cblas_zgemm` to accumulate in FP64 and then narrowing to complex64. The mixed tolerances of the real and imaginary parts and the `ldc` padding are compared. The task-defined `GAUSS_NORM_0_1` uses a fixed mean of 0 and standard deviation of 1.

Performance cases warm up 5 times and then submit 10 times. The GTest outputs the `avg_us` of event timing. The formal comparison sums all operator kernel Task Durations per invocation and then averages over the 10 invocations.

The revised CSV retains 1000 accuracy and 200 performance cases, padding the leading dimensions below the column-major lower bound of the 60 performance cases to the minimum legal values. The determination of the 200 performance cases reuses the GPU elapsed times of the matching cases in the original package, of which the GPU data of 60 cases corresponds to the leading dimensions before correction.
