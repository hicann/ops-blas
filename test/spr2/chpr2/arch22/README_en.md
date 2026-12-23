# aclblasChpr2 arch22 Test

`chpr2_test.csv` includes the 1000 regular accuracy inputs, 200 performance shapes, and 6 cuBLAS special-value inputs of the A2/A3 task. The two in-repo cross-block regressions with n=1200 are retained. Every shape verifies the return code, input buffers, and packed output through the public API. The reference results of regular values are computed by the C interface of Netlib BLAS 3.10.0.

## Frozen Special-Value Reference

The task attachments use NVIDIA GeForce RTX 3080 Ti, CUDA 13.2, and cuBLAS 13.3.0.5 to call `cublasChpr2` and generate the outputs of `TC_SP_000` through `TC_SP_005`. The test generates inputs per the attachment's xorshift32 and Box-Muller rules and the per-case seed.

The diagonal and off-diagonal components of each of the six packed outputs have identical reference values within the corresponding regions. The four numeric columns of `chpr2_cublas_reference.csv` were condensed after element-by-element verification against the six binary goldens of the attachments. The test still checks the real and imaginary parts of every element, NaN matches only NaN, Inf requires the same sign; finite components are judged by the absolute and relative tolerances specified in the attachments.

## Run

After building `chpr2_test` for the target SOC per the [in-repo ST guide](../../../../docs/en/develop/st_develop_guide.md), execute in the build directory:

```bash
./test/spr2/chpr2/chpr2_test
./test/spr2/chpr2/chpr2_test --gtest_filter='*TC_SP_*'
```

The merged runner `blas_all_test` can also run the six dedicated tests with the same GTest filter expression. The `TC_PF_*` cases in the CSV perform functional comparison under the preceding commands; formal performance timing uses the kernel Task Duration of msprof.
