# aclblasCgerc Ascend 950PR Self-Test Description

`arch35/cgerc_test.csv` is the 1200 original cases provided by the task attachment, with SHA-256
`2fd8c6fa4bd89bd5a938a3a8c8bbf82f062f39c2e9eb1e64e7454818bd331f83`.
`arch35/gpu_baseline.csv` is the 200 GPU performance baselines provided by the task attachment, with SHA-256
`6f2c9ea86dc3a3c6c70c31a259b0d1d57f83e110686e8fa5523ad12c2146f904` (only unifying the attachment line endings to LF).

## Coverage

| Case Group | Count | Coverage |
|--------|-----:|----------|
| TC_L0 | 6 | Basic square matrices of orders 4 and 8 with positive/negative strides |
| TC_SQ | 23 | Square matrix size scan from 1 to 2048 |
| TC_AB | 10 | Zero, one, negative, purely imaginary, general complex, and large/small alpha |
| TC_RC | 12 | Wide and narrow non-square matrices |
| TC_LD / TC_INC | 39 | lda padding, with incx/incy combinations of ±1, ±2, ±3 |
| TC_FL | 18 | Random, all-zero, alternating, extreme values, Inf, NaN |
| TC_ED | 14 | quick return, null pointers, and invalid parameters |
| TC_EX | 878 | Extended combinations of sizes, scalars, strides, and padding |
| TC_PF | 200 | Contiguous layout performance and large-scale memory scenarios |

Finite-value accuracy uses the reference BLAS `cblas_cgerc` linked by the test framework to generate the golden; when `alpha=(1,0)` and the inputs contain
Inf, NaN, or FP32 extremes that may overflow, a scalar golden with a fixed operation order is used, eliminating the semantic differences of special-value fast paths across
different CBLAS implementations. The real and imaginary parts of complex numbers are compared separately per the FP32 standard. `TC_PF_1001` to
`TC_PF_1200` correspond one-to-one in order with the 200 rows of the GPU baseline attachment, and the test additionally
verifies `m`, `n`, `incx`, and `incy` item by item, preventing baseline mismatch. Each group first warms up 20 times, then executes 5 batches
of 100 samples each, using ACL stream events to count the mean device elapsed time per batch and taking the median, to exclude isolated outliers caused by system scheduling; then the
`NPU_time <= corresponding GPU_time / 0.4` gate is executed separately. The thresholds of the first four 512, 1024, 2048, and 4096 square matrices are
8.675 us, 12.850 us, 44.6325 us, and 241.085 us respectively; the remaining thresholds are computed row by row from the attachment.

## Running Acceptance

On a machine with CANN 9.1.0, Ascend 950PR, and CANN environment variables loaded, execute from the repository root directory:

```bash
bash build.sh --soc=ascend950 --ops=cgerc
./build/test/gerc/cgerc/cgerc_test --gtest_color=no
```

The test binary executes all 1205 GTest items (1200 CSV cases, parameter validation, the Netlib
semantics of `y=0`/`x=Inf`, address overflow, SIMD special values, and core-splitting/UB boundary regressions), and checks the 200 attachment performance thresholds group by group.
The device can be selected via `ASCEND_DEVICE_ID`.

The supplementary regressions use 64, 65, and 257 rows to cover the SIMD whole registers and tail masks respectively, verifying the positive/negative Inf of x/y,
single-component NaN, and FP32 extremes item by item. Column 1001 covers three-column fusion and the multi-tile pipeline, and columns 1, 3, and 73 cover small column counts and
non-divisible core splitting; rows 7872/7873 cover the SIMD upper bound and SIMT fallback under the current UB capacity. Independent sentinels are set before and after A,
checking that matrix boundaries are not written while verifying the computation results. The preceding sizes are for testing only, and the operator still allocates by runtime dimensions and resources.
