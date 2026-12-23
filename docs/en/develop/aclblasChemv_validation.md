# aclblasChemv

`aclblasChemv` computes the product of a complex64 Hermitian matrix and a vector on Ascend 950PR:

```text
y = alpha * A * x + beta * y
```

The matrix is column-major, supporting the upper triangle, the lower triangle, and positive/negative vector strides. alpha and beta are Host scalars, and A, x, and y are Device buffers; the computation uses the stream bound to the handle.

## Verification Results

In the Ascend 950PR and CANN 9.1.0 environment:

| Item | Result |
|---|---|
| Dedicated accuracy | 1002 / 1002 passed, with Netlib BLAS/CBLAS 3.10.0 as the reference |
| Performance | 200 / 200 passed, with 60 kernel elapsed-time samples collected per case |
| Standard build and test | `bash build.sh --ops=chemv --soc=ascend950 --run`, 1202 / 1202 passed |

Performance also counts the arithmetic means of the first 10 and all 60 samples, with both meeting the requirement of a GPU/NPU elapsed-time ratio of no less than 0.4. The application first executes 5 warm-ups; the collection tool performs 5 replay warm-ups per sample, with 300 extra warm-ups per case in total.

## Memory Check

On November 7, 2026, the source code corresponding to commit `3b6e573` was verified on Ascend 950PR with CANN 9.1.0. An independent test build was used, with the Chemv kernel compiled with `-g --cce-enable-sanitizer` enabled, followed by running `mssanitizer --tool=memcheck --leak-check=yes`. In that environment, both the instrumented build and the check succeeded.

| Group | Result |
|---|---|
| API contracts (contracts) | 1 / 1 passed |
| RegBase upper/lower triangle tail blocks, middle blocks, and large matrices, including lda padding | 7 / 7 passed |
| Positive strides with padding, negative strides, the three alpha/beta paths, and upper/lower triangle supplementary tail blocks | 7 / 7 passed |

The summary is **15 / 15 groups passed**, with 138 test executions in total. All 14 success-path groups have records of the Chemv kernel starting and ending without errors, with `checked_kernels = 14`. No memory errors or leaks were reported in this round. The summary in the real-device archive is located in `saved_results/memcheck_instrumented_final/summary.json`, with the group logs and GTest XML saved in the same directory. [See the desensitized group results and real-device log excerpts](aclblasChemv_memcheck_evidence.md).

The subsequent commit `41e3137` adjusted the test wrapper and CSV line endings, with the host, kernel, and dispatch source code consistent with the above measured version. The table above records the real-device results of `3b6e573`.

## Usage Entries

- [API Description](../../../blas/symv/README_en.md#aclblaschemv)
- [Build and Test](../../../test/symv/chemv/arch35/README_en.md)
- [Implementation Design](aclblasChemv_design.md)

## Sampling and Comparison Methods

Each case first executes 1 correctness check and 5 application warm-ups, and then collects 60 valid invocations. `msprof op` performs 5 replay warm-ups per sample, totaling 300 extra warm-ups per case. The sampled data is the `Task Duration(us)` of a single kernel, and the report retains both the arithmetic means of the first 10 and all 60 samples.

Accuracy is counted separately for the real and imaginary parts: `atol = rtol = 2^-13`, with a finite-element match rate of at least 0.99, a maximum absolute error not exceeding 0.01, and special-value and MERE/MARE checks executed.
