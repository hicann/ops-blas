# aclblasCherk3mEx Self-Verification

Install CANN 9.1 or later, GoogleTest, and the Netlib BLAS 3.10 and LAPACK development packages on 950PR, executing from the ops-blas repository root directory:

```bash
source /usr/local/Ascend/cann/set_env.sh
bash build.sh --soc=ascend950 --ops=cherk3m_ex
cmake --build build --target cherk3m_ex_test -j8
b=build/test/herk/cherk3m_ex/cherk3m_ex_test
"$b" --gtest_filter='-*TC_PF_*'
```

Accuracy covers the attachment's 1000 rows. GTest independently validates the null handle. Random seeds are taken from the CSV, with int8 inputs promoted per component first, generating the golden with the Netlib CBLAS HERK. Finite regular inputs use zherk followed by narrowing, and extreme-value overflow is checked per the FP32 semantics of cherk. The real and imaginary parts each output the mixed tolerance match rate and maximum absolute error, and the unreferenced triangle and padding bytes are checked.

Performance covers the attachment's 200 rows and two supplementary int8 cases. Each invocation warms up 5 times and samples 10 times. The multi-phase path sums the device elapsed times of de-interleaving, the three products, and write-back. The supplementary int8 rows use the corresponding complex64 benchmarks, listed separately.
