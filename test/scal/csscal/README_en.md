# Csscal Test Description

Following the GTest/Netlib test framework of ops-blas, `arch35/csscal_test.csv` contains the 1200 cases required by the task: 1000 accuracy cases and 200 performance cases; plus 3 parameter tests.

Run the three performance cases in the compiled ops-blas root directory:

```bash
CSSCAL_PERF_SAMPLES=60 CSSCAL_PERF_WARMUP=5 ./build/test/scal/csscal/csscal_test --gtest_filter='*TC_PF_1001*:*TC_PF_1002*:*TC_PF_1003*'
```

Each batch warms up 5 times and measures 60 times, restoring the inputs each time. `EVENT_TIME` is the mean ACL event time in ms; multiply by 1000 before comparing with the benchmark; the msprof Task Duration is recorded separately.

| n | incx | alpha | Average Elapsed Time Cap |
|---:|---:|---:|---:|
| 1048576 | 1 | 2.5 | 13.57 microseconds |
| 2097152 | 1 | 2.5 | 21.05 microseconds |
| 4194304 | 1 | 2.5 | 43.02 microseconds |

Accuracy is compared with Netlib CBLAS separately for the real and imaginary parts. Final acceptance requires completing on-device results and performance and memory screenshots.
