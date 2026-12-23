# arch22 CSV / GTest Tests

This directory retains the complete `sgemm_grouped_batched_test_full.csv` (1000 accuracy, 200 performance) and the supplementary 306-case `supplemental.csv`. The default-read `sgemm_grouped_batched_test.csv` contains only the first 50 cases of the complete task CSV, for the repository PreSmoke; the complete file and existing full-run evidence are unaffected. When `GB_CASES_CSV` is explicitly set to the `_full.csv` path, GTest registers all non-PF accuracy cases and the 200 PF performance cases; `GB_INCLUDE_PERF_ACCURACY=1` additionally includes the PF shapes in accuracy testing. `GB_JSONL` saves per-case JSONL; `GB_DEVICE` specifies the device; `GB_MAX_BYTES` limits the test Device allocation. Passing the CI smoke test cannot substitute for complete accuracy and performance evidence.

The wrapper sources of the upstream `test/gemm_grouped_batched/arch22/` are integrated into the accuracy and performance GTest of this directory. The independent verification project additionally provides `gb_runner`, `gb_async_runner`, and `gb_gtest`; when linked in real NPU mode, explicit product library paths must be used, and `GB_CPU_MOCK=OFF` must be ensured. A2 / Ascend 910B3 has actually completed the upstream GTest build and the original non-performance 1000-case and supplementary 306-case verification; the specific results are subject to the evidence of the corresponding commits, and do not mean that all acceptance items are complete.

The buffer prefix protected region is 128 floats, preserving 512-byte alignment; the suffix is 8 floats. Explicit `offset_floats` in the CSV still applies offsets, with the whole prefix/suffix protected regions participating in the check. Performance tests use the original CSV scales, with 5 warm-ups and 20 valid samples; the elapsed times of all device kernels of one API must be summed. Complete numerical verification and performance measurement are determined separately; a measured elapsed time does not equal a numerical pass.

Example:

```bash
GB_CASES_CSV=/absolute/path/sgemm_grouped_batched_test_full.csv GB_INCLUDE_PERF_ACCURACY=1 \
 GB_JSONL=/absolute/path/results.jsonl ./gb_gtest \
 '--gtest_filter=TaskCSV/SgemmGroupedBatchedArch22.*' --gtest_output=xml:result.xml
```

Check the total case count, failures, skips, and per-case results by combining the GTest XML with `GB_JSONL`; the complete test cannot be judged as passing based only on the process exit code. Accuracy and special-value determinations use the existing rules of the repository test framework, and NOT_RUN/SKIP must not be recorded as PASS.

## Review Regression and Independent Gates

The default 50 CSV cases remain unchanged per the maintainer's request. The additional `review_regression.csv` contains 3 TN96 accuracy cases, always registered and executed through the `Review/` suite (independent of `GB_CASES_CSV`): 512×96×16/TN, 2048×96×32/TN multi-batch, and a mixed invocation of TN96 with normal groups, all validated by the original `cblas_sgemm` golden and the prefix/suffix protected regions. `CsvCaseCount` checks default=50, full=1000+200, supplemental=306, and review=3 each time, preventing files from being truncated and passing silently. The 8×8 path additionally adds a host planning test of partial input/output overlap and a device numerical regression of cross-group A/B dependencies.

Run at the repository root (the output directory must not yet exist; specify the actually built binary and device):

```bash
python3 test/gemm_grouped_batched/sgemm_grouped_batched/run_self_test.py \
  --binary build/test/gemm_grouped_batched/gemm_grouped_batched_test --device 0 --output results/full_accuracy
python3 test/gemm_grouped_batched/sgemm_grouped_batched/run_memcheck.py \
  --binary build/test/gemm_grouped_batched/gemm_grouped_batched_test --device 0 --output results/memcheck
```

`run_self_test.py` by default independently runs the complete 1000 accuracy cases and 306 supplementary accuracy cases (each run also including the mandatory Review, contract, and asynchronous tests), checking the counts of all CSVs and the GTest discovery mapping one by one, and comparing the discovery list, the actually executed XML, and the per-case JSONL; failures, skips, missing items, CPU mock, or zero tests exit non-zero. `--smoke` explicitly shortens to 50 cases; `--include-performance` additionally starts the 200 original performance timings, and this option does not substitute for profiler/GPU baseline acceptance. Outputs include the complete command log, XML, JSONL, CSV/binary SHA-256, dynamic library search paths, and `self_test_summary.json`.

`run_memcheck.py` uses `mssanitizer --tool=memcheck` to execute the TC_ED/TC_L0 queues, mandatory TN96, and the 8×8 dependency regressions of the complete CSV, saving the tool's raw logs and `memcheck_summary.json`. These tests must be actually discovered and executed, and the tool logs must contain positive and paired `Start memcheck` / `No error detected` records; launch failures, ineffective instrumentation, or abnormal logs cannot be marked as PASS. The memory gate needs to run separately in an A2 environment with mssanitizer installed; ordinary CI does not equal effective instrumentation.
