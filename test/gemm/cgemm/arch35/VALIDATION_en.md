# Cgemm arch35 validation (issue #458 regression guard)

## Why golden comparison cannot guard this defect

The interleaved complex C path of `CgemmCombineKernel::ProcessTile` reads and writes
`cQue_`/`outQue_` with `2 * count` floats, while before the fix the two queues were allocated only by `COMBINE_TILE * sizeof(float)` (1024 bytes).
`count = min(m - rowOffset, COMBINE_TILE)`, and the out-of-bounds occurs when `m > 128` (that is,
`count > COMBINE_TILE / 2 = 128`, with the first out-of-bounds point at m=129):

- The out-of-bounds write falls within the **buffer of an adjacent queue** in the same `TPipe` (not exceeding the UB boundary),
  and the data is still consumed by subsequent flows, so all golden comparisons pass—
  the 317 m>128 (maximum m=2048) cases in `cgemm_test_full.csv` were likewise all green before the fix.
- Therefore, this defect can only be locked down by **device-side memory checking**, not by golden regression.

## What to run

1. Build (sanitizer instrumentation):

   ```bash
   bash build.sh --soc=ascend950 \
       -DCMAKE_ASC_FLAGS_RELEASE='-O2 -g --cce-enable-sanitizer'
   ```

   (Only Arch35 has the cgemm combine kernel; a 950PR device is required for execution.)

2. Golden regression (confirming no functional loss):

   ```bash
   bash test/gemm/cgemm/arch35/run_validation.sh <blas_all_test> <report_dir> full
   ```

3. Device memory check (the anti-regression means for this defect; `mssanitizer` must match the target device):

   ```bash
   bash test/gemm/cgemm/arch35/run_validation.sh <blas_all_test> <report_dir> memcheck
   ```

## Expected outcomes

| Build | memcheck Result | Description |
| --- | --- | --- |
| Before the fix | `invalid \_\_gm\_\_ write` / out-of-bounds access findings (first triggered by tiles with count>128) | Proves the defect exists |
| After the fix (this PR) | `No error detected.`, with no ERROR/WARNING findings | Proves the UB overflow has been eliminated |

The determination rule is consistent with `test/her2k/cher2k/arch22/run_validation.sh`: an exit code of 0 for the test process
does not mean the check passed; it must simultaneously satisfy that memcheck-report.log contains `No error detected.` and has no
ERROR/WARNING findings (including register-state warnings like `FFTS_BASE_ADDR`, which need review and rerun).

## Coverage notes

The `full` mode covers the full cases of cgemm_test_full.csv (including the 317 m>128 cases); the `memcheck`
mode likewise runs the full CSV filtered by `*Cgemm*CsvDriven*`—the out-of-bounds triggers for every tile from m=129 onward, and a full run ensures coverage of both the first out-of-bounds point and the maximum scale (m=2048) scenarios.
