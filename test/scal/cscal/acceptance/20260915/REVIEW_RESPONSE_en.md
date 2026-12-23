# aclblasCscal (950) Acceptance Revision

Task: `005181d868734baebffacbe679e5a6ba`. Design PR: https://gitcode.com/cann/cann-ops-competitions/pull/1432

## Rejection Comments and Fixes

Original rejection text: "All accuracy runs are missing; please modify and adjust per the description in section 3.5 of the task specification."

The old entry registered only the two aggregate GTests `Cscal950.CsvAccuracy` and `Cscal950.CsvPerformance`.
The task package's `verify_accuracy.py` extracts case names from the `/TC_*` at the end of each GTest result,
so it could not recognize the old aggregate logs. Now one parameterized GTest is registered per row of the official CSV:
`Cscal950/CscalCsvTest.CsvDriven/TC_*`. Default inputs are located from the source path, supporting the official
`-*TC_PF*` and `*TC_PF*` filters and `ASCEND_DEVICE_ID` device selection.

The official CSV, GPU baselines, Netlib golden, input generation, kernels, accuracy thresholds, and device timing method
all remain unchanged. The filters of the accompanying measurement caller were updated, the historical frozen list was saved separately, and old round records were not rewritten.

## 2026-09-15 New Build Device Retest

| Check | Result of This Round |
|---|---|
| Official original accuracy script | 1000 PASS, 0 FAIL, ALL PASS |
| Official accuracy GTest XML | Actually executed 1000/1000, no missing/skipped |
| Full accuracy/supplementary accuracy | 1000/1000, 181/181 |
| Device performance | 200/200, worst NPU/effective cap 0.9858365878 |
| Three primary performance points | 10.7745937275 / 19.4476875768 / 34.743906348 us |
| Effective caps of the three points | 13.73 / 21.2175 / 43.3075 us |
| Frozen data/guard zones | All passed |

The environment was Ascend950PR, CANN 9.1.0, driver 25.7.rc1.6, NPU0, CPU22.
Each performance case had 10 warmups and 64 ACL event samples, using the full mean without discarding outliers.
Input restoration is outside the timing interval, which is a warm-reset stream interval, not pure msprof kernel time.
The task package GPU baselines were not rerun, and the identity of the GPU/NPU cache conventions was not independently proven.

Test binary SHA256: `15107161cf9329443f8f403816739654e4ea9efb32109c738fe9e27258bd0bec`.
Production library SHA256: `4e3f63bb97dae623e5cac8f120dbb72f7f5d9ef5ef3a3d43802dd773dd97885a`.

## Reproduction and Attachments

The complete source is in attachment `source/ops-blas/`; the report, per-case CSVs, XML, build logs, and original official
script outputs are in `evidence/`. Code and material hashes are in `MANIFEST.sha256`, and versions in
`SOURCE_REVISION.json`. The build and per-stage timing methods are described in `test/scal/cscal/README.md`.

```bash
source /usr/local/Ascend/cann/set_env.sh
export CSCAL_BUILD_DIR="$PWD/build"
BUILD_JOBS=8 bash tools/cscal950/build.sh "$PWD" auto 1 4096
python3 docs/cscal950/acceptance/evidence/original_task/test_cases/verify_accuracy.py --repo "$PWD" --soc ascend950 --skip-build --device 0
taskset -c 22 python3 tools/cscal950/measure.py
```

First confirm that the device is idle, that CPU22 is within the allowed set, and check the actual SDK/dependencies and compilation parameters. Historical failures and
fluctuations are kept in the old attachments; passing this round does not mean any machine or any round will necessarily pass. HBM/register peaks and device
sanitizer were NOT_RUN this round. The current conclusion is that the on-board self-test passed; the official acceptance result is subject to platform review.
