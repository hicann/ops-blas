# Atlas A2/A3 GEMM Self-Test

[简体中文](README.md)

After installing the CANN, GTest, and CBLAS required by the repository, run from the repository root directory. The example uses Ascend 910B3, and the Ascend 910_9382 of A3 uses `--soc=ascend910_9382`.

```bash
bash build.sh --soc=ascend910b3 --ops=sgemm,cgemm,hgemm --run --device=0
```

By default, it runs the repository's built-in SGEMM and CGEMM regressions and 18 small cases. The small cases cover the transposition, conjugation, non-compact leading dimensions, zero reduction, zero output dimensions, and parameter validation of the three APIs. CGEMM tests cover Host and Device scalars. Numerical cases use CBLAS to accumulate in double precision and then round to the output type, checking each component of real numbers or complex numbers, column padding, and buffer boundaries.

## Replaying Community Cases

The community attachments contain three types totaling 1,000 accuracy cases and 200 performance cases. The following example downloads and verifies the public attachment, builds the three single-operator test targets separately, and then replays the original CSVs one by one. SGEMM registers 401 cases, CGEMM 400, and HGEMM 399. [Ascend community task attachment](https://www.hiascend.com/p/resource/202611/65f1c7ed628f416ebbb68e9dc9595ce0.zip)

```bash
set -e
work=$(mktemp -d)
curl -fL https://www.hiascend.com/p/resource/202611/65f1c7ed628f416ebbb68e9dc9595ce0.zip -o "$work/task.zip"
(cd "$work" && echo 'f5d16686313119b782ae059b522e787b6438516159d101936e46fca39acb1d41  task.zip' | sha256sum -c -)
unzip -q "$work/task.zip" -d "$work"
cases=$(find "$work" -type f -name sgemm_test.csv -printf '%h\n')
cases=$(dirname "$cases")
export BLAS_DEVICE_ID=0
for op in sgemm cgemm hgemm; do
    bash build.sh --soc=ascend910b3 --ops="$op"
    bin="build/test/gemm/$op/${op}_test"
    if [ "$op" = sgemm ]; then bin=build/test/gemm/sgemm_test; fi
    GEMM_TEST_CSV="$cases/$op/${op}_test.csv" \
        "$bin" --gtest_filter="$op/Arch22Gemm.Acceptance/*"
done
```

Single-operator builds read the CSV lacking the `func` column by the target type. When multiple operators share one test binary, please fill in `sgemm`, `cgemm`, or `hgemm` row by row in the `func` column of the mixed cases; when that column is omitted, the repository's original `sgemm` default is used.
